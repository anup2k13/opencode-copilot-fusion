/**
 * Copilot Fusion as an AI SDK language model.
 *
 * OpenCode runs the agent loop: it calls `doStream` once per step and executes the tool calls a
 * step returns. A Fusion turn spans several of those steps, so this model keeps per-session turn
 * state and advances the workflow on each call:
 *
 *  - Single: one model runs the turn as an ordinary streaming turn.
 *  - Cascade: the primary model works the task (tool calls go through OpenCode as usual). Its final
 *    answer is held back; a judge reviews it in an isolated, read-only scope and either accepts it
 *    or escalates to a stronger model, which continues the task with the judge's feedback.
 *  - Critique: the drafting model works the task; several critics from other model families review
 *    the draft in parallel; their feedback is aggregated and the drafting model revises.
 *
 * Only the final response is shown. Work a discarded draft already did in the workspace (file
 * edits) is not undone. Progress for every phase, and the model running it, is streamed as
 * reasoning, and a footer under the answer lists every model used.
 *
 * Events follow the Copilot runtime's HydraFusion contract (`@microsoft/copilot-sdk`
 * session events): a phase-free Single reports `session.fusion_completed` as completed, failed or
 * cancelled; staged patterns report it only on completed or degraded success, and record failures
 * and cancellations as `assistant.fusion_phase_failed`.
 */
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Message,
  LanguageModelV3Prompt,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
  SharedV3ProviderOptions,
} from "@ai-sdk/provider"
import { estimateCost, type PoolModel } from "./catalog.ts"
import {
  addUsage,
  aiCreditsStatus,
  chargedUsd,
  emptyUsage,
  formatReview,
  phaseLabel,
  progressLine,
  type FusionEvent,
  type FusionOutcome,
  type PhaseUsage,
  type Review,
  type ReviewSkippedReason,
} from "./events.ts"
import type { ModelHealth } from "./health.ts"
import { criticPrompt, judgeAccepts, judgePrompt, lastUserIndex, messageText, parseReview, repairInstruction, revisionInstruction, reviewContext } from "./review.ts"
import {
  clampEffort,
  describePlan,
  displayName,
  findModel,
  NoModelAvailableError,
  parseChoice,
  route,
  stableHash,
  type FusionPattern,
  type FusionPhaseKind,
  type FusionPlan,
  type ModelChoice,
  type ReasoningEffort,
  type RolePins,
  type Selection,
} from "./router.ts"
import { drift, normalizeRouterScores, scoreTurn, type CapabilityScores } from "./signals.ts"
import type { ModelUse, SessionStore, TurnRecord } from "./state.ts"
import { fusionModelName, fusionPromoDiscount, fusionTierLabel, normalizeFusionTier, promoFor, routingIdsFor, type AutoTierMetadata, type CopilotPlan, type FusionTier } from "./tiers.ts"

export const KIND_HEADER = "x-copilot-fusion-kind"
export const SESSION_HEADER = "x-opencode-session-id"
export const PARENT_SESSION_HEADER = "x-opencode-parent-session-id"
/** Prefix of a `/fusion` command prompt. Fusion answers it locally, without a model call. */
export const COMMAND_MARK = "⟦copilot-fusion⟧"
/** Invisible separator that starts the footer, so later requests can strip it from history. */
const FOOTER_MARK = "⁣"
const PROGRESS_PREFIX = "Copilot Fusion · "
/** A `model_output` activity event is reported at the first output and then every this many bytes. */
const ACTIVITY_BYTES = 8_192

export interface RouterAnswer {
  model: string
  sessionToken: string
  /** UNIX milliseconds. */
  expiresAt: number
  scores?: CapabilityScores
  discountedCosts?: Record<string, number>
  /** The routing ID (`/auto` tier) that served the answer, e.g. `intelligence` when High fell back. */
  policy?: string
}

export interface LegacySession {
  availableModels: string[]
  sessionToken: string
  expiresAt: number
  discountedCosts?: Record<string, number>
}

/** Copilot's routing service. The session token it mints is what Copilot bills at the Auto/Fusion rate. */
export interface CopilotRouting {
  route(input: { prompt: string; tier: FusionTier; hasImage: boolean; sessionID: string; signal?: AbortSignal }): Promise<RouterAnswer>
  /** Legacy Auto session (`POST /models/session`): one token for a list of models. */
  legacySession?(input: { hints: string[]; signal?: AbortSignal }): Promise<LegacySession | undefined>
}

export interface CallMeta {
  sessionID: string
  initiator: "user" | "agent"
  interaction: "conversation-agent" | "conversation-subagent" | "conversation-compaction" | "conversation-background"
  sessionToken?: string
  vision: boolean
}

export type BillingMode = "discount" | "choice"

export interface FusionSettings {
  defaultTier: FusionTier
  /**
   * `discount`: Copilot's router picks the model of every phase and each call carries its
   * session token; a model of choice runs only when the router (or a legacy Auto session) covers
   * it. `choice`: Fusion's local policy and your choices pick models; a call carries a session
   * token only when the router picked that same model.
   */
  billing: BillingMode
  display: { progress: boolean; footer: boolean }
  review: { judgeThreshold: number; skipReadOnly: boolean; reviseWhenAllApprove: boolean; maxCritics: number }
  followUp: { driftThreshold: number }
  pins: Partial<Record<FusionTier, RolePins>>
  prefer: ModelChoice[]
  /** Picker entries that run the main pass on a model of choice, keyed by OpenCode model ID. */
  anchors: Record<string, ModelChoice>
  preferLocal: boolean
}

export interface FusionDeps {
  providerID: string
  pool(): Promise<PoolModel[]>
  languageModel(model: PoolModel, meta: CallMeta): LanguageModelV3
  providerOptions(model: PoolModel, effort?: ReasoningEffort): SharedV3ProviderOptions
  routing?: CopilotRouting
  settings: () => FusionSettings
  sessions: SessionStore
  health: ModelHealth
  plan(): CopilotPlan
  /** Server-advertised routing preferences: routing IDs and promotions per effort level. */
  autoTiers?(): AutoTierMetadata | undefined
  /**
   * Background jobs (shells, subagents, Code Mode, media) the session started at or after `since`
   * that are still running, from OpenCode's job list. Undefined when the job list is not observed,
   * in which case the tool calls that start background work stand in for it.
   */
  backgroundJobs?(sessionID: string, since: number): number | undefined
  onEvent?(sessionID: string, event: FusionEvent): void
  onTurn?(sessionID: string, record: TurnRecord): void
  /** Answers a `/fusion` command locally. */
  command?(input: { sessionID: string; args: string; pool: readonly PoolModel[]; modelId: string }): Promise<string>
  now?(): number
  id?(): string
}

export class FusionRouterUnavailableError extends Error {
  override readonly name = "FusionRouterUnavailableError"
}

const routerDown = (error: unknown) =>
  `Copilot's router is unavailable (${(error as Error)?.message ?? error}). Billing mode "discount" never sends a request outside a Copilot-routed session; retry, or set billing to "choice".`

type RequestKind = "primary" | "compaction" | "title" | "generate"

interface Binding {
  model: PoolModel
  effort?: ReasoningEffort
  selection: Selection
  sessionToken?: string
  /** Why a model of choice did not run, when it didn't. */
  note?: string
}

interface Phase {
  phaseId: string
  kind: FusionPhaseKind
  role: "solver"
  binding: Binding
  startedAt: number
  /** Index in the root prompt where this phase's injected messages go. */
  anchor: number
  inject: LanguageModelV3Message[]
  /** Final text is held back for review. */
  staged: boolean
  /** Emit phase events (not for a phase-free Single). */
  tracked: boolean
  usage: PhaseUsage
  steps: number
  fallback: boolean
  toolCalls: number
  mutatingToolCalls: number
  /** Tool calls that left work running in the background (a background shell or subagent). */
  backgroundToolCalls: number
  /** Text the phase produced, step by step. */
  output: string[]
  /** `assistant.fusion_phase_started` was emitted (or, untracked, the phase was announced). */
  started: boolean
  /** A completed or failed event closed the phase. */
  closed: boolean
}

interface Turn {
  key: string
  fusionId: string
  turnId: string
  tier: FusionTier
  /** The synthetic model selected for the session: the picker entry (`fusion`, `fusion-gpt-6.2-sol`). */
  syntheticModel: string
  /** The routing policy (`/auto` routing ID) that served the turn. */
  policy: string
  plan?: FusionPlan
  pattern: FusionPattern | "follow_up"
  phase: Phase
  startedAt: number
  usage: PhaseUsage
  models: ModelUse[]
  toolCalls: number
  mutatingToolCalls: number
  phaseCount: number
  degradedReason: string | null
  reviewSkippedReason?: ReviewSkippedReason
  scores: CapabilityScores
  anchorNote?: string
  finished: boolean
  /** Tool calls of tracked phases awaiting their results: tool call ID → opaque activity ID. */
  pendingTools: Map<string, string>
  /** The effort level changed while the turn was running. */
  selectionChanged: boolean
  awaitingBackgroundWork: boolean
}

type TurnBase = Omit<Turn, "pattern" | "phase" | "plan">

interface BindCtx {
  sessionID: string
  tier: FusionTier
  hasImage: boolean
  signal?: AbortSignal
  settings: FusionSettings
  /** Every model the account lists, healthy or not: Copilot's router may pick any of them. */
  universe: readonly PoolModel[]
}

interface RunCtx {
  options: LanguageModelV3CallOptions
  out: Out
  sessionID: string
  parent?: string
  kind: RequestKind
  tier: FusionTier
  anchor?: ModelChoice
  settings: FusionSettings
}

interface PoolCtx extends RunCtx {
  /** Models Fusion may choose: the account's pool without models cooling down. */
  pool: readonly PoolModel[]
  universe: readonly PoolModel[]
  prompt: LanguageModelV3Prompt
  image: boolean
}

interface TurnCtx extends PoolCtx {
  turn: Turn
  signal?: AbortSignal
}

/** Tools that only read: a first pass that used only these changed nothing in the workspace. */
const READ_ONLY_TOOL = /^(read|glob|grep|list|ls|webfetch|websearch|codesearch|skill|question|todoread|lsp[_-]?\w*|search\w*|fetch\w*|view\w*)$/i

const NO_SCORES: CapabilityScores = { reasoning: 0, codeGen: 0, debugging: 0, toolUse: 0 }

/** OpenCode's subagent tool: subagents always run in the background and report back when idle. */
const SUBAGENT_TOOL = "subagent"

/**
 * A tool call that leaves work running after it returns: a subagent, or a command started with
 * `background: true` (OpenCode's shell tool; `run_in_background` in other tool sets). Used only when
 * OpenCode's job list is not observed; it cannot see a command that moved to the background on timeout.
 */
function startsBackgroundWork(toolName: string, input: unknown): boolean {
  if (toolName === SUBAGENT_TOOL) return true
  let value = input
  if (typeof value === "string") {
    try {
      value = JSON.parse(value)
    } catch {
      return false
    }
  }
  if (!value || typeof value !== "object") return false
  const o = value as Record<string, unknown>
  return o.background === true || o.run_in_background === true || o.runInBackground === true
}

const encoder = new TextEncoder()
const utf8Length = (text: string) => encoder.encode(text).length

function failureOf(error: unknown): { failureReason: string; errorMessage?: string } {
  const status = (error as { statusCode?: number } | undefined)?.statusCode
  const failureReason =
    error instanceof FusionRouterUnavailableError ? "router_unavailable" : error instanceof NoModelAvailableError ? "no_model_available" : status ? `http_${status}` : "provider_error"
  return { failureReason, errorMessage: (error as Error | undefined)?.message?.slice(0, 200) }
}

/**
 * Copilot's charge for a call, in nano-AIU. Copilot reports it beside the usage, as
 * `copilot_usage.total_nano_aiu`, on the stream frame that carries the usage (the final Chat
 * Completions chunk, Anthropic's `message_delta`, or the Responses API's completed `response`) and
 * on a non-streamed response body.
 */
export function copilotCharge(frame: unknown): number | undefined {
  const at = (o: unknown) => {
    const usage = o && typeof o === "object" ? (o as Record<string, unknown>).copilot_usage : undefined
    const n = usage && typeof usage === "object" ? (usage as Record<string, unknown>).total_nano_aiu : undefined
    return typeof n === "number" && Number.isFinite(n) && n >= 0 ? n : undefined
  }
  return at(frame) ?? at(frame && typeof frame === "object" ? (frame as Record<string, unknown>).response : undefined)
}

function toUsage(u: LanguageModelV3Usage | undefined, model: PoolModel, charge?: number): PhaseUsage {
  const input = u?.inputTokens.total ?? 0
  const cached = u?.inputTokens.cacheRead ?? 0
  const cacheWrite = u?.inputTokens.cacheWrite ?? 0
  const output = u?.outputTokens.total ?? 0
  const cost = estimateCost(model, { input, cachedInput: cached, output, cacheWrite }) ?? 0
  return {
    requestCount: 1,
    inputTokens: input,
    outputTokens: output,
    cachedTokens: cached,
    cacheWriteTokens: cacheWrite,
    reasoningTokens: u?.outputTokens.reasoning ?? 0,
    cost,
    nanoAiu: charge ?? 0,
    billedRequests: charge === undefined ? 0 : 1,
    unbilledCost: charge === undefined ? cost : 0,
  }
}

function toV3Usage(u: PhaseUsage): LanguageModelV3Usage {
  return {
    inputTokens: { total: u.inputTokens, noCache: Math.max(0, u.inputTokens - u.cachedTokens), cacheRead: u.cachedTokens, cacheWrite: u.cacheWriteTokens },
    outputTokens: { total: u.outputTokens, text: Math.max(0, u.outputTokens - u.reasoningTokens), reasoning: u.reasoningTokens },
  }
}

function hasImage(message: LanguageModelV3Message | undefined): boolean {
  return !!message && message.role === "user" && message.content.some((p) => p.type === "file" && p.mediaType.startsWith("image/"))
}

/** Removes Fusion's own footer and progress from history so models never see them. */
export function cleanPrompt(prompt: LanguageModelV3Prompt, providerID: string): LanguageModelV3Prompt {
  // Earlier `/fusion` commands and their local replies are not part of the conversation.
  const dropped = new Set<number>()
  prompt.forEach((m, i) => {
    if (i === prompt.length - 1 || m.role !== "user" || !messageText(m).includes(COMMAND_MARK)) return
    dropped.add(i)
    if (prompt[i + 1]?.role === "assistant") dropped.add(i + 1)
  })
  return prompt.filter((_, i) => !dropped.has(i)).map((message) => {
    if (message.role !== "assistant") return message
    const content = message.content
      .filter((part) => !(part.type === "reasoning" && (part.providerOptions?.[providerID]?.progress === true || part.text.startsWith(PROGRESS_PREFIX))))
      .map((part) => {
        if (part.type !== "text") return part
        const at = part.text.indexOf(FOOTER_MARK)
        return at >= 0 ? { ...part, text: part.text.slice(0, at).trimEnd() } : part
      })
      .filter((part) => !(part.type === "text" && part.text.length === 0))
    return { ...message, content }
  })
}

const tokenEstimate = (prompt: LanguageModelV3Prompt) => Math.ceil(JSON.stringify(prompt).length / 4)
const lastUserText = (prompt: LanguageModelV3Prompt) => messageText(prompt[lastUserIndex(prompt)] ?? { role: "system", content: "" })

/** Writes stream parts for one `doStream` call. */
class Out {
  private n = 0
  readonly usage = emptyUsage()
  constructor(
    private readonly controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>,
    private readonly providerID: string,
    private readonly showProgress: boolean,
  ) {}
  part(p: LanguageModelV3StreamPart) {
    this.controller.enqueue(p)
  }
  nextId(prefix: string) {
    return `${prefix}-${++this.n}`
  }
  progress(line: string | undefined) {
    if (!line || !this.showProgress) return
    const id = this.nextId("fusion-progress")
    const meta = { [this.providerID]: { progress: true } }
    this.part({ type: "reasoning-start", id, providerMetadata: meta })
    this.part({ type: "reasoning-delta", id, delta: `${PROGRESS_PREFIX}${line}\n` })
    this.part({ type: "reasoning-end", id, providerMetadata: meta })
  }
  text(text: string) {
    if (!text) return
    const id = this.nextId("fusion-text")
    this.part({ type: "text-start", id })
    // Hand the held-back answer over in chunks so it renders like a stream.
    for (let i = 0; i < text.length; i += 400) this.part({ type: "text-delta", id, delta: text.slice(i, i + 400) })
    this.part({ type: "text-end", id })
  }
}

interface StepResult {
  finishReason: LanguageModelV3StreamPart & { type: "finish" }
  toolCalls: number
  mutatingToolCalls: number
  /** All text of the step. */
  text: string
  /** The step's final text, held back for review (staged phases only). */
  heldText: string
  emittedAnything: boolean
}

export class FusionLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3"
  readonly supportedUrls = {}
  private readonly turns = new Map<string, Turn>()
  /** Router tokens per session, keyed by routing tier and model, kept in memory only. */
  private readonly tokens = new Map<string, Map<string, { token: string; until: number }>>()

  constructor(
    readonly modelId: string,
    private readonly deps: FusionDeps,
  ) {}

  get provider() {
    return this.deps.providerID
  }

  private now() {
    return this.deps.now?.() ?? Date.now()
  }
  private newId() {
    return this.deps.id?.() ?? crypto.randomUUID()
  }

  async doGenerate(options: LanguageModelV3CallOptions) {
    const { stream } = await this.doStream(options)
    const reader = stream.getReader()
    const content: Array<{ type: "text"; text: string } | { type: "reasoning"; text: string } | Extract<LanguageModelV3StreamPart, { type: "tool-call" }>> = []
    let finish: Extract<LanguageModelV3StreamPart, { type: "finish" }> | undefined
    let text = ""
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      if (value.type === "text-delta") text += value.delta
      if (value.type === "tool-call") content.push(value)
      if (value.type === "finish") finish = value
      if (value.type === "error") throw value.error
    }
    if (text) content.unshift({ type: "text", text })
    return {
      content,
      finishReason: finish?.finishReason ?? { unified: "stop" as const, raw: "stop" },
      usage: finish?.usage ?? toV3Usage(emptyUsage()),
      providerMetadata: finish?.providerMetadata,
      warnings: [],
    }
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const settings = this.deps.settings()
    const headers = options.headers ?? {}
    const sessionID = headers[SESSION_HEADER] ?? `anon-${stableHash(messageText(options.prompt.find((m) => m.role === "user") ?? { role: "system", content: "" }))}`
    const parent = headers[PARENT_SESSION_HEADER]
    const kind = ((headers[KIND_HEADER] as RequestKind | undefined) ?? "primary") as RequestKind
    const own = options.providerOptions?.[this.deps.providerID] as Record<string, unknown> | undefined
    const tier = normalizeFusionTier(own?.fusionTier) ?? normalizeFusionTier(this.modelId.replace(/^fusion-?/, "")) ?? settings.defaultTier
    const anchor = settings.anchors[this.modelId]
    const abort = new AbortController()
    const signal = options.abortSignal ? AbortSignal.any([abort.signal, options.abortSignal]) : abort.signal
    let task: Promise<void> | undefined
    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        const out = new Out(controller, this.deps.providerID, settings.display.progress)
        out.part({ type: "stream-start", warnings: [] })
        task = this.run({ options: { ...options, abortSignal: signal }, out, sessionID, parent, kind, tier, anchor, settings })
          .then(() => controller.close())
          .catch((error) => {
            if (signal.aborted) {
              try {
                controller.close()
              } catch {}
              return
            }
            controller.error(error)
          })
      },
      cancel: async () => {
        abort.abort()
        await task
      },
    })
    return { stream }
  }

  private emit(sessionID: string, event: FusionEvent, out?: Out, pool?: readonly PoolModel[]) {
    this.deps.onEvent?.(sessionID, event)
    if (out) out.progress(progressLine(event, (id) => this.label(pool ?? [], id)))
  }

  private label(pool: readonly PoolModel[], id: string | undefined) {
    return displayName(pool, id)
  }

  // ---------------------------------------------------------------- routing

  private cachedToken(sessionID: string, tier: FusionTier, model: string): string | undefined {
    const t = this.tokens.get(sessionID)?.get(`${tier}\u0000${model}`)
    // Renew early so a long request cannot outlive its token.
    return t && t.until - 5 * 60_000 > this.now() ? t.token : undefined
  }

  /** Tokens are kept per routing tier: one minted for Standard does not bill a Max call. */
  private rememberToken(sessionID: string, tier: FusionTier, model: string, token: string, until: number) {
    let m = this.tokens.get(sessionID)
    if (!m) {
      m = new Map()
      this.tokens.set(sessionID, m)
      if (this.tokens.size > 200) this.tokens.delete(this.tokens.keys().next().value!)
    }
    m.set(`${tier}\u0000${model}`, { token, until })
  }

  /** Asks Copilot's router for a model and session token. */
  private async askRouter(input: { prompt: string; tier: FusionTier; hasImage: boolean; sessionID: string; signal?: AbortSignal }, universe: readonly PoolModel[]): Promise<RouterAnswer | undefined> {
    if (!this.deps.routing) return undefined
    const answer = await this.deps.routing.route(input)
    const model = findModel(universe, answer.model)
    if (model) this.rememberToken(input.sessionID, input.tier, model.id, answer.sessionToken, answer.expiresAt)
    return answer
  }

  /** A legacy Auto session token that covers this model, when Copilot offers one. */
  private async legacyToken(ctx: BindCtx, model: PoolModel): Promise<string | undefined> {
    const legacy = await this.deps.routing?.legacySession?.({ hints: [model.id], signal: ctx.signal }).catch(() => undefined)
    if (!legacy?.availableModels.some((m) => findModel([model], m))) return undefined
    this.rememberToken(ctx.sessionID, ctx.tier, model.id, legacy.sessionToken, legacy.expiresAt)
    return legacy.sessionToken
  }

  /**
   * Binds a planned role to a concrete model and, when Copilot's router covers it, a session token.
   * In `discount` billing, the router picks the model; a model of choice runs only when covered.
   * The effort is normalized to one the bound model supports.
   */
  private async bind(ctx: BindCtx, planned: { model: string; effort?: ReasoningEffort; selection: Selection }, routerPrompt: string, prefetched?: RouterAnswer): Promise<Binding> {
    const model = findModel(ctx.universe, planned.model)
    if (!model) throw new NoModelAvailableError(`Model ${planned.model} is not available.`)
    const effort = clampEffort(model, planned.effort)
    const cached = this.cachedToken(ctx.sessionID, ctx.tier, model.id)
    if (cached) return { model, effort, selection: planned.selection === "fusion" ? "copilot" : planned.selection, sessionToken: cached }
    if (ctx.settings.billing === "choice") return { model, effort, selection: planned.selection }

    // Discount billing: the router decides.
    let answer: RouterAnswer | undefined = prefetched
    try {
      answer ??= await this.askRouter({ prompt: routerPrompt, tier: ctx.tier, hasImage: ctx.hasImage, sessionID: ctx.sessionID, signal: ctx.signal }, ctx.universe)
    } catch (error) {
      throw new FusionRouterUnavailableError(routerDown(error))
    }
    if (!answer) throw new FusionRouterUnavailableError('Billing mode "discount" needs Copilot\'s router, which is not configured.')
    const routed = findModel(ctx.universe, answer.model)
    if (routed?.id === model.id) return { model, effort, selection: "copilot", sessionToken: answer.sessionToken }
    // A legacy Auto session covers a list of models with one token; use it for a model of choice,
    // or the deterministic fallback model, when it lists the model.
    if (planned.selection === "pinned" || planned.selection === "preferred" || planned.selection === "fallback") {
      const token = await this.legacyToken(ctx, model)
      if (token) return { model, effort, selection: planned.selection === "fallback" ? "fallback" : "copilot", sessionToken: token }
    }
    if (!routed) throw new FusionRouterUnavailableError(`Copilot's router picked ${answer.model}, which is not in this account's model list.`)
    const note =
      planned.selection === "pinned" || planned.selection === "preferred"
        ? `Copilot's router picked ${routed.name} instead of ${model.name}; Fusion used ${routed.name} to keep the discount`
        : undefined
    return { model: routed, effort: clampEffort(routed, planned.effort), selection: "copilot", sessionToken: answer.sessionToken, note }
  }

  private bindCtxOf(ctx: TurnCtx): BindCtx {
    return { sessionID: ctx.sessionID, tier: ctx.turn.tier, hasImage: ctx.image, signal: ctx.signal, settings: ctx.settings, universe: ctx.universe }
  }

  // ---------------------------------------------------------------- run

  private async run(ctx: RunCtx): Promise<void> {
    const { options, out, sessionID } = ctx
    const universe = await this.deps.pool()
    const pool = universe.filter((m) => this.deps.health.healthy(m.id) || m.lts)
    const prompt = cleanPrompt(options.prompt, this.deps.providerID)
    const userIdx = lastUserIndex(prompt)
    const user = prompt[userIdx]
    const image = hasImage(user)
    const signal = options.abortSignal
    const poolCtx: PoolCtx = { ...ctx, pool, universe, prompt, image }

    if (ctx.kind === "compaction") return this.runCompaction(poolCtx)
    if (ctx.kind === "title" || ctx.kind === "generate") return this.runAuxiliary(poolCtx)

    const userText = user ? messageText(user) : ""
    const key = `${userIdx}:${stableHash(userText)}`
    const fresh = userIdx === prompt.length - 1
    const marked = userText.indexOf(COMMAND_MARK)
    if (fresh && marked >= 0 && this.deps.command) {
      const text = await this.deps.command({ sessionID, args: userText.slice(marked + COMMAND_MARK.length).trim(), pool, modelId: this.modelId })
      out.text(text)
      out.part({ type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage: toV3Usage(emptyUsage()) })
      return
    }
    let turn = this.turns.get(sessionID)
    // The effort level changed between steps of a running turn: it keeps its route, unreviewed.
    if (turn && !turn.finished && !fresh && turn.key === key && turn.tier !== ctx.tier) turn.selectionChanged = true
    if (fresh || !turn || turn.key !== key || turn.finished) {
      // A new user message while the previous turn was still working ends that turn.
      if (turn && !turn.finished) await this.abandon(sessionID, turn).catch(() => undefined)
      turn = await this.startTurn({ ...poolCtx, userIdx, userText, key, recovered: !fresh })
    }
    try {
      await this.advance({ ...poolCtx, turn, signal })
    } catch (error) {
      if (signal?.aborted) await this.abandon(sessionID, turn).catch(() => undefined)
      else await this.failTurn(sessionID, turn, error).catch(() => undefined)
      throw error
    }
  }

  /** Streams one model call straight through (titles, transient generations, compaction summaries). */
  private async pipe(ctx: PoolCtx, binding: Binding, meta: CallMeta, usage?: PhaseUsage) {
    const lm = this.deps.languageModel(binding.model, meta)
    const { stream } = await lm.doStream({
      ...ctx.options,
      prompt: ctx.prompt,
      headers: undefined,
      // Raw frames carry Copilot's charge for the call.
      includeRawChunks: true,
      maxOutputTokens: ctx.options.maxOutputTokens ? Math.min(ctx.options.maxOutputTokens, binding.model.output) : undefined,
      providerOptions: this.deps.providerOptions(binding.model, binding.effort),
    })
    const reader = stream.getReader()
    let charge: number | undefined
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      if (value.type === "stream-start") continue
      if (value.type === "error") throw value.error
      if (value.type === "raw") {
        charge = copilotCharge(value.rawValue) ?? charge
        if (!ctx.options.includeRawChunks) continue
      }
      if (value.type === "finish" && usage) addUsage(usage, toUsage(value.usage, binding.model, charge))
      ctx.out.part(value)
    }
  }

  /** Titles and transient generations: the Fast level, one model, no workflow. */
  private async runAuxiliary(ctx: PoolCtx) {
    const { sessionID, pool, prompt, image } = ctx
    const plan = route({ tier: "fast", scores: NO_SCORES, pool, hasImage: image, promptTokens: tokenEstimate(prompt), fusionId: "aux", turnId: "aux" })
    const bindCtx: BindCtx = { sessionID, tier: "fast", hasImage: image, signal: ctx.options.abortSignal, settings: ctx.settings, universe: ctx.universe }
    const binding = await this.bind(bindCtx, { model: plan.primaryModel, effort: plan.primaryReasoningEffort, selection: "fusion" }, lastUserText(prompt))
    await this.pipe(ctx, binding, { sessionID, initiator: "agent", interaction: "conversation-background", sessionToken: binding.sessionToken, vision: image })
  }

  /**
   * A compaction turn. It routes as Copilot does (`turnKind: "compaction"`): the conversation's
   * model, which holds the cache, writes the summary when the last route recommends reusing it and
   * it fits; otherwise the turn routes again. Compaction is a cache boundary, so the next user turn
   * routes again. Its events go to the event log only, so the summary carries no progress lines.
   */
  private async runCompaction(ctx: PoolCtx) {
    const { sessionID, settings, pool, universe, prompt, image, tier } = ctx
    const signal = ctx.options.abortSignal
    const state = await this.deps.sessions.get(sessionID)
    const fusionId = this.newId()
    const attemptId = this.newId()
    const started = this.now()
    let policy = routingIdsFor(tier, this.deps.autoTiers?.())[0] ?? tier
    this.emit(sessionID, { type: "session.fusion_route_started", data: { attemptId, policy, syntheticModel: this.modelId, turnKind: "compaction" } })
    const promptTokens = tokenEstimate(prompt)
    const routerPrompt = lastUserText(prompt) || "Summarize this conversation."
    const previous = findModel(pool, state.followUpModel)
    const reuse = !!previous && state.nextCompactionTurn !== "reroute" && previous.context >= promptTokens
    let answer: RouterAnswer | undefined
    if (!reuse) {
      try {
        answer = await this.askRouter({ prompt: routerPrompt, tier, hasImage: image, sessionID, signal }, universe)
        policy = answer?.policy ?? policy
      } catch (error) {
        if (settings.billing === "discount") {
          this.emit(sessionID, {
            type: "session.fusion_route_failed",
            data: { attemptId, fusionId, policy, syntheticModel: this.modelId, reason: "router_unavailable", errorMessage: (error as Error).message, fallbackModel: "none", routingLatencyMs: this.now() - started },
          })
          throw new FusionRouterUnavailableError(routerDown(error))
        }
      }
    }
    const plan = route({
      tier,
      scores: NO_SCORES,
      pool,
      hasImage: image,
      promptTokens,
      routerModel: answer?.model,
      pins: reuse ? { primary: { model: previous!.id, effort: state.followUpEffort as ReasoningEffort | undefined } } : undefined,
      previousRoot: state.followUpModel,
      forcePattern: "single",
      fusionId,
      turnId: fusionId,
      syntheticModel: this.modelId,
      policy,
      now: () => this.now(),
    })
    if (reuse && plan.primaryModel === previous!.id) plan.primarySelection = "sticky"
    plan.routingLatencyMs = this.now() - started
    this.emit(sessionID, { type: "session.fusion_resolved", data: plan })
    const bindCtx: BindCtx = { sessionID, tier, hasImage: image, signal, settings, universe }
    const binding = await this.bind(bindCtx, { model: plan.primaryModel, effort: plan.primaryReasoningEffort, selection: plan.primarySelection }, routerPrompt, answer)
    const turn: Turn = { ...this.turnBase({ key: "compaction", fusionId, turnId: fusionId, tier, policy, scores: NO_SCORES }), plan, pattern: "single", phase: this.newPhase("primary", binding, prompt.length, false, false) }
    turn.startedAt = started
    state.rerouteNext = true
    await this.deps.sessions.save(state)
    try {
      await this.pipe(ctx, binding, { sessionID, initiator: "agent", interaction: "conversation-compaction", sessionToken: binding.sessionToken, vision: image }, turn.usage)
    } catch (error) {
      turn.finished = true
      const aborted = !!signal?.aborted
      this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, aborted ? "cancelled" : "failed", null, aborted ? {} : failureOf(error)) })
      throw error
    }
    turn.finished = true
    this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, "completed", binding.model.id) })
  }

  private turnBase(init: { key: string; fusionId: string; turnId: string; tier: FusionTier; policy: string; scores: CapabilityScores }): TurnBase {
    return {
      ...init,
      syntheticModel: this.modelId,
      startedAt: this.now(),
      usage: emptyUsage(),
      models: [],
      toolCalls: 0,
      mutatingToolCalls: 0,
      phaseCount: 0,
      degradedReason: null,
      finished: false,
      pendingTools: new Map(),
      selectionChanged: false,
      awaitingBackgroundWork: false,
    }
  }

  private async startTurn(ctx: PoolCtx & { userIdx: number; userText: string; key: string; recovered: boolean }): Promise<Turn> {
    const { sessionID, settings, pool, universe, out, tier } = ctx
    const state = await this.deps.sessions.get(sessionID)
    const fusionId = this.newId()
    const turnId = this.newId()
    const scoresLocal = scoreTurn({
      prompt: ctx.userText,
      priorTurns: ctx.prompt.slice(0, ctx.userIdx).filter((m) => m.role === "user").length,
      historyChars: ctx.prompt.slice(0, ctx.userIdx).reduce((n, m) => n + messageText(m).length, 0),
      toolCount: ctx.options.tools?.length ?? 0,
      hasImage: ctx.image,
      fileRefs: ctx.prompt[ctx.userIdx]?.role === "user" ? (ctx.prompt[ctx.userIdx] as Extract<LanguageModelV3Message, { role: "user" }>).content.filter((p) => p.type === "file").length : 0,
    })
    const pins: RolePins = { ...settings.pins[tier] }
    const sessionPin = state.pin ? parseChoice(state.pin) : undefined
    const anchor = sessionPin ?? ctx.anchor
    if (anchor) {
      pins.primary = anchor
      pins.repair ??= anchor
    }
    const promptTokens = tokenEstimate(ctx.prompt)

    // Reuse the conversation's model without routing when the router recommended it and the
    // task has not changed character: the conversation keeps its prompt cache.
    const followUp = findModel(pool, state.followUpModel)
    const reuse =
      !ctx.recovered &&
      !!followUp &&
      state.nextUserTurn === "reuse_primary" &&
      !state.rerouteNext &&
      state.tier === tier &&
      (!anchor || findModel([followUp], anchor.model)) &&
      (!state.anchorScores || drift(scoresLocal, state.anchorScores) < settings.followUp.driftThreshold) &&
      followUp.context >= promptTokens + 4_000 &&
      (!ctx.image || followUp.vision)

    const base = this.turnBase({ key: ctx.key, fusionId, turnId, tier, policy: routingIdsFor(tier, this.deps.autoTiers?.())[0] ?? tier, scores: scoresLocal })
    const bindCtx: BindCtx = { sessionID, tier, hasImage: ctx.image, signal: ctx.options.abortSignal, settings, universe }

    if (reuse || ctx.recovered) {
      const model = followUp ?? pool.find((m) => m.inFusionPool) ?? pool[0]
      if (!model) throw new NoModelAvailableError("No Copilot Fusion model is available.")
      const binding = await this.bind(bindCtx, { model: model.id, effort: state.followUpEffort as ReasoningEffort | undefined, selection: anchor ? "pinned" : "sticky" }, ctx.userText)
      const turn: Turn = { ...base, pattern: "follow_up", phase: this.newPhase("follow_up", binding, ctx.prompt.length, false, true) }
      state.turnsSinceAnchor += 1
      this.turns.set(sessionID, turn)
      out.progress(`Continuing with ${binding.model.name}${binding.note ? ` (${binding.note})` : ""}`)
      return turn
    }

    const attemptId = this.newId()
    const routeStarted = this.now()
    this.emit(sessionID, { type: "session.fusion_route_started", data: { attemptId, policy: base.policy, syntheticModel: base.syntheticModel, turnKind: "user" } }, out, pool)

    // Copilot's router: capability scores, and (for Single, or in discount billing) the model.
    let answer: RouterAnswer | undefined
    try {
      answer = await this.askRouter({ prompt: ctx.userText, tier, hasImage: ctx.image, sessionID, signal: ctx.options.abortSignal }, universe)
    } catch (error) {
      if (settings.billing === "discount") return this.routeFailedTurn({ ...ctx, base, bindCtx, attemptId, routeStarted }, error)
      out.progress(`Copilot's router is unavailable (${(error as Error).message}); routing locally, at the standard rate`)
    }
    if (answer?.policy) base.policy = answer.policy
    const scores = normalizeRouterScores(answer?.scores as unknown as Record<string, unknown>) ?? answer?.scores ?? scoresLocal
    const subagent = !!ctx.parent
    let plan: FusionPlan
    try {
      plan = route({
        tier,
        scores,
        pool,
        previousRoot: state.followUpModel,
        routerModel: answer?.model,
        routerPrimary: settings.billing === "discount",
        hasImage: ctx.image,
        promptTokens,
        pins,
        prefer: settings.prefer,
        // Fusion works separately from subagents and doesn't start them: a subagent turn runs Single.
        forcePattern: subagent ? "single" : undefined,
        maxCritics: settings.review.maxCritics,
        preferLocal: settings.preferLocal,
        fusionId,
        turnId,
        syntheticModel: base.syntheticModel,
        policy: base.policy,
        now: () => this.now(),
      })
    } catch (error) {
      this.emit(sessionID, {
        type: "session.fusion_route_failed",
        data: { attemptId, fusionId, policy: base.policy, syntheticModel: base.syntheticModel, reason: "no_route", errorMessage: (error as Error).message, fallbackModel: "none", routingLatencyMs: this.now() - routeStarted },
      }, out, pool)
      throw error
    }
    if (settings.billing === "discount" && answer) {
      // The router's pick runs the main pass unless a model of choice is covered (see bind). The
      // plan already chose it when it was eligible; a pick that is cooling down or did not fit the
      // root phase's limits still runs, since it is the discounted route.
      const routed = findModel(universe, answer.model)
      if (routed && plan.primarySelection !== "pinned" && plan.primarySelection !== "preferred") {
        plan.primaryModel = routed.id
        plan.primarySelection = "copilot"
        plan.followUpModel = routed.id
      }
    }
    if (settings.billing === "discount" && plan.pattern !== "single") {
      // Every role must run on a Copilot-routed model. Bind them now, in parallel, so the
      // workflow announced below names the models that will actually run.
      const bindRole = (model: string, effort: ReasoningEffort | undefined, selection: Selection, text: string) => this.bind(bindCtx, { model, effort, selection }, text)
      if (plan.pattern === "cascade") {
        const [judge, repair] = await Promise.all([
          bindRole(plan.judgeModel!, plan.judgeReasoningEffort, plan.judgeSelection ?? "fusion", `Review this solution: ${ctx.userText}`),
          bindRole(plan.repairModel ?? plan.primaryModel, plan.repairReasoningEffort, plan.repairSelection ?? "fusion", ctx.userText),
        ])
        Object.assign(plan, {
          judgeModel: judge.model.id,
          judgeReasoningEffort: judge.effort,
          judgeSelection: judge.selection,
          repairModel: repair.model.id,
          repairReasoningEffort: repair.effort,
          repairSelection: repair.selection,
          secondaryModel: judge.model.id,
        })
      } else {
        const critics = await Promise.all(plan.critics!.map((c) => bindRole(c.model, c.reasoningEffort, c.selection, `Critique this solution: ${ctx.userText}`)))
        plan.critics = critics.map((b, i) => ({ phaseId: plan.critics![i]!.phaseId, model: b.model.id, reasoningEffort: b.effort, selection: b.selection }))
        plan.secondaryModel = critics[0]?.model.id ?? null
      }
      plan.hint = describePlan(plan, pool)
    }
    plan.routingLatencyMs = this.now() - routeStarted
    this.emit(sessionID, { type: "session.fusion_resolved", data: plan }, out, pool)

    const binding = await this.bind(bindCtx, { model: plan.primaryModel, effort: plan.primaryReasoningEffort, selection: plan.primarySelection }, ctx.userText, answer)
    if (binding.model.id !== plan.primaryModel) {
      plan.primaryModel = binding.model.id
      plan.followUpModel = binding.model.id
    }
    if (binding.note) out.progress(binding.note)
    const firstKind: FusionPhaseKind = plan.pattern === "critique" ? "draft" : "primary"
    const staged = plan.pattern !== "single"
    const turn: Turn = { ...base, plan, pattern: plan.pattern, scores, anchorNote: binding.note, phase: this.newPhase(firstKind, binding, ctx.prompt.length, staged, staged) }
    state.anchorScores = scores
    state.turnsSinceAnchor = 0
    state.rerouteNext = false
    this.turns.set(sessionID, turn)
    return turn
  }

  /**
   * Copilot's router could not route the turn in discount billing. As Copilot does, the
   * deterministic fallback model runs the turn under the same Fusion ID, when a legacy Auto session
   * covers it so the call is still Copilot-routed. Otherwise the request fails rather than go out
   * unrouted.
   */
  private async routeFailedTurn(ctx: PoolCtx & { base: TurnBase; bindCtx: BindCtx; attemptId: string; routeStarted: number }, error: unknown): Promise<Turn> {
    const { sessionID, settings, pool, out, tier, base } = ctx
    const pin = settings.pins[tier]?.fallback
    const fits = (m: PoolModel) => m.tools && (!ctx.image || m.vision) && m.context >= tokenEstimate(ctx.prompt) + 4_000
    const candidate = [findModel(pool, pin?.model), pool.find((m) => m.lts)].find((m): m is PoolModel => !!m && fits(m))
    let binding: Binding | undefined
    if (candidate) {
      const token = await this.legacyToken(ctx.bindCtx, candidate)
      if (token) binding = { model: candidate, effort: clampEffort(candidate, pin?.effort), selection: "fallback", sessionToken: token }
    }
    this.emit(sessionID, {
      type: "session.fusion_route_failed",
      data: {
        attemptId: ctx.attemptId,
        fusionId: base.fusionId,
        policy: base.policy,
        syntheticModel: base.syntheticModel,
        reason: "router_unavailable",
        errorMessage: (error as Error).message,
        fallbackModel: binding?.model.id ?? "none",
        routingLatencyMs: this.now() - ctx.routeStarted,
      },
    }, out, pool)
    if (!binding) throw new FusionRouterUnavailableError(routerDown(error))
    const turn: Turn = { ...base, pattern: "single", degradedReason: "route_failed", phase: this.newPhase("primary", binding, ctx.prompt.length, false, true) }
    this.turns.set(sessionID, turn)
    return turn
  }

  private newPhase(kind: FusionPhaseKind, binding: Binding, anchor: number, staged: boolean, tracked: boolean, inject: LanguageModelV3Message[] = []): Phase {
    return {
      phaseId: this.newId(),
      kind,
      role: "solver",
      binding,
      startedAt: this.now(),
      anchor,
      inject,
      staged,
      tracked,
      usage: emptyUsage(),
      steps: 0,
      fallback: false,
      toolCalls: 0,
      mutatingToolCalls: 0,
      backgroundToolCalls: 0,
      output: [],
      started: false,
      closed: false,
    }
  }

  /**
   * Whether a first pass ended with background work still running. OpenCode's job list decides when
   * the plugin observes it: work the turn started and that has not finished. Otherwise, the tool
   * calls that start background work stand in for it.
   */
  private leftBackgroundWork(sessionID: string, turn: Turn, phase: Phase): boolean {
    const running = this.deps.backgroundJobs?.(sessionID, turn.startedAt)
    return running === undefined ? phase.backgroundToolCalls > 0 : running > 0
  }

  private phaseBase(turn: Turn, phase: Phase) {
    return {
      fusionId: turn.fusionId,
      phaseId: phase.phaseId,
      phaseKind: phase.kind,
      role: phase.role,
      conversationScope: "root" as const,
      model: phase.binding.model.id,
      pattern: (turn.plan?.pattern ?? "single") as FusionPattern,
      reasoningEffort: phase.binding.effort,
    }
  }

  private startPhase(ctx: TurnCtx, phase: Phase) {
    if (phase.started) return
    phase.started = true
    if (phase.tracked) {
      ctx.turn.phaseCount += 1
      this.emit(ctx.sessionID, { type: "assistant.fusion_phase_started", data: this.phaseBase(ctx.turn, phase) }, ctx.out, ctx.pool)
    } else if (ctx.turn.pattern === "single") {
      ctx.out.progress(`Running ${phase.binding.model.name}${phase.binding.effort ? ` (${phase.binding.effort} effort)` : ""}`)
    }
  }

  /** Content-safe activity of a running tracked phase (`assistant.fusion_phase_activity`). */
  private activity(sessionID: string, turn: Turn, phase: Phase, activity: "model_output" | "tool_started" | "tool_completed", extra: { toolCallId?: string; totalResponseSizeBytes?: number } = {}) {
    if (!phase.tracked) return
    const { model: _model, reasoningEffort: _effort, ...base } = this.phaseBase(turn, phase)
    this.emit(sessionID, { type: "assistant.fusion_phase_activity", data: { ...base, activity, ...extra } })
  }

  /** Reports `tool_completed` for tool calls whose results OpenCode has added to the prompt. */
  private reportToolResults(ctx: TurnCtx, phase: Phase) {
    const { turn } = ctx
    if (!turn.pendingTools.size) return
    for (const message of ctx.prompt) {
      if (message.role !== "tool") continue
      for (const part of message.content) {
        if (part.type !== "tool-result") continue
        const id = turn.pendingTools.get(part.toolCallId)
        if (!id) continue
        turn.pendingTools.delete(part.toolCallId)
        this.activity(ctx.sessionID, turn, phase, "tool_completed", { toolCallId: id })
      }
    }
  }

  /** Runs root-scope steps until the turn needs OpenCode to execute tools, or finishes. */
  private async advance(ctx: TurnCtx) {
    const { turn, out, sessionID, pool, settings } = ctx
    for (;;) {
      this.startPhase(ctx, turn.phase)
      const step = await this.rootStep(ctx, turn.phase)
      // The phase that ran: a failed phase may have degraded to its fallback.
      const phase = turn.phase
      if (step.toolCalls > 0) {
        out.part({ type: "finish", finishReason: step.finishReason.finishReason, usage: toV3Usage(out.usage), providerMetadata: this.metadata(turn, pool) })
        return
      }

      // The phase produced its final answer.
      const durationMs = this.now() - phase.startedAt
      // A staged phase is a first pass (Cascade primary or Critique draft).
      const leftBackgroundWork = phase.staged && this.leftBackgroundWork(sessionID, turn, phase)
      if (phase.tracked) {
        const firstPass = phase.staged
        this.emit(sessionID, {
          type: "assistant.fusion_phase_completed",
          data: {
            ...this.phaseBase(turn, phase),
            status: "succeeded",
            content: phase.output.join("\n\n"),
            verdict: null,
            durationMs,
            usage: phase.usage,
            readOnly: firstPass && phase.toolCalls > 0 && phase.mutatingToolCalls === 0 ? true : undefined,
            endedWithBackgroundWork: firstPass && leftBackgroundWork ? true : undefined,
          },
        }, phase.staged ? out : undefined, pool)
        phase.closed = true
      }
      this.recordModel(turn, phase.binding, phaseLabel(phase.kind, turn.plan?.pattern), phase.usage)

      if (!phase.staged) {
        await this.complete(ctx, phase, step, "")
        return
      }

      // Review the held-back first pass, unless Copilot would commit it unreviewed.
      const draft = step.heldText
      const plan = turn.plan!
      const skip: ReviewSkippedReason | undefined = turn.selectionChanged
        ? "selection_changed"
        : leftBackgroundWork
          ? "awaiting_background_work"
          : settings.review.skipReadOnly && turn.toolCalls > 0 && turn.mutatingToolCalls === 0
            ? "read_only_first_pass"
            : undefined
      if (skip) {
        turn.reviewSkippedReason = skip
        // Background work's completion notices continue the conversation.
        if (skip === "awaiting_background_work") turn.awaitingBackgroundWork = true
        await this.complete(ctx, phase, step, draft)
        return
      }
      if (ctx.signal?.aborted) {
        turn.reviewSkippedReason = "user_halted"
        await this.abandon(sessionID, turn)
        return
      }
      const reviewCtx = reviewContext(ctx.prompt, draft)
      if (plan.pattern === "cascade") {
        const review = await this.review(ctx, "judge", plan.judgeModel!, plan.judgeReasoningEffort, plan.judgeSelection ?? "fusion", judgePrompt(reviewCtx))
        if (!review || judgeAccepts(review, settings.review.judgeThreshold)) {
          if (!review) turn.degradedReason = "judge_failed"
          await this.complete(ctx, phase, step, draft)
          return
        }
        const repair = await this.bind(this.bindCtxOf(ctx), { model: plan.repairModel ?? plan.primaryModel, effort: plan.repairReasoningEffort, selection: plan.repairSelection ?? "fusion" }, `${reviewCtx.task}\n\n${review.feedback ?? ""}`)
        if (repair.note) out.progress(repair.note)
        turn.phase = this.newPhase("repair", repair, ctx.prompt.length, false, true, [
          { role: "assistant", content: [{ type: "text", text: draft }] },
          { role: "user", content: [{ type: "text", text: repairInstruction(review) }] },
        ])
        continue
      }
      // Critique
      const critics = plan.critics ?? []
      const reviews = (
        await Promise.all(critics.map((c, i) => this.review(ctx, "critic", c.model, c.reasoningEffort, c.selection, criticPrompt(reviewCtx, i + 1, critics.length), c.phaseId)))
      ).filter((r): r is Review => !!r)
      if (reviews.length === 0) {
        turn.degradedReason = "critics_failed"
        await this.complete(ctx, phase, step, draft)
        return
      }
      if (!settings.review.reviseWhenAllApprove && reviews.every((r) => r.assessment === "approve")) {
        await this.complete(ctx, phase, step, draft)
        return
      }
      // The drafting model revises with the combined feedback.
      turn.phase = this.newPhase("revision", { ...phase.binding }, ctx.prompt.length, false, true, [
        { role: "assistant", content: [{ type: "text", text: draft }] },
        { role: "user", content: [{ type: "text", text: revisionInstruction(reviews) }] },
      ])
    }
  }

  private recordModel(turn: Turn, binding: Binding, phase: string, usage: PhaseUsage, verdict?: "accept" | "reject") {
    turn.models.push({ model: binding.model.id, name: binding.model.name, phase, verdict, usage: { ...usage }, selection: binding.selection, routed: !!binding.sessionToken })
  }

  /**
   * One root-scope model call. Streams reasoning and tool calls; holds final text back when staged.
   * When the call fails, the phase degrades once to the deterministic fallback model, as Copilot
   * does; `turn.phase` is then the fallback phase.
   */
  private async rootStep(ctx: TurnCtx, phase: Phase): Promise<StepResult> {
    const { turn, out, sessionID, pool } = ctx
    this.reportToolResults(ctx, phase)
    const first = turn.usage.requestCount === 0
    const attempt = async (p: Phase): Promise<StepResult> => {
      const binding = p.binding
      const at = Math.min(p.anchor, ctx.prompt.length)
      const prompt: LanguageModelV3Prompt = p.inject.length ? [...ctx.prompt.slice(0, at), ...p.inject, ...ctx.prompt.slice(at)] : ctx.prompt
      const meta: CallMeta = {
        sessionID,
        initiator: first && p.steps === 0 ? "user" : "agent",
        interaction: ctx.parent ? "conversation-subagent" : "conversation-agent",
        sessionToken: binding.sessionToken,
        vision: ctx.image,
      }
      const lm = this.deps.languageModel(binding.model, meta)
      const call = this.now()
      const { stream } = await lm.doStream({
        ...ctx.options,
        prompt,
        headers: undefined,
        // Raw frames carry Copilot's charge for the call; they are not passed on.
        includeRawChunks: true,
        maxOutputTokens: ctx.options.maxOutputTokens ? Math.min(ctx.options.maxOutputTokens, binding.model.output) : undefined,
        providerOptions: this.deps.providerOptions(binding.model, binding.effort),
      })
      const reader = stream.getReader()
      const held: LanguageModelV3StreamPart[] = []
      let text = ""
      let flushed = !p.staged
      let emittedAnything = false
      let toolCalls = 0
      let mutating = 0
      let background = 0
      let bytes = 0
      let reportedBytes = 0
      let finish: Extract<LanguageModelV3StreamPart, { type: "finish" }> | undefined
      let charge: number | undefined
      const ids = new Map<string, string>()
      const rename = (id: string) => {
        let v = ids.get(id)
        if (!v) ids.set(id, (v = out.nextId(`s${call}-${id}`)))
        return v
      }
      const emit = (part: LanguageModelV3StreamPart) => {
        emittedAnything = true
        out.part(part)
      }
      const flush = () => {
        if (flushed) return
        flushed = true
        for (const part of held) emit(part)
        held.length = 0
      }
      const grew = (delta: string) => {
        bytes += utf8Length(delta)
        if (reportedBytes === 0 || bytes - reportedBytes >= ACTIVITY_BYTES) {
          reportedBytes = bytes
          this.activity(sessionID, turn, p, "model_output", { totalResponseSizeBytes: bytes })
        }
      }
      for (;;) {
        const { value: part, done } = await reader.read()
        if (done) break
        switch (part.type) {
          case "stream-start":
          case "response-metadata":
            break
          case "raw":
            charge = copilotCharge(part.rawValue) ?? charge
            break
          case "error":
            throw part.error
          case "text-start":
          case "text-delta":
          case "text-end": {
            const q = { ...part, id: rename(part.id) }
            if (part.type === "text-delta") {
              text += part.delta
              grew(part.delta)
            }
            if (flushed) emit(q)
            else held.push(q)
            break
          }
          case "reasoning-start":
          case "reasoning-delta":
          case "reasoning-end":
            if (part.type === "reasoning-delta") grew(part.delta)
            emit({ ...part, id: rename(part.id) })
            break
          case "tool-call": {
            toolCalls += 1
            if (!READ_ONLY_TOOL.test(part.toolName)) mutating += 1
            if (startsBackgroundWork(part.toolName, part.input)) background += 1
            if (p.tracked) {
              const activityId = stableHash(`${turn.fusionId}:${part.toolCallId}`)
              turn.pendingTools.set(part.toolCallId, activityId)
              this.activity(sessionID, turn, p, "tool_started", { toolCallId: activityId })
            }
            flush()
            emit(part)
            break
          }
          case "finish":
            finish = part
            break
          default:
            // tool-input-*, tool-result (provider-executed), files, sources: they commit the step.
            flush()
            emit(part)
        }
      }
      if (!finish) throw new Error(`${binding.model.name} ended without finishing`)
      const usage = toUsage(finish.usage, binding.model, charge)
      addUsage(p.usage, usage)
      addUsage(turn.usage, usage)
      addUsage(out.usage, usage)
      this.deps.health.succeed(binding.model.id)
      if (toolCalls > 0) flush()
      p.steps += 1
      p.toolCalls += toolCalls
      p.mutatingToolCalls += mutating
      p.backgroundToolCalls += background
      if (text) p.output.push(text)
      turn.toolCalls += toolCalls
      turn.mutatingToolCalls += mutating
      return { finishReason: finish, toolCalls, mutatingToolCalls: mutating, text, heldText: toolCalls > 0 || !p.staged ? "" : text, emittedAnything }
    }

    try {
      return await attempt(phase)
    } catch (error) {
      if (ctx.signal?.aborted) throw error
      const status = (error as { statusCode?: number }).statusCode
      this.deps.health.fail(phase.binding.model.id, status)
      const fallbackId = turn.plan?.fallbackModel
      // Degrade once to the deterministic fallback model, as Copilot does.
      if (phase.fallback || !fallbackId || fallbackId === phase.binding.model.id) throw error
      const fallbackBinding = await this.bind(this.bindCtxOf(ctx), { model: fallbackId, selection: "fallback" }, lastUserText(ctx.prompt)).catch(() => undefined)
      // In discount billing the router may hand back the model that just failed: nothing to degrade to.
      if (!fallbackBinding || fallbackBinding.model.id === phase.binding.model.id) throw error
      const next = this.newPhase(phase.kind, fallbackBinding, phase.anchor, phase.staged, phase.tracked, phase.inject)
      next.fallback = true
      if (phase.tracked) {
        phase.closed = true
        this.emit(sessionID, {
          type: "assistant.fusion_phase_failed",
          data: { ...this.phaseBase(turn, phase), status: "failed", reason: status ? `http_${status}` : "provider_error", errorMessage: (error as Error).message?.slice(0, 200), durationMs: this.now() - phase.startedAt, usage: phase.usage, degradedToPhaseId: next.phaseId },
        }, out, pool)
      } else {
        out.progress(`${phase.binding.model.name} failed (${(error as Error).message?.slice(0, 120)}); continuing with ${fallbackBinding.model.name}`)
      }
      turn.degradedReason = "phase_failed"
      turn.phase = next
      if (next.tracked) {
        next.started = true
        turn.phaseCount += 1
        this.emit(sessionID, { type: "assistant.fusion_phase_started", data: this.phaseBase(turn, next) }, out, pool)
      } else {
        next.started = true
      }
      return await attempt(next)
    }
  }

  /** A judge or critic call in the isolated review scope: no tools, only the context it needs. */
  private async review(
    ctx: TurnCtx,
    kind: "judge" | "critic",
    modelId: string,
    effort: ReasoningEffort | undefined,
    selection: Selection,
    prompt: LanguageModelV3Prompt,
    phaseId = this.newId(),
  ): Promise<Review | undefined> {
    const { turn, out, sessionID, pool } = ctx
    const startedAt = this.now()
    let binding: Binding | undefined
    try {
      binding = await this.bind({ ...this.bindCtxOf(ctx), hasImage: false }, { model: modelId, effort, selection }, messageText(prompt[1]!).slice(0, 4_000))
    } catch (error) {
      if (error instanceof FusionRouterUnavailableError) throw error
      return undefined
    }
    const base = { fusionId: turn.fusionId, phaseId, phaseKind: kind, role: kind, conversationScope: "review" as const, model: binding.model.id, pattern: turn.plan!.pattern, reasoningEffort: binding.effort }
    turn.phaseCount += 1
    this.emit(sessionID, { type: "assistant.fusion_phase_started", data: base }, out, pool)
    if (binding.note) out.progress(binding.note)
    const usage = emptyUsage()
    try {
      const lm = this.deps.languageModel(binding.model, { sessionID, initiator: "agent", interaction: "conversation-background", sessionToken: binding.sessionToken, vision: false })
      const result = await lm.doGenerate({
        prompt,
        maxOutputTokens: Math.min(4_000, binding.model.output),
        abortSignal: ctx.signal,
        providerOptions: this.deps.providerOptions(binding.model, binding.effort),
      })
      const text = result.content.map((c) => (c.type === "text" ? c.text : "")).join("")
      addUsage(usage, toUsage(result.usage, binding.model, copilotCharge(result.response?.body)))
      addUsage(turn.usage, usage)
      addUsage(out.usage, usage)
      this.deps.health.succeed(binding.model.id)
      const review = parseReview(text)
      const verdict = kind === "judge" ? (judgeAccepts(review, ctx.settings.review.judgeThreshold) ? "accept" : "reject") : review.assessment === "approve" ? "accept" : "reject"
      this.emit(sessionID, {
        type: "assistant.fusion_phase_completed",
        data: { ...base, status: "succeeded", content: text, verdict, durationMs: this.now() - startedAt, usage },
      }, out, pool)
      out.progress(formatReview(review).split("\n").join(" · "))
      this.recordModel(turn, binding, kind === "judge" ? "Review pass" : "Critique pass", usage, verdict)
      return review
    } catch (error) {
      const cancelled = !!ctx.signal?.aborted
      if (!cancelled) this.deps.health.fail(binding.model.id, (error as { statusCode?: number }).statusCode)
      this.emit(sessionID, {
        type: "assistant.fusion_phase_failed",
        data: {
          ...base,
          status: cancelled ? "cancelled" : "failed",
          reason: cancelled ? "cancelled" : failureOf(error).failureReason,
          errorMessage: cancelled ? undefined : (error as Error).message?.slice(0, 200),
          durationMs: this.now() - startedAt,
          usage,
        },
      }, cancelled ? undefined : out, pool)
      if (cancelled) throw error
      return undefined
    }
  }

  private completedData(
    turn: Turn,
    outcome: FusionOutcome,
    finalModel: string | null,
    extra: { failureReason?: string; errorMessage?: string } = {},
  ): Extract<FusionEvent, { type: "session.fusion_completed" }>["data"] {
    const phaseFree = !turn.phase.tracked
    return {
      fusionId: turn.fusionId,
      commitId: `${turn.fusionId}:commit`,
      turnId: turn.turnId,
      syntheticModel: turn.syntheticModel,
      pattern: (turn.plan?.pattern ?? "single") as FusionPattern,
      outcome,
      degradedReason: turn.degradedReason,
      reviewSkippedReason: turn.reviewSkippedReason,
      awaitingBackgroundWork: turn.awaitingBackgroundWork || undefined,
      finalSourcePhaseId: finalModel && !phaseFree ? turn.phase.phaseId : null,
      finalSourceModel: finalModel,
      followUpModel: finalModel ?? turn.plan?.followUpModel ?? "",
      phaseCount: turn.phaseCount,
      durationMs: this.now() - turn.startedAt,
      inputTokens: turn.usage.inputTokens,
      outputTokens: turn.usage.outputTokens,
      cachedTokens: turn.usage.cachedTokens,
      cacheWriteTokens: turn.usage.cacheWriteTokens,
      requestCount: turn.usage.requestCount,
      reasoningEffort: phaseFree ? turn.phase.binding.effort : undefined,
      ...extra,
      totalNanoAiu: turn.usage.nanoAiu,
      aiCreditsStatus: aiCreditsStatus(turn.usage),
      usage: { ...turn.usage },
    }
  }

  /**
   * Ends a turn the user halted: an interrupt, or a new message while it was working. A phase-free
   * Single reports `cancelled`; a staged turn closes its running phase as cancelled.
   */
  private async abandon(sessionID: string, turn: Turn) {
    if (turn.finished) return
    turn.finished = true
    const phase = turn.phase
    if (!phase.tracked) {
      this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, "cancelled", null) })
    } else if (phase.started && !phase.closed) {
      phase.closed = true
      this.emit(sessionID, {
        type: "assistant.fusion_phase_failed",
        data: { ...this.phaseBase(turn, phase), status: "cancelled", reason: "cancelled", durationMs: this.now() - phase.startedAt, usage: phase.usage },
      })
    }
    await this.recordTurn(sessionID, turn, "cancelled")
  }

  /** A turn that failed without a fallback. Only a phase-free Single reports a failed completion. */
  private async failTurn(sessionID: string, turn: Turn, error: unknown) {
    if (turn.finished) return
    turn.finished = true
    const failure = failureOf(error)
    const phase = turn.phase
    if (!phase.tracked) {
      this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, "failed", null, failure) })
    } else if (phase.started && !phase.closed) {
      phase.closed = true
      this.emit(sessionID, {
        type: "assistant.fusion_phase_failed",
        data: { ...this.phaseBase(turn, phase), status: "failed", reason: failure.failureReason, errorMessage: failure.errorMessage, durationMs: this.now() - phase.startedAt, usage: phase.usage },
      })
    }
    await this.recordTurn(sessionID, turn, "failed")
  }

  /** Commits the final answer: held-back text (if any), the footer, and the finish part. */
  private async complete(ctx: TurnCtx, phase: Phase, step: StepResult, held: string) {
    const { turn, out, sessionID, pool, settings } = ctx
    turn.finished = true
    const outcome = turn.degradedReason ? "degraded" : "completed"
    const footer = settings.display.footer ? this.footer(turn) : ""
    if (held) out.text(held + (footer ? `\n\n${FOOTER_MARK}${footer}` : ""))
    else if (footer) out.text(`\n\n${FOOTER_MARK}${footer}`)
    this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, outcome, phase.binding.model.id) }, out, pool)
    await this.recordTurn(sessionID, turn, outcome, phase)
    out.part({ type: "finish", finishReason: step.finishReason.finishReason, usage: toV3Usage(out.usage), providerMetadata: this.metadata(turn, pool) })
  }

  /** Saves the turn to the session's history; a completed turn also sets the follow-up route. */
  private async recordTurn(sessionID: string, turn: Turn, outcome: FusionOutcome, finalPhase?: Phase): Promise<TurnRecord> {
    const state = await this.deps.sessions.get(sessionID)
    if (finalPhase) {
      state.tier = turn.tier
      state.followUpModel = finalPhase.binding.model.id
      state.followUpEffort = finalPhase.binding.effort
      state.nextUserTurn = turn.plan?.followUp.userTurn ?? state.nextUserTurn ?? "reuse_primary"
      state.nextCompactionTurn = turn.plan?.followUp.compactionTurn ?? state.nextCompactionTurn ?? "reuse_primary"
    }
    // A turn that ran on the routing fallback routes again next time.
    if (turn.degradedReason === "route_failed") state.rerouteNext = true
    // Copilot's charge where it reported one; elsewhere the estimate, with the promotion on routed calls.
    const discount = fusionPromoDiscount(this.deps.plan(), this.now(), promoFor(turn.tier, this.deps.autoTiers?.()))
    const routedUnbilled = turn.models.filter((m) => m.routed).reduce((n, m) => n + m.usage.unbilledCost, 0)
    const record: TurnRecord = {
      fusionId: turn.fusionId,
      at: turn.startedAt,
      tier: turn.tier,
      pattern: turn.pattern,
      ruleId: turn.plan?.ruleId,
      outcome,
      reviewSkippedReason: turn.reviewSkippedReason,
      models: turn.models,
      durationMs: this.now() - turn.startedAt,
      usage: { ...turn.usage },
      discountedCost: chargedUsd(turn.usage) - routedUnbilled * discount,
      promoDiscount: discount,
      aiCreditsStatus: aiCreditsStatus(turn.usage),
    }
    state.history.push(record)
    await this.deps.sessions.save(state)
    this.deps.onTurn?.(sessionID, record)
    return record
  }

  private footer(turn: Turn): string {
    const head = turn.pattern === "follow_up" ? `${fusionModelName(turn.tier)} · Follow-up` : `${fusionModelName(turn.tier)} · ${turn.plan ? turn.plan.pattern[0]!.toUpperCase() + turn.plan.pattern.slice(1) : "Single"}`
    const seen = turn.models.map((m) => {
      const verdict = m.verdict === "accept" ? ": accepted" : m.verdict === "reject" ? ": changes requested" : ""
      return `${m.name} (${m.phase.toLowerCase()}${verdict}, ${m.routed ? "Copilot-routed" : "standard rate"})`
    })
    const notes = [
      turn.anchorNote,
      turn.reviewSkippedReason ? `review skipped: ${turn.reviewSkippedReason.replaceAll("_", " ")}` : undefined,
      turn.degradedReason === "route_failed" ? "routing failed, ran the fallback model" : turn.degradedReason ? "completed with a fallback" : undefined,
    ].filter(Boolean)
    return `*${head} · ${seen.join(" → ")}${notes.length ? ` · ${notes.join("; ")}` : ""}*`
  }

  private metadata(turn: Turn, pool: readonly PoolModel[]): Record<string, Record<string, string | number | boolean | null | string[]>> {
    return {
      [this.deps.providerID]: {
        fusionId: turn.fusionId,
        tier: fusionTierLabel[turn.tier],
        pattern: turn.pattern,
        models: turn.models.map((m) => `${m.name}:${m.phase}`),
        primaryModel: turn.plan?.primaryModel ?? turn.phase.binding.model.id,
        primaryModelName: displayName(pool, turn.plan?.primaryModel ?? turn.phase.binding.model.id),
        estimatedCostUsd: Number(turn.usage.cost.toFixed(6)),
        totalNanoAiu: turn.usage.nanoAiu,
        aiCreditsStatus: aiCreditsStatus(turn.usage),
      },
    }
  }
}
