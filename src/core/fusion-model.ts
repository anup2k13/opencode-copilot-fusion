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
import { addUsage, emptyUsage, formatReview, phaseLabel, progressLine, type FusionEvent, type PhaseUsage, type Review } from "./events.ts"
import type { ModelHealth } from "./health.ts"
import { criticPrompt, judgeAccepts, judgePrompt, lastUserIndex, messageText, parseReview, repairInstruction, revisionInstruction, reviewContext } from "./review.ts"
import { describePlan, displayName, findModel, NoModelAvailableError, parseChoice, route, type FusionPattern, type FusionPhaseKind, type FusionPlan, type ModelChoice, type ReasoningEffort, type RolePins, type Selection } from "./router.ts"
import { drift, normalizeRouterScores, scoreTurn, type CapabilityScores } from "./signals.ts"
import type { ModelUse, SessionState, SessionStore, TurnRecord } from "./state.ts"
import { fusionModelName, fusionPromoDiscount, fusionTierLabel, normalizeFusionTier, type CopilotPlan, type FusionTier } from "./tiers.ts"

export const KIND_HEADER = "x-copilot-fusion-kind"
export const SESSION_HEADER = "x-opencode-session-id"
export const PARENT_SESSION_HEADER = "x-opencode-parent-session-id"
/** Prefix of a `/fusion` command prompt. Fusion answers it locally, without a model call. */
export const COMMAND_MARK = "\u27e6copilot-fusion\u27e7"
/** Invisible separator that starts the footer, so later requests can strip it from history. */
const FOOTER_MARK = "⁣"
const PROGRESS_PREFIX = "Copilot Fusion · "

export interface RouterAnswer {
  model: string
  sessionToken: string
  /** UNIX milliseconds. */
  expiresAt: number
  scores?: CapabilityScores
  discountedCosts?: Record<string, number>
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
}

interface Turn {
  key: string
  fusionId: string
  turnId: string
  tier: FusionTier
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
  reviewSkippedReason?: TurnRecord["reviewSkippedReason"]
  verdicts: Map<string, "accept" | "reject">
  scores: CapabilityScores
  anchorNote?: string
  finished: boolean
}


/** Tools that only read: a first pass that used only these changed nothing in the workspace. */
const READ_ONLY_TOOL = /^(read|glob|grep|list|ls|webfetch|websearch|codesearch|skill|question|todoread|lsp[_-]?\w*|search\w*|fetch\w*|view\w*)$/i

function hash(text: string): string {
  let h = 2166136261
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619)
  return (h >>> 0).toString(36)
}

function toUsage(u: LanguageModelV3Usage | undefined, model: PoolModel): PhaseUsage {
  const input = u?.inputTokens.total ?? 0
  const cached = u?.inputTokens.cacheRead ?? 0
  const cacheWrite = u?.inputTokens.cacheWrite ?? 0
  const output = u?.outputTokens.total ?? 0
  return {
    requestCount: 1,
    inputTokens: input,
    outputTokens: output,
    cachedTokens: cached,
    cacheWriteTokens: cacheWrite,
    reasoningTokens: u?.outputTokens.reasoning ?? 0,
    cost: estimateCost(model, { input, cachedInput: cached, output, cacheWrite }) ?? 0,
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
  heldText: string
  emittedAnything: boolean
}

export class FusionLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3"
  readonly supportedUrls = {}
  private readonly turns = new Map<string, Turn>()
  /** Router tokens per session and model, kept in memory only. */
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
    const sessionID = headers[SESSION_HEADER] ?? `anon-${hash(messageText(options.prompt.find((m) => m.role === "user") ?? { role: "system", content: "" }))}`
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
              this.interrupt(sessionID)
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

  private interrupt(sessionID: string) {
    const turn = this.turns.get(sessionID)
    if (!turn || turn.finished) return
    turn.finished = true
    this.emit(sessionID, {
      type: "session.fusion_completed",
      data: this.completedData(turn, "cancelled", null),
    })
  }

  private emit(sessionID: string, event: FusionEvent, out?: Out, pool?: readonly PoolModel[]) {
    this.deps.onEvent?.(sessionID, event)
    if (out) out.progress(progressLine(event, (id) => this.label(pool ?? [], id)))
  }

  private label(pool: readonly PoolModel[], id: string | undefined) {
    return displayName(pool, id)
  }

  // ---------------------------------------------------------------- routing

  private cachedToken(sessionID: string, model: string): string | undefined {
    const t = this.tokens.get(sessionID)?.get(model)
    // Renew early so a long request cannot outlive its token.
    return t && t.until - 5 * 60_000 > this.now() ? t.token : undefined
  }

  private rememberToken(sessionID: string, model: string, token: string, until: number) {
    let m = this.tokens.get(sessionID)
    if (!m) {
      m = new Map()
      this.tokens.set(sessionID, m)
      if (this.tokens.size > 200) this.tokens.delete(this.tokens.keys().next().value!)
    }
    m.set(model, { token, until })
  }

  /** Asks Copilot's router for a model and session token. */
  private async askRouter(input: { prompt: string; tier: FusionTier; hasImage: boolean; sessionID: string; signal?: AbortSignal }, pool: readonly PoolModel[]): Promise<RouterAnswer | undefined> {
    if (!this.deps.routing) return undefined
    const answer = await this.deps.routing.route(input)
    const model = findModel(pool, answer.model)
    if (model) this.rememberToken(input.sessionID, model.id, answer.sessionToken, answer.expiresAt)
    return answer
  }

  /**
   * Binds a planned role to a concrete model and, when Copilot's router covers it, a session token.
   * In `discount` billing, the router picks the model; a model of choice runs only when covered.
   */
  private async bind(
    ctx: { sessionID: string; tier: FusionTier; hasImage: boolean; signal?: AbortSignal; settings: FusionSettings },
    pool: readonly PoolModel[],
    planned: { model: string; effort?: ReasoningEffort; selection: Selection },
    routerPrompt: string,
    prefetched?: RouterAnswer,
  ): Promise<Binding> {
    const model = findModel(pool, planned.model)
    if (!model) throw new NoModelAvailableError(`Model ${planned.model} is not available.`)
    const cached = this.cachedToken(ctx.sessionID, model.id)
    if (cached) return { model, effort: planned.effort, selection: planned.selection === "fusion" ? "copilot" : planned.selection, sessionToken: cached }
    if (ctx.settings.billing === "choice") return { model, effort: planned.effort, selection: planned.selection }

    // Discount billing: the router decides.
    let answer: RouterAnswer | undefined = prefetched
    try {
      answer ??= await this.askRouter({ prompt: routerPrompt, tier: ctx.tier, hasImage: ctx.hasImage, sessionID: ctx.sessionID, signal: ctx.signal }, pool)
    } catch (error) {
      throw new FusionRouterUnavailableError(
        `Copilot's router is unavailable (${(error as Error).message}). Billing mode "discount" never sends a request outside a Copilot-routed session; retry, or set billing to "choice".`,
      )
    }
    if (!answer) throw new FusionRouterUnavailableError('Billing mode "discount" needs Copilot\'s router, which is not configured.')
    const routed = findModel(pool, answer.model)
    if (routed?.id === model.id) return { model, effort: planned.effort, selection: "copilot", sessionToken: answer.sessionToken }
    // A legacy Auto session covers a list of models with one token; use it for the model of choice when listed.
    if (planned.selection === "pinned" || planned.selection === "preferred") {
      const legacy = await this.deps.routing?.legacySession?.({ hints: [model.id], signal: ctx.signal }).catch(() => undefined)
      if (legacy?.availableModels.some((m) => findModel([model], m))) {
        this.rememberToken(ctx.sessionID, model.id, legacy.sessionToken, legacy.expiresAt)
        return { model, effort: planned.effort, selection: "copilot", sessionToken: legacy.sessionToken }
      }
    }
    if (!routed) throw new FusionRouterUnavailableError(`Copilot's router picked ${answer.model}, which is not in this account's model list.`)
    const note =
      planned.selection === "pinned" || planned.selection === "preferred"
        ? `Copilot's router picked ${routed.name} instead of ${model.name}; Fusion used ${routed.name} to keep the discount`
        : undefined
    return { model: routed, effort: planned.effort && routed.reasoningEfforts.includes(planned.effort) ? planned.effort : undefined, selection: "copilot", sessionToken: answer.sessionToken, note }
  }

  // ---------------------------------------------------------------- run

  private async run(ctx: {
    options: LanguageModelV3CallOptions
    out: Out
    sessionID: string
    parent?: string
    kind: RequestKind
    tier: FusionTier
    anchor?: ModelChoice
    settings: FusionSettings
  }): Promise<void> {
    const { options, out, sessionID, settings } = ctx
    const pool = (await this.deps.pool()).filter((m) => this.deps.health.healthy(m.id) || m.lts)
    const prompt = cleanPrompt(options.prompt, this.deps.providerID)
    const userIdx = lastUserIndex(prompt)
    const user = prompt[userIdx]
    const image = hasImage(user)
    const signal = options.abortSignal

    if (ctx.kind === "title" || ctx.kind === "generate" || ctx.kind === "compaction") {
      return this.runAuxiliary(ctx, pool, prompt, image)
    }

    const userText = user ? messageText(user) : ""
    const key = `${userIdx}:${hash(userText)}`
    const fresh = userIdx === prompt.length - 1
    const marked = userText.indexOf(COMMAND_MARK)
    if (fresh && marked >= 0 && this.deps.command) {
      const text = await this.deps.command({ sessionID, args: userText.slice(marked + COMMAND_MARK.length).trim(), pool, modelId: this.modelId })
      out.text(text)
      out.part({ type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage: toV3Usage(emptyUsage()) })
      return
    }
    let turn = this.turns.get(sessionID)
    if (fresh || !turn || turn.key !== key || turn.finished) {
      turn = await this.startTurn({ ...ctx, pool, prompt, userIdx, userText, image, key, recovered: !fresh })
    }
    await this.advance({ ...ctx, turn, pool, prompt, image, signal })
  }

  /** Titles, transient generations and compaction summaries: one model, no workflow. */
  private async runAuxiliary(ctx: Parameters<FusionLanguageModel["run"]>[0], pool: readonly PoolModel[], prompt: LanguageModelV3Prompt, image: boolean) {
    const state = await this.deps.sessions.get(ctx.sessionID)
    let planned: { model: string; selection: Selection } | undefined
    if (ctx.kind === "compaction") {
      // Compaction stays on the conversation's model, which has the cache; the next turn routes again.
      const m = findModel(pool, state.followUpModel)
      if (m && m.context >= tokenEstimate(prompt)) planned = { model: m.id, selection: "sticky" }
      state.rerouteNext = true
      await this.deps.sessions.save(state)
    }
    if (!planned) {
      const plan = route({ tier: "fast", scores: { reasoning: 0, codeGen: 0, debugging: 0, toolUse: 0 }, pool, hasImage: image, promptTokens: tokenEstimate(prompt), fusionId: "aux", turnId: "aux" })
      planned = { model: plan.primaryModel, selection: "fusion" }
    }
    const binding = await this.bind({ sessionID: ctx.sessionID, tier: ctx.kind === "compaction" ? ctx.tier : "fast", hasImage: image, signal: ctx.options.abortSignal, settings: ctx.settings }, pool, planned, ctx.kind === "compaction" ? "Summarize this conversation." : messageText(prompt[lastUserIndex(prompt)] ?? { role: "system", content: "" }))
    const meta: CallMeta = {
      sessionID: ctx.sessionID,
      initiator: "agent",
      interaction: ctx.kind === "compaction" ? "conversation-compaction" : "conversation-background",
      sessionToken: binding.sessionToken,
      vision: image,
    }
    const lm = this.deps.languageModel(binding.model, meta)
    const { stream } = await lm.doStream({
      ...ctx.options,
      prompt,
      headers: undefined,
      maxOutputTokens: ctx.options.maxOutputTokens ? Math.min(ctx.options.maxOutputTokens, binding.model.output) : undefined,
      providerOptions: this.deps.providerOptions(binding.model, binding.effort),
    })
    const reader = stream.getReader()
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      if (value.type === "stream-start") continue
      if (value.type === "error") throw value.error
      ctx.out.part(value)
    }
  }

  private async startTurn(ctx: Parameters<FusionLanguageModel["run"]>[0] & {
    pool: readonly PoolModel[]
    prompt: LanguageModelV3Prompt
    userIdx: number
    userText: string
    image: boolean
    key: string
    recovered: boolean
  }): Promise<Turn> {
    const { sessionID, settings, pool, out, tier } = ctx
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

    const usage = emptyUsage()
    const base = {
      key: ctx.key,
      fusionId,
      turnId,
      tier,
      startedAt: this.now(),
      usage,
      models: [] as ModelUse[],
      toolCalls: 0,
      mutatingToolCalls: 0,
      phaseCount: 0,
      degradedReason: null,
      verdicts: new Map(),
      scores: scoresLocal,
      finished: false,
    }
    const bindCtx = { sessionID, tier, hasImage: ctx.image, signal: ctx.options.abortSignal, settings }

    if (reuse || ctx.recovered) {
      const model = followUp ?? pool.find((m) => m.inFusionPool) ?? pool[0]
      if (!model) throw new NoModelAvailableError("No Copilot Fusion model is available.")
      const binding = await this.bind(bindCtx, pool, { model: model.id, effort: state.followUpEffort as ReasoningEffort | undefined, selection: anchor ? "pinned" : "sticky" }, ctx.userText)
      const turn: Turn = { ...base, pattern: "follow_up", phase: this.newPhase("follow_up", binding, ctx.prompt.length, false, true) }
      state.turnsSinceAnchor += 1
      this.turns.set(sessionID, turn)
      out.progress(`Continuing with ${binding.model.name}${binding.note ? ` (${binding.note})` : ""}`)
      return turn
    }

    const attemptId = this.newId()
    this.emit(sessionID, { type: "session.fusion_route_started", data: { attemptId, policy: tier, syntheticModel: tier, turnKind: "user" } }, out, pool)

    // Copilot's router: capability scores, and (for Single, or in discount billing) the model.
    let answer: RouterAnswer | undefined
    try {
      answer = await this.askRouter({ prompt: ctx.userText, tier, hasImage: ctx.image, sessionID, signal: ctx.options.abortSignal }, pool)
    } catch (error) {
      if (settings.billing === "discount") {
        this.emit(sessionID, {
          type: "session.fusion_route_failed",
          data: { attemptId, fusionId, policy: tier, syntheticModel: tier, reason: "router_unavailable", errorMessage: (error as Error).message, fallbackModel: "none" },
        })
        throw new FusionRouterUnavailableError(
          `Copilot's router is unavailable (${(error as Error).message}). Billing mode "discount" never sends a request outside a Copilot-routed session; retry, or set billing to "choice".`,
        )
      }
    }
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
        now: () => this.now(),
      })
    } catch (error) {
      const fallback = pool.find((m) => m.lts) ?? pool[0]
      this.emit(sessionID, {
        type: "session.fusion_route_failed",
        data: { attemptId, fusionId, policy: tier, syntheticModel: tier, reason: "no_route", errorMessage: (error as Error).message, fallbackModel: fallback?.id ?? "none" },
      }, out, pool)
      throw error
    }
    if (settings.billing === "discount" && answer) {
      // The router's pick runs the main pass unless a model of choice is covered (see bind).
      const routed = findModel(pool, answer.model)
      if (routed && plan.primarySelection !== "pinned" && plan.primarySelection !== "preferred") {
        plan.primaryModel = routed.id
        plan.primarySelection = "copilot"
        plan.followUpModel = routed.id
      }
    }
    if (settings.billing === "discount" && plan.pattern !== "single") {
      // Every role must run on a Copilot-routed model. Bind them now, in parallel, so the
      // workflow announced below names the models that will actually run.
      const bindRole = (model: string, effort: ReasoningEffort | undefined, selection: Selection, text: string) =>
        this.bind(bindCtx, pool, { model, effort, selection }, text)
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
    this.emit(sessionID, { type: "session.fusion_resolved", data: plan }, out, pool)

    const binding = await this.bind(bindCtx, pool, { model: plan.primaryModel, effort: plan.primaryReasoningEffort, selection: plan.primarySelection }, ctx.userText, answer)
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

  private newPhase(kind: FusionPhaseKind, binding: Binding, anchor: number, staged: boolean, tracked: boolean, inject: LanguageModelV3Message[] = []): Phase {
    return { phaseId: this.newId(), kind, role: "solver", binding, startedAt: this.now(), anchor, inject, staged, tracked, usage: emptyUsage(), steps: 0, fallback: false }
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

  /** Runs root-scope steps until the turn needs OpenCode to execute tools, or finishes. */
  private async advance(ctx: Parameters<FusionLanguageModel["run"]>[0] & { turn: Turn; pool: readonly PoolModel[]; prompt: LanguageModelV3Prompt; image: boolean; signal?: AbortSignal }) {
    const { turn, out, sessionID, pool, settings } = ctx
    for (;;) {
      const phase = turn.phase
      if (phase.steps === 0 && phase.tracked) {
        turn.phaseCount += 1
        this.emit(sessionID, { type: "assistant.fusion_phase_started", data: this.phaseBase(turn, phase) }, out, pool)
      } else if (phase.steps === 0 && turn.pattern === "single") {
        out.progress(`Running ${phase.binding.model.name}${phase.binding.effort ? ` (${phase.binding.effort} effort)` : ""}`)
      }
      const step = await this.rootStep(ctx, phase)
      if (step.toolCalls > 0) {
        out.part({ type: "finish", finishReason: step.finishReason.finishReason, usage: toV3Usage(out.usage), providerMetadata: this.metadata(turn, pool) })
        return
      }

      // The phase produced its final answer.
      const durationMs = this.now() - phase.startedAt
      if (phase.tracked) {
        this.emit(sessionID, {
          type: "assistant.fusion_phase_completed",
          data: { ...this.phaseBase(turn, phase), status: "succeeded", content: "", verdict: null, durationMs, usage: phase.usage, readOnly: turn.mutatingToolCalls === 0 },
        }, phase.staged ? out : undefined, pool)
      }
      this.recordModel(turn, phase.binding, phaseLabel(phase.kind, turn.plan?.pattern), phase.usage)

      if (!phase.staged) {
        await this.complete(ctx, phase, step, step.heldText ? step.heldText : "")
        return
      }

      // Review the held-back first pass.
      const draft = step.heldText
      const plan = turn.plan!
      const readOnly = turn.toolCalls > 0 && turn.mutatingToolCalls === 0
      if (settings.review.skipReadOnly && readOnly) {
        turn.reviewSkippedReason = "read_only_first_pass"
        await this.complete(ctx, phase, step, draft)
        return
      }
      if (ctx.signal?.aborted) {
        turn.reviewSkippedReason = "user_halted"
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
        const repair = await this.bind({ sessionID, tier: turn.tier, hasImage: ctx.image, signal: ctx.signal, settings }, pool, { model: plan.repairModel ?? plan.primaryModel, effort: plan.repairReasoningEffort, selection: plan.repairSelection ?? "fusion" }, `${reviewCtx.task}\n\n${review.feedback ?? ""}`)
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

  /** One root-scope model call. Streams reasoning and tool calls; holds final text back when staged. */
  private async rootStep(ctx: Parameters<FusionLanguageModel["advance"]>[0], phase: Phase): Promise<StepResult> {
    const { turn, out, sessionID, pool } = ctx
    const first = turn.usage.requestCount === 0
    const prompt: LanguageModelV3Prompt = phase.inject.length
      ? [...ctx.prompt.slice(0, Math.min(phase.anchor, ctx.prompt.length)), ...phase.inject, ...ctx.prompt.slice(Math.min(phase.anchor, ctx.prompt.length))]
      : ctx.prompt
    const attempt = async (binding: Binding): Promise<StepResult> => {
      const meta: CallMeta = {
        sessionID,
        initiator: first && phase.steps === 0 ? "user" : "agent",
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
        maxOutputTokens: ctx.options.maxOutputTokens ? Math.min(ctx.options.maxOutputTokens, binding.model.output) : undefined,
        providerOptions: this.deps.providerOptions(binding.model, binding.effort),
      })
      const reader = stream.getReader()
      const held: LanguageModelV3StreamPart[] = []
      let heldText = ""
      let flushed = !phase.staged
      let emittedAnything = false
      let toolCalls = 0
      let mutating = 0
      let finish: Extract<LanguageModelV3StreamPart, { type: "finish" }> | undefined
      const ids = new Map<string, string>()
      const rename = (id: string) => {
        let v = ids.get(id)
        if (!v) ids.set(id, (v = out.nextId(`s${call}-${id}`)))
        return v
      }
      const emit = (p: LanguageModelV3StreamPart) => {
        emittedAnything = true
        out.part(p)
      }
      const flush = () => {
        if (flushed) return
        flushed = true
        for (const p of held) emit(p)
        held.length = 0
      }
      for (;;) {
        const { value: p, done } = await reader.read()
        if (done) break
        switch (p.type) {
          case "stream-start":
          case "response-metadata":
          case "raw":
            break
          case "error":
            throw p.error
          case "text-start":
          case "text-delta":
          case "text-end": {
            const q = { ...p, id: rename(p.id) }
            if (p.type === "text-delta") heldText += p.delta
            if (flushed) emit(q)
            else held.push(q)
            break
          }
          case "reasoning-start":
          case "reasoning-delta":
          case "reasoning-end":
            emit({ ...p, id: rename(p.id) })
            break
          case "tool-call":
            toolCalls += 1
            if (!READ_ONLY_TOOL.test(p.toolName)) mutating += 1
            flush()
            emit(p)
            break
          case "finish":
            finish = p
            break
          default:
            // tool-input-*, tool-result (provider-executed), files, sources: they commit the step.
            flush()
            emit(p)
        }
      }
      if (!finish) throw new Error(`${binding.model.name} ended without finishing`)
      const usage = toUsage(finish.usage, binding.model)
      addUsage(phase.usage, usage)
      addUsage(turn.usage, usage)
      addUsage(out.usage, usage)
      this.deps.health.succeed(binding.model.id)
      if (toolCalls > 0) flush()
      return { finishReason: finish, toolCalls, mutatingToolCalls: mutating, heldText: toolCalls > 0 || !phase.staged ? "" : heldText, emittedAnything }
    }

    try {
      const result = await attempt(phase.binding)
      phase.steps += 1
      turn.toolCalls += result.toolCalls
      turn.mutatingToolCalls += result.mutatingToolCalls
      if (!phase.staged && result.toolCalls === 0) result.heldText = ""
      return result
    } catch (error) {
      if (ctx.signal?.aborted) throw error
      const status = (error as { statusCode?: number }).statusCode
      this.deps.health.fail(phase.binding.model.id, status)
      const plan = turn.plan
      const fallbackId = plan?.fallbackModel
      // Degrade once to the deterministic fallback model, as Copilot does.
      if (phase.fallback || !fallbackId || fallbackId === phase.binding.model.id) throw error
      const fallbackBinding = await this.bind({ sessionID, tier: turn.tier, hasImage: ctx.image, signal: ctx.signal, settings: ctx.settings }, pool, { model: fallbackId, selection: "fallback" }, messageText(ctx.prompt[lastUserIndex(ctx.prompt)] ?? { role: "system", content: "" })).catch(() => undefined)
      if (!fallbackBinding) throw error
      const next = this.newPhase(phase.kind, fallbackBinding, phase.anchor, phase.staged, phase.tracked, phase.inject)
      next.fallback = true
      if (phase.tracked) {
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
        turn.phaseCount += 1
        this.emit(sessionID, { type: "assistant.fusion_phase_started", data: this.phaseBase(turn, next) }, out, pool)
      }
      const result = await attempt(next.binding)
      next.steps += 1
      turn.toolCalls += result.toolCalls
      turn.mutatingToolCalls += result.mutatingToolCalls
      return result
    }
  }

  /** A judge or critic call in the isolated review scope: no tools, only the context it needs. */
  private async review(
    ctx: Parameters<FusionLanguageModel["advance"]>[0],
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
      binding = await this.bind({ sessionID, tier: turn.tier, hasImage: false, signal: ctx.signal, settings: ctx.settings }, pool, { model: modelId, effort, selection }, messageText(prompt[1]!).slice(0, 4_000))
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
      addUsage(usage, toUsage(result.usage, binding.model))
      addUsage(turn.usage, usage)
      addUsage(out.usage, usage)
      this.deps.health.succeed(binding.model.id)
      const review = parseReview(text)
      const verdict = kind === "judge" ? (judgeAccepts(review, ctx.settings.review.judgeThreshold) ? "accept" : "reject") : review.assessment === "approve" ? "accept" : "reject"
      this.emit(sessionID, {
        type: "assistant.fusion_phase_completed",
        data: { ...base, status: "succeeded", content: text, verdict: kind === "judge" ? verdict : null, durationMs: this.now() - startedAt, usage },
      }, out, pool)
      out.progress(formatReview(review).split("\n").join(" · "))
      this.recordModel(turn, binding, kind === "judge" ? "Review pass" : "Critique pass", usage, verdict)
      return review
    } catch (error) {
      if (ctx.signal?.aborted) throw error
      this.deps.health.fail(binding.model.id, (error as { statusCode?: number }).statusCode)
      this.emit(sessionID, {
        type: "assistant.fusion_phase_failed",
        data: { ...base, status: "failed", reason: "provider_error", errorMessage: (error as Error).message?.slice(0, 200), durationMs: this.now() - startedAt, usage },
      }, out, pool)
      return undefined
    }
  }

  private completedData(turn: Turn, outcome: "completed" | "degraded" | "failed" | "cancelled", finalModel: string | null): Extract<FusionEvent, { type: "session.fusion_completed" }>["data"] {
    return {
      fusionId: turn.fusionId,
      commitId: `${turn.fusionId}:commit`,
      turnId: turn.turnId,
      syntheticModel: turn.tier,
      pattern: (turn.plan?.pattern ?? "single") as FusionPattern,
      outcome,
      degradedReason: turn.degradedReason,
      reviewSkippedReason: turn.reviewSkippedReason,
      finalSourcePhaseId: turn.pattern === "single" ? null : turn.phase.phaseId,
      finalSourceModel: finalModel,
      followUpModel: finalModel ?? turn.plan?.followUpModel ?? "",
      phaseCount: turn.phaseCount,
      durationMs: this.now() - turn.startedAt,
      usage: turn.usage,
    }
  }

  /** Commits the final answer: held-back text (if any), the footer, and the finish part. */
  private async complete(ctx: Parameters<FusionLanguageModel["advance"]>[0], phase: Phase, step: StepResult, held: string) {
    const { turn, out, sessionID, pool, settings } = ctx
    turn.finished = true
    const outcome = turn.degradedReason ? "degraded" : "completed"
    const finalModel = phase.binding.model.id
    const footer = settings.display.footer ? this.footer(turn) : ""
    if (held) out.text(held + (footer ? `\n\n${FOOTER_MARK}${footer}` : ""))
    else if (footer) out.text(`\n\n${FOOTER_MARK}${footer}`)
    this.emit(sessionID, { type: "session.fusion_completed", data: this.completedData(turn, outcome, finalModel) }, out, pool)

    const state: SessionState = await this.deps.sessions.get(sessionID)
    state.tier = turn.tier
    state.followUpModel = finalModel
    state.followUpEffort = phase.binding.effort
    state.nextUserTurn = turn.plan?.followUp.userTurn ?? state.nextUserTurn ?? "reuse_primary"
    const discount = fusionPromoDiscount(this.deps.plan(), this.now())
    const routedCost = turn.models.filter((m) => m.routed).reduce((n, m) => n + m.usage.cost, 0)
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
      discountedCost: turn.usage.cost - routedCost * discount,
    }
    state.history.push(record)
    await this.deps.sessions.save(state)
    this.deps.onTurn?.(sessionID, record)
    out.part({ type: "finish", finishReason: step.finishReason.finishReason, usage: toV3Usage(out.usage), providerMetadata: this.metadata(turn, pool) })
  }

  private footer(turn: Turn): string {
    const head = turn.pattern === "follow_up" ? `${fusionModelName(turn.tier)} · Follow-up` : `${fusionModelName(turn.tier)} · ${turn.plan ? turn.plan.pattern[0]!.toUpperCase() + turn.plan.pattern.slice(1) : "Single"}`
    const seen = turn.models.map((m) => {
      const routed = m.routed
      const verdict = m.verdict === "accept" ? ": accepted" : m.verdict === "reject" ? ": changes requested" : ""
      return `${m.name} (${m.phase.toLowerCase()}${verdict}, ${routed ? "Copilot-routed" : "standard rate"})`
    })
    const notes = [turn.anchorNote, turn.reviewSkippedReason ? `review skipped: ${turn.reviewSkippedReason.replaceAll("_", " ")}` : undefined, turn.degradedReason ? "completed with a fallback" : undefined].filter(Boolean)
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
      },
    }
  }
}
