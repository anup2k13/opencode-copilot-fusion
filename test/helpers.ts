import type { LanguageModelV3, LanguageModelV3CallOptions, LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { fromStatic, staticEntryFor, type PoolModel } from "../src/core/catalog.ts"
import { FusionLanguageModel, type CallMeta, type CopilotRouting, type FusionDeps, type FusionSettings, type LegacySession, type RouterAnswer } from "../src/core/fusion-model.ts"
import { ModelHealth } from "../src/core/health.ts"
import { SessionStore } from "../src/core/state.ts"

export function poolOf(...names: string[]): PoolModel[] {
  return names.map((n) => {
    const e = staticEntryFor(n)
    if (!e) throw new Error(`no catalog entry ${n}`)
    return { ...fromStatic(e), inFusionPool: true }
  })
}

export const DEFAULT_POOL = () =>
  poolOf("GPT-6 Luna", "GPT-6.1 Terra", "Claude Sonnet 5", "Claude Sonnet 5.5", "GPT-6.2 Sol", "Claude Opus 5.5", "GPT-6.2 Astra", "Gemini 3.8 Flash", "GPT-5.3-Codex").map((m) =>
    m.lts ? { ...m, inFusionPool: false } : m,
  )

export interface Script {
  text?: string
  reasoning?: string
  tool?: { name: string; input: object }
  fail?: Error & { statusCode?: number }
  /** Runs when the call starts, before `fail` is thrown (e.g. to abort the turn). */
  onCall?: () => void
  /** Copilot's charge for the call, in nano-AIU; null reports none. Defaults to `Models.charge`. */
  nanoAiu?: number | null
}

export interface Call {
  model: string
  meta: CallMeta
  options: LanguageModelV3CallOptions
  kind: "stream" | "generate"
}

/** Scripted models: each call to a model takes its next script; review calls default to approve. */
export class Models {
  readonly calls: Call[] = []
  /** Charge every call reports (`copilot_usage.total_nano_aiu`), unless its script says otherwise. */
  charge?: number
  private readonly scripts = new Map<string, Script[]>()
  script(model: string, ...s: Script[]) {
    this.scripts.set(model, [...(this.scripts.get(model) ?? []), ...s])
    return this
  }
  private next(model: string, review = false): Script {
    const list = this.scripts.get(model)
    return list?.shift() ?? { text: review ? '{"assessment":"approve","score":5,"feedback":""}' : `answer from ${model}` }
  }
  factory = (model: PoolModel, meta: CallMeta): LanguageModelV3 => {
    const self = this
    return {
      specificationVersion: "v3",
      provider: "mock",
      modelId: model.id,
      supportedUrls: {},
      async doGenerate(options) {
        self.calls.push({ model: model.id, meta, options, kind: "generate" })
        const s = self.next(model.id, true)
        s.onCall?.()
        if (s.fail) throw s.fail
        const charge = s.nanoAiu === undefined ? self.charge : (s.nanoAiu ?? undefined)
        return {
          content: [{ type: "text", text: s.text ?? '{"assessment":"approve","score":5,"feedback":""}' }],
          finishReason: { unified: "stop", raw: "stop" },
          usage: usage(100, 20),
          // Copilot reports the charge in the response body, as the providers keep it.
          response: { body: charge === undefined ? { id: "r" } : { id: "r", copilot_usage: { total_nano_aiu: charge } } },
          warnings: [],
        }
      },
      async doStream(options) {
        self.calls.push({ model: model.id, meta, options, kind: "stream" })
        const s = self.next(model.id)
        s.onCall?.()
        if (s.fail) throw s.fail
        const parts: LanguageModelV3StreamPart[] = [{ type: "stream-start", warnings: [] }]
        const raw = !!options.includeRawChunks
        const charge = s.nanoAiu === undefined ? self.charge : (s.nanoAiu ?? undefined)
        if (raw) parts.push({ type: "raw", rawValue: { choices: [{ delta: {} }] } })
        if (s.reasoning) parts.push({ type: "reasoning-start", id: "r" }, { type: "reasoning-delta", id: "r", delta: s.reasoning }, { type: "reasoning-end", id: "r" })
        if (s.text) parts.push({ type: "text-start", id: "t" }, { type: "text-delta", id: "t", delta: s.text }, { type: "text-end", id: "t" })
        if (s.tool) parts.push({ type: "tool-call", toolCallId: `call-${self.calls.length}`, toolName: s.tool.name, input: JSON.stringify(s.tool.input) })
        // Copilot reports the charge beside the usage, on the frame that carries it.
        if (raw) parts.push({ type: "raw", rawValue: { choices: [], usage: { prompt_tokens: 1000, completion_tokens: 200 }, ...(charge === undefined ? {} : { copilot_usage: { total_nano_aiu: charge } }) } })
        parts.push({ type: "finish", finishReason: { unified: s.tool ? "tool-calls" : "stop", raw: undefined }, usage: usage(1000, 200) })
        return { stream: new ReadableStream({ start: (c) => (parts.forEach((p) => c.enqueue(p)), c.close()) }) }
      },
    }
  }
}

export function usage(input: number, output: number) {
  return { inputTokens: { total: input, noCache: input, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: output, text: output, reasoning: 0 } }
}

export class Router implements CopilotRouting {
  readonly calls: { prompt: string; tier: string }[] = []
  /** Legacy Auto session answer, when set. */
  legacy?: (hints: string[]) => LegacySession | undefined
  constructor(
    public pick: (prompt: string, tier: string) => string | Error,
    private readonly opts: { tokenPerTier?: boolean; policy?: (tier: string) => string } = {},
  ) {}
  async route(input: { prompt: string; tier: string }): Promise<RouterAnswer> {
    this.calls.push({ prompt: input.prompt, tier: input.tier })
    const r = this.pick(input.prompt, input.tier)
    if (r instanceof Error) throw r
    return { model: r, sessionToken: this.opts.tokenPerTier ? `tok-${r}@${input.tier}` : `tok-${r}`, expiresAt: Date.now() + 24 * 3600_000, policy: this.opts.policy?.(input.tier) }
  }
  async legacySession(input: { hints: string[] }): Promise<LegacySession | undefined> {
    return this.legacy?.(input.hints)
  }
}

export function settings(over: Partial<FusionSettings> = {}): FusionSettings {
  return {
    defaultTier: "standard",
    billing: "choice",
    display: { progress: true, footer: true },
    review: { judgeThreshold: 4, skipReadOnly: true, reviseWhenAllApprove: false, maxCritics: 2 },
    followUp: { driftThreshold: 0.3 },
    pins: {},
    prefer: [],
    anchors: {},
    preferLocal: false,
    ...over,
  }
}

export function harness(opts: { pool?: PoolModel[]; models?: Models; router?: Router; settings?: FusionSettings; modelId?: string } = {}) {
  const models = opts.models ?? new Models()
  const pool = opts.pool ?? DEFAULT_POOL()
  const events: { type: string; data: any }[] = []
  const deps: FusionDeps = {
    providerID: "copilot-fusion",
    pool: async () => pool,
    languageModel: models.factory,
    providerOptions: (_m, effort): Record<string, Record<string, string>> => (effort ? { mock: { effort } } : {}),
    routing: opts.router,
    settings: () => opts.settings ?? settings(),
    sessions: new SessionStore(),
    health: new ModelHealth(),
    plan: () => "pro_plus",
    onEvent: (_s, e) => events.push(e as never),
  }
  const lm = new FusionLanguageModel(opts.modelId ?? "fusion", deps)
  return { lm, models, events, deps, pool }
}

export interface StepOutput {
  parts: LanguageModelV3StreamPart[]
  text: string
  progress: string[]
  toolCalls: Extract<LanguageModelV3StreamPart, { type: "tool-call" }>[]
  finish?: Extract<LanguageModelV3StreamPart, { type: "finish" }>
}

export async function step(
  lm: LanguageModelV3,
  prompt: LanguageModelV3Prompt,
  tier = "standard",
  session = "s1",
  opts: { kind?: "primary" | "compaction" | "title" | "generate"; signal?: AbortSignal; includeRawChunks?: boolean } = {},
): Promise<StepOutput> {
  const { stream } = await lm.doStream({
    prompt,
    tools: [{ type: "function", name: "edit", description: "edit", inputSchema: { type: "object" } }, { type: "function", name: "read", description: "read", inputSchema: { type: "object" } }],
    providerOptions: { "copilot-fusion": { fusionTier: tier } },
    headers: { "x-opencode-session-id": session, "x-copilot-fusion-kind": opts.kind ?? "primary" },
    abortSignal: opts.signal,
    includeRawChunks: opts.includeRawChunks,
  })
  const parts: LanguageModelV3StreamPart[] = []
  const reader = stream.getReader()
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    parts.push(value)
  }
  let text = ""
  const progress: string[] = []
  for (const p of parts) {
    if (p.type === "text-delta") text += p.delta
    if (p.type === "reasoning-delta" && p.delta.startsWith("Copilot Fusion · ")) progress.push(p.delta.trim())
  }
  return { parts, text, progress, toolCalls: parts.filter((p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call"), finish: parts.find((p) => p.type === "finish") as never }
}

export const user = (text: string): LanguageModelV3Prompt[number] => ({ role: "user", content: [{ type: "text", text }] })
export const system = (text: string): LanguageModelV3Prompt[number] => ({ role: "system", content: text })

/** The prompt after OpenCode ran the tool calls of a step. */
export function withToolResults(prompt: LanguageModelV3Prompt, out: StepOutput): LanguageModelV3Prompt {
  const assistant: LanguageModelV3Prompt[number] = {
    role: "assistant",
    content: [
      ...(out.text ? [{ type: "text" as const, text: out.text }] : []),
      ...out.toolCalls.map((c) => ({ type: "tool-call" as const, toolCallId: c.toolCallId, toolName: c.toolName, input: JSON.parse(c.input) })),
    ],
  }
  const tool: LanguageModelV3Prompt[number] = {
    role: "tool",
    content: out.toolCalls.map((c) => ({ type: "tool-result" as const, toolCallId: c.toolCallId, toolName: c.toolName, output: { type: "text" as const, value: "ok" } })),
  }
  return [...prompt, assistant, tool]
}

export const HARD =
  "Investigate why the payment service crashes intermittently under load. Here is the stack trace:\n```\nError: deadlock detected\n    at Pool.acquire (src/db/pool.ts:88:13)\n    at Service.charge (src/payments/service.ts:142:5)\n```\nAnalyze the concurrency design, find the root cause of the race condition, fix it across src/db/pool.ts and src/payments/service.ts, and add regression tests. Explain the trade-offs of the fix and why it is correct."
export const MEDIUM = "Add a --verbose flag to the CLI in src/cli.ts that prints each HTTP request, and update the tests in test/cli.test.ts."
