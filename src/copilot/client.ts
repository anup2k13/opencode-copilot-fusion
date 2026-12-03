/**
 * GitHub Copilot API (CAPI) client: model catalog, routing (`POST /auto`), the legacy Auto session
 * (`POST /models/session`), and AI SDK models for chat completions, Responses and Messages with
 * the headers Copilot clients send.
 */
import { createAnthropic } from "@ai-sdk/anthropic"
import { createOpenAI } from "@ai-sdk/openai"
import { createOpenAICompatible } from "@ai-sdk/openai-compatible"
import type { LanguageModelV3, SharedV3ProviderOptions } from "@ai-sdk/provider"
import { classFromPrice, familyOf, fromStatic, modelKey, staticEntryFor, type Endpoint, type PoolModel } from "../core/catalog.ts"
import type { CallMeta, CopilotRouting, LegacySession, RouterAnswer } from "../core/fusion-model.ts"
import type { ReasoningEffort } from "../core/router.ts"
import { normalizeRouterScores } from "../core/signals.ts"
import { fusionModelName, normalizePlan, parseAutoTierMetadata, routingIdsFor, unavailableReason, type AutoTierMetadata, type CopilotPlan, type FusionTier } from "../core/tiers.ts"

export const API_VERSION = "2026-08-01"
/** The API version the Copilot CLI runtime sends to `GET /meta`, where Auto tier metadata is served. */
export const META_API_VERSION = "2026-09-21"
const USER_API_VERSION = "2025-04-01"
const ROUTER_TIMEOUT_MS = 5_000

export interface CopilotAuth {
  /** GitHub OAuth token (OpenCode's GitHub Copilot connection) or a PAT with the Copilot Requests permission. */
  token: string
  /** Copilot API base URL, e.g. https://api.githubcopilot.com. */
  baseURL: string
  enterpriseUrl?: string
}

/** One entry of `GET /models`. */
export interface CapiModel {
  id: string
  name?: string
  vendor?: string
  version?: string
  model_picker_enabled?: boolean
  preview?: boolean
  capabilities?: {
    type?: string
    family?: string
    limits?: { max_context_window_tokens?: number; max_output_tokens?: number; max_prompt_tokens?: number }
    supports?: { tool_calls?: boolean; vision?: boolean; streaming?: boolean; reasoning_effort?: string[] }
  }
  policy?: { state?: string }
  billing?: { multiplier?: number; is_premium?: boolean; auto_discount?: number }
  supported_endpoints?: string[]
}

export class CopilotHttpError extends Error {
  override readonly name = "CopilotHttpError"
  constructor(
    message: string,
    readonly statusCode: number,
    readonly body?: string,
  ) {
    super(message)
  }
}

export interface ClientOptions {
  userAgent: string
  fetch?: typeof fetch
  /** Force one wire API for every model (`chat` is the most widely supported). */
  endpoint?: Endpoint | "auto"
}

export class CopilotClient implements CopilotRouting {
  private readonly fetchImpl: typeof fetch
  /** Account-bound Auto tier metadata, once the server has described it. */
  private tierMeta?: AutoTierMetadata

  constructor(
    private readonly auth: () => Promise<CopilotAuth | undefined>,
    private readonly opts: ClientOptions,
  ) {
    this.fetchImpl = opts.fetch ?? fetch
  }

  private async session(): Promise<CopilotAuth> {
    const auth = await this.auth()
    if (!auth) throw new CopilotHttpError("Not signed in to GitHub Copilot. Connect GitHub Copilot in OpenCode (opencode auth) or set COPILOT_GITHUB_TOKEN.", 401)
    return auth
  }

  baseHeaders(token: string): Record<string, string> {
    return {
      Authorization: `Bearer ${token}`,
      "User-Agent": this.opts.userAgent,
      "X-GitHub-Api-Version": API_VERSION,
      Accept: "application/json",
    }
  }

  private async json<T>(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
    const auth = await this.session()
    const signal = init.timeoutMs ? AbortSignal.any([AbortSignal.timeout(init.timeoutMs), ...(init.signal ? [init.signal] : [])]) : init.signal
    const res = await this.fetchImpl(`${auth.baseURL}${path}`, {
      ...init,
      signal,
      headers: { ...this.baseHeaders(auth.token), "Content-Type": "application/json", ...(init.headers as Record<string, string> | undefined) },
    })
    const text = await res.text()
    if (!res.ok) throw new CopilotHttpError(`Copilot API ${init.method ?? "GET"} ${path} failed: ${res.status} ${res.statusText}`, res.status, text.slice(0, 500))
    return JSON.parse(text) as T
  }

  async models(): Promise<CapiModel[]> {
    const body = await this.json<{ data?: CapiModel[]; models?: CapiModel[]; auto?: unknown }>("/models", { timeoutMs: 15_000 })
    if (body.auto) this.tierMeta = parseAutoTierMetadata(body) ?? this.tierMeta
    return body.data ?? body.models ?? []
  }

  /**
   * The routing preferences the server offers this account (`GET /meta`, as the Copilot CLI reads
   * them): which preferences exist, availability, and the promotions attached to them. Undefined
   * when the server does not describe them; the built-in bindings and plan table apply then.
   */
  async autoTiers(): Promise<AutoTierMetadata | undefined> {
    try {
      const body = await this.json<unknown>("/meta", { timeoutMs: 10_000, headers: { "X-GitHub-Api-Version": META_API_VERSION } })
      this.tierMeta = parseAutoTierMetadata(body) ?? this.tierMeta
    } catch {
      // keep what we had
    }
    return this.tierMeta
  }

  get autoTierMetadata(): AutoTierMetadata | undefined {
    return this.tierMeta
  }

  /** The Copilot plan of the signed-in account, from `copilot_internal/user`. */
  async plan(): Promise<{ plan: CopilotPlan; apiEndpoint?: string }> {
    const auth = await this.session()
    const host = auth.enterpriseUrl ? `https://api.${auth.enterpriseUrl.replace(/^https?:\/\//, "").replace(/\/$/, "")}` : "https://api.github.com"
    const res = await this.fetchImpl(`${host}/copilot_internal/user`, {
      headers: { Authorization: `Bearer ${auth.token}`, Accept: "application/json", "User-Agent": this.opts.userAgent, "X-GitHub-Api-Version": USER_API_VERSION },
      signal: AbortSignal.timeout(10_000),
    })
    if (!res.ok) return { plan: "unknown" }
    const user = (await res.json()) as { copilot_plan?: string; access_type_sku?: string; endpoints?: { api?: string } }
    return { plan: normalizePlan(user.copilot_plan ?? user.access_type_sku), apiEndpoint: user.endpoints?.api?.replace(/\/+$/, "") }
  }

  /**
   * Copilot's router: picks the model for a prompt under a routing preference and mints the session
   * token that request bills against. Tries each routing ID the Fusion tier stands for, in order:
   * the server's bindings when it advertised them, else the built-in ones (High falls back from
   * `hydrafusion` to Auto `intelligence`). The answer names the routing ID that served it.
   */
  async route(input: { prompt: string; tier: FusionTier; hasImage: boolean; sessionID: string; signal?: AbortSignal }): Promise<RouterAnswer> {
    const ids = routingIdsFor(input.tier, this.tierMeta)
    if (!ids.length) {
      const why = unavailableReason(input.tier, this.tierMeta)
      throw new CopilotHttpError(`${fusionModelName(input.tier)} is not available for this account${why ? `: ${why}` : "."}`, 403)
    }
    let lastError: unknown
    for (const routingId of ids) {
      try {
        const body: Record<string, unknown> = { prompt: input.prompt.slice(0, 32_000) || "(empty)", tier: routingId }
        if (input.hasImage) body.has_image = true
        const r = await this.json<{ session_token: string; expires_at: number; selected_model: { id: string }; hydra_scores?: Record<string, number>; discounted_costs?: Record<string, number> }>("/auto", {
          method: "POST",
          body: JSON.stringify(body),
          signal: input.signal,
          timeoutMs: ROUTER_TIMEOUT_MS,
        })
        if (!r.selected_model?.id) throw new CopilotHttpError("Copilot's router returned no model", 502)
        return {
          model: r.selected_model.id,
          sessionToken: r.session_token,
          expiresAt: r.expires_at * 1000,
          scores: normalizeRouterScores(r.hydra_scores),
          discountedCosts: r.discounted_costs,
          policy: routingId,
        }
      } catch (error) {
        lastError = error
        // A preference the account cannot use answers 4xx; try the next binding. Anything else is final.
        if (!(error instanceof CopilotHttpError) || error.statusCode < 400 || error.statusCode >= 500 || error.statusCode === 401) throw error
      }
    }
    throw lastError
  }

  /** Legacy Auto session: one token for a list of models, with each model's discount. */
  async legacySession(input: { hints: string[]; signal?: AbortSignal }): Promise<LegacySession | undefined> {
    try {
      const r = await this.json<{ available_models?: string[]; session_token?: string; expires_at?: number; discounted_costs?: Record<string, number> }>("/models/session", {
        method: "POST",
        body: JSON.stringify({ auto_mode: { model_hints: input.hints.length ? input.hints : ["auto"] } }),
        signal: input.signal,
        timeoutMs: ROUTER_TIMEOUT_MS,
      })
      if (!r.session_token || !r.available_models?.length) return undefined
      return { availableModels: r.available_models, sessionToken: r.session_token, expiresAt: (r.expires_at ?? 0) * 1000, discountedCosts: r.discounted_costs }
    } catch {
      return undefined
    }
  }

  /** Which wire API to call a model through. */
  endpointFor(model: PoolModel): Endpoint {
    if (this.opts.endpoint && this.opts.endpoint !== "auto") return model.endpoints.includes(this.opts.endpoint) ? this.opts.endpoint : model.endpoints[0] ?? "chat"
    if (model.family === "anthropic" && model.endpoints.includes("messages")) return "messages"
    if (model.family === "openai" && model.endpoints.includes("responses")) return "responses"
    if (model.endpoints.includes("chat")) return "chat"
    return model.endpoints[0] ?? "chat"
  }

  /** A fetch that sends what Copilot expects on every model request. */
  private modelFetch(meta: CallMeta, auth: CopilotAuth | undefined): typeof fetch {
    const inner = this.fetchImpl
    const ua = this.opts.userAgent
    return (async (url: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers)
      if (auth) {
        headers.delete("x-api-key")
        headers.set("Authorization", `Bearer ${auth.token}`)
        headers.set("X-GitHub-Api-Version", API_VERSION)
        headers.set("Openai-Intent", "conversation-edits")
        headers.set("x-initiator", meta.initiator)
        headers.set("X-Interaction-Type", meta.interaction)
        headers.set("X-Interaction-Id", meta.sessionID)
        if (meta.sessionToken) headers.set("Copilot-Session-Token", meta.sessionToken)
        if (meta.vision) headers.set("Copilot-Vision-Request", "true")
      }
      headers.set("User-Agent", ua)
      return inner(url, { ...init, headers })
    }) as typeof fetch
  }

  /** An AI SDK model for one call. Local models go to their own OpenAI-compatible server. */
  async languageModelAsync(model: PoolModel, meta: CallMeta): Promise<LanguageModelV3> {
    if (model.local && model.baseURL) {
      return createOpenAICompatible({ name: "copilot-fusion-local", baseURL: model.baseURL, includeUsage: true, fetch: this.modelFetch(meta, undefined) }).chatModel(model.id)
    }
    const auth = await this.session()
    const fetchImpl = this.modelFetch(meta, auth)
    switch (this.endpointFor(model)) {
      case "responses":
        return createOpenAI({ baseURL: auth.baseURL, apiKey: "copilot", fetch: fetchImpl, name: "copilot" }).responses(model.id)
      case "messages":
        return createAnthropic({ baseURL: `${auth.baseURL}/v1`, apiKey: "copilot", fetch: fetchImpl, name: "copilot" }).languageModel(model.id)
      case "chat":
        return createOpenAICompatible({ name: "copilot", baseURL: auth.baseURL, includeUsage: true, fetch: fetchImpl }).chatModel(model.id)
    }
  }

  /** Lazy wrapper so the orchestrator gets a model synchronously and auth resolves on first call. */
  languageModel(model: PoolModel, meta: CallMeta): LanguageModelV3 {
    const pending = this.languageModelAsync(model, meta)
    return {
      specificationVersion: "v3",
      provider: "copilot",
      modelId: model.id,
      supportedUrls: {},
      doGenerate: async (options) => (await pending).doGenerate(options),
      doStream: async (options) => (await pending).doStream(options),
    }
  }

  /** Reasoning effort in each wire API's own option. */
  providerOptions(model: PoolModel, effort?: ReasoningEffort): SharedV3ProviderOptions {
    if (!effort) return {}
    if (model.local) return { "copilot-fusion-local": { reasoningEffort: effort } }
    switch (this.endpointFor(model)) {
      case "responses":
        return { openai: { reasoningEffort: effort, reasoningSummary: "auto" } }
      case "messages":
        return { anthropic: { effort } }
      case "chat":
        return { copilot: { reasoningEffort: effort } }
    }
  }
}

const ENDPOINTS: Record<string, Endpoint> = { "/chat/completions": "chat", "/responses": "responses", "/v1/messages": "messages", "ws:/responses": "responses" }

/** Turns a `GET /models` entry into a pool model; undefined for models Fusion cannot run. */
export function toPoolModel(m: CapiModel): PoolModel | undefined {
  if (m.capabilities?.type && m.capabilities.type !== "chat") return undefined
  if (m.policy?.state && m.policy.state !== "enabled") return undefined
  const known = staticEntryFor(m.id) ?? (m.name ? staticEntryFor(m.name) : undefined)
  const base = known ? fromStatic(known) : undefined
  const guessed = classFromPrice(base?.price, m.billing?.multiplier)
  const endpoints = [...new Set((m.supported_endpoints ?? []).map((e) => ENDPOINTS[e]).filter((e): e is Endpoint => !!e))]
  const limits = m.capabilities?.limits
  return {
    id: m.id,
    name: m.name ?? base?.name ?? m.id,
    family: base?.family ?? familyOf(m.id, m.vendor),
    class: base?.class ?? guessed.cls,
    strength: base?.strength ?? guessed.strength,
    price: base?.price,
    context: limits?.max_prompt_tokens ?? limits?.max_context_window_tokens ?? base?.context ?? 128_000,
    output: limits?.max_output_tokens ?? base?.output ?? 16_000,
    vision: m.capabilities?.supports?.vision ?? base?.vision ?? false,
    tools: m.capabilities?.supports?.tool_calls ?? true,
    reasoningEfforts: m.capabilities?.supports?.reasoning_effort ?? base?.reasoningEfforts ?? [],
    endpoints: endpoints.length ? endpoints : base?.endpoints ?? ["chat"],
    // Copilot marks the Auto/Fusion pool with billing.auto_discount, as VS Code reads it.
    inFusionPool: m.billing?.auto_discount !== undefined || (base?.inFusionPool ?? false),
    autoDiscount: m.billing?.auto_discount,
    lts: base?.lts,
  }
}

export function sameModel(a: string, b: string): boolean {
  return modelKey(a) === modelKey(b)
}
