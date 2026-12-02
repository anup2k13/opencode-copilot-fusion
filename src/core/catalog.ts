/**
 * The Copilot Fusion model pool.
 *
 * GitHub publishes the models Copilot Auto and Copilot Fusion may route to ("Supported AI models
 * for auto model selection and Copilot Fusion") and their per-token prices, but not which model
 * fills which role. The live pool comes from the Copilot API `/models` list: a model that carries
 * `billing.auto_discount` is in the Auto/Fusion pool, the same rule VS Code applies. The static
 * entries below fill in what `/models` does not say (capability class, family, price) and are the
 * fallback pool when `/models` is unreachable.
 */

export type ModelClass = "fast" | "efficient" | "versatile" | "capable" | "frontier"
export type ModelFamily = "anthropic" | "openai" | "google" | "microsoft" | "xai" | "moonshot" | "local" | "other"
export type Endpoint = "chat" | "responses" | "messages"

export interface Price {
  /** USD per 1M tokens. */
  input: number
  cachedInput: number
  output: number
  cacheWrite?: number
}

export interface PoolModel {
  /** Copilot API model ID. */
  id: string
  name: string
  family: ModelFamily
  class: ModelClass
  /** Capability on a 0..1 scale, used to order candidates inside a class. */
  strength: number
  price?: Price
  context: number
  output: number
  vision: boolean
  tools: boolean
  reasoningEfforts: readonly string[]
  endpoints: readonly Endpoint[]
  /** In Copilot's Auto/Fusion pool (carries `billing.auto_discount`, or listed by GitHub). */
  inFusionPool: boolean
  /** Model runs on this machine (MAI-Code-1.1-Flash, Qwen3.8 Flash Next); only Standard may use it. */
  local?: boolean
  /** Served by an OpenAI-compatible endpoint other than Copilot (local models). */
  baseURL?: string
  /** Long-term support model: used when nothing else is available. */
  lts?: boolean
  /** `billing.auto_discount` from `/models`. */
  autoDiscount?: number
  /** Reasoning effort the user fixed for this model (`model#effort` in the allowlist); used for every role. */
  effort?: "low" | "medium" | "high" | "xhigh" | "max"
  /** The user put this model in Fusion's pool themselves. */
  userSelected?: boolean
}

interface StaticEntry extends Omit<PoolModel, "id" | "context" | "output" | "vision" | "tools" | "endpoints" | "reasoningEfforts" | "inFusionPool"> {
  id?: string
  context?: number
  output?: number
  vision?: boolean
  endpoints?: readonly Endpoint[]
  reasoningEfforts?: readonly string[]
  inFusionPool?: boolean
}

const OPENAI_EFFORTS = ["low", "medium", "high", "xhigh"] as const
const ANTHROPIC_EFFORTS = ["low", "medium", "high", "max"] as const

/** GitHub's Auto/Fusion pool (docs: data/tables/copilot/auto-model-selection.yml) with prices from models-and-pricing.yml. */
export const STATIC_POOL: readonly StaticEntry[] = [
  // OpenAI
  { name: "GPT-5.6 Luna", family: "openai", class: "efficient", strength: 0.42, price: { input: 0.2, cachedInput: 0.02, output: 1.2, cacheWrite: 0.25 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-5.6 Sol", family: "openai", class: "capable", strength: 0.7, price: { input: 4, cachedInput: 0.4, output: 20, cacheWrite: 5 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6 Astra", family: "openai", class: "frontier", strength: 0.9, price: { input: 10, cachedInput: 1, output: 50, cacheWrite: 12.5 }, endpoints: ["responses"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6 Luna", family: "openai", class: "fast", strength: 0.4, price: { input: 0.1, cachedInput: 0.01, output: 0.5, cacheWrite: 0.125 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6 Sol", family: "openai", class: "capable", strength: 0.76, price: { input: 2, cachedInput: 0.2, output: 10, cacheWrite: 2.5 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6.1 Sol", family: "openai", class: "capable", strength: 0.8, price: { input: 2, cachedInput: 0.1, output: 10, cacheWrite: 2.5 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6.1 Terra", family: "openai", class: "versatile", strength: 0.68, price: { input: 1, cachedInput: 0.05, output: 5, cacheWrite: 1.25 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6.2 Astra", family: "openai", class: "frontier", strength: 0.93, price: { input: 8, cachedInput: 0.4, output: 40, cacheWrite: 10 }, endpoints: ["responses"], reasoningEfforts: OPENAI_EFFORTS },
  { name: "GPT-6.2 Sol", family: "openai", class: "capable", strength: 0.82, price: { input: 2, cachedInput: 0.1, output: 10, cacheWrite: 2.5 }, endpoints: ["responses", "chat"], reasoningEfforts: OPENAI_EFFORTS },
  // Anthropic
  { name: "Claude Haiku 4.5", family: "anthropic", class: "efficient", strength: 0.5, price: { input: 1, cachedInput: 0.1, output: 5, cacheWrite: 1.25 }, endpoints: ["messages", "chat"], reasoningEfforts: [] },
  { name: "Claude Opus 5.5", family: "anthropic", class: "frontier", strength: 0.95, price: { input: 4, cachedInput: 0.2, output: 20, cacheWrite: 5 }, endpoints: ["messages", "chat"], reasoningEfforts: ANTHROPIC_EFFORTS },
  { name: "Claude Sonnet 5", family: "anthropic", class: "versatile", strength: 0.72, price: { input: 2, cachedInput: 0.2, output: 10, cacheWrite: 2.5 }, endpoints: ["messages", "chat"], reasoningEfforts: ANTHROPIC_EFFORTS },
  { name: "Claude Sonnet 5.5", family: "anthropic", class: "capable", strength: 0.84, price: { input: 2, cachedInput: 0.1, output: 10, cacheWrite: 2.5 }, endpoints: ["messages", "chat"], reasoningEfforts: ANTHROPIC_EFFORTS },
  // Google
  { name: "Gemini 3.8 Flash", family: "google", class: "efficient", strength: 0.55, price: { input: 0.75, cachedInput: 0.075, output: 3.75 }, endpoints: ["chat"], reasoningEfforts: ["low", "medium", "high"] },
  // Microsoft
  { name: "MAI Code 2", family: "microsoft", class: "versatile", strength: 0.62, price: { input: 0.5, cachedInput: 0.025, output: 2.5 }, endpoints: ["chat"], reasoningEfforts: [] },
  { name: "MAI Code 2 Flash", family: "microsoft", class: "fast", strength: 0.38, price: { input: 0.05, cachedInput: 0.005, output: 0.25 }, endpoints: ["chat"], reasoningEfforts: [] },
  { name: "MAI-Code-1.1-Flash", family: "microsoft", class: "efficient", strength: 0.35, price: { input: 0.2, cachedInput: 0.02, output: 1.2 }, endpoints: ["chat"], reasoningEfforts: [] },
  // Copilot models outside GitHub's Fusion pool. Fusion never picks them on its own; list them in
  // `models.include` (or `prefer`/`pin`) to use them. They are billed at their standard rate.
  { name: "Gemini 4 Neon", family: "google", class: "capable", strength: 0.8, price: { input: 3, cachedInput: 0.15, output: 15 }, endpoints: ["chat"], reasoningEfforts: ["low", "medium", "high"], inFusionPool: false },
  { name: "Gemini 4 Argon", family: "google", class: "capable", strength: 0.78, price: { input: 2, cachedInput: 0.1, output: 10 }, endpoints: ["chat"], reasoningEfforts: ["low", "medium", "high"], inFusionPool: false },
  { name: "Gemini 4 Carbon", family: "google", class: "capable", strength: 0.78, price: { input: 2, cachedInput: 0.1, output: 10 }, endpoints: ["chat"], reasoningEfforts: ["low", "medium", "high"], inFusionPool: false },
  { name: "Gemini 4 Hydrogen", family: "google", class: "versatile", strength: 0.66, price: { input: 1.5, cachedInput: 0.075, output: 7.5 }, endpoints: ["chat"], reasoningEfforts: ["low", "medium", "high"], inFusionPool: false },
  { name: "Claude Haiku 5.5", family: "anthropic", class: "fast", strength: 0.45, price: { input: 0.1, cachedInput: 0.01, output: 0.5, cacheWrite: 0.125 }, endpoints: ["messages", "chat"], reasoningEfforts: [], inFusionPool: false },
  { name: "Claude Fable 5.2", family: "anthropic", class: "frontier", strength: 0.97, price: { input: 8, cachedInput: 0.2, output: 40, cacheWrite: 10 }, endpoints: ["messages", "chat"], reasoningEfforts: ANTHROPIC_EFFORTS, inFusionPool: false },
  { name: "Grok 4.7", family: "xai", class: "versatile", strength: 0.66, price: { input: 2, cachedInput: 0.5, output: 6 }, endpoints: ["chat"], reasoningEfforts: [], inFusionPool: false },
  { name: "Kimi K3", family: "moonshot", class: "capable", strength: 0.74, price: { input: 3, cachedInput: 0.3, output: 15 }, endpoints: ["chat"], reasoningEfforts: [], inFusionPool: false },
  // LTS / base model: used when no other model is available.
  { name: "GPT-5.3-Codex", family: "openai", class: "versatile", strength: 0.6, price: { input: 1.75, cachedInput: 0.175, output: 14 }, endpoints: ["responses"], reasoningEfforts: OPENAI_EFFORTS, lts: true, inFusionPool: false },
]

/** Local models Fusion Standard may prefer when installed (public preview). */
export const LOCAL_MODEL_IDS = ["mai-code-1.1-flash", "qwen3.8-flash-next-local"] as const

/** Copilot-style model ID for a display name: "Claude Sonnet 5.5" -> "claude-sonnet-5.5". */
export function slug(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9.]+/g, "-")
    .replace(/^-+|-+$/g, "")
}

/** Comparison key that ignores punctuation, so "gpt-6.1-terra" matches "GPT-6.1 Terra". */
export function modelKey(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9.]/g, "")
}

export function staticEntryFor(idOrName: string): StaticEntry | undefined {
  const key = modelKey(idOrName)
  return STATIC_POOL.find((e) => modelKey(e.name) === key || (e.id && modelKey(e.id) === key))
}

export function familyOf(idOrName: string, vendor?: string): ModelFamily {
  const s = `${vendor ?? ""} ${idOrName}`.toLowerCase()
  if (/claude|anthropic/.test(s)) return "anthropic"
  if (/gpt|openai|\bo\d|codex/.test(s)) return "openai"
  if (/gemini|google/.test(s)) return "google"
  if (/mai|microsoft|phi/.test(s)) return "microsoft"
  if (/grok|xai/.test(s)) return "xai"
  if (/kimi|moonshot/.test(s)) return "moonshot"
  if (/qwen|llama|local|ollama/.test(s)) return "local"
  return "other"
}

/** Class from price when a model is not in the static catalog. Output price per 1M tokens. */
export function classFromPrice(price: Price | undefined, multiplier?: number): { cls: ModelClass; strength: number } {
  const out = price?.output ?? (multiplier !== undefined ? multiplier * 10 : undefined)
  if (out === undefined) return { cls: "versatile", strength: 0.6 }
  if (out >= 30) return { cls: "frontier", strength: 0.9 }
  if (out >= 9) return { cls: "capable", strength: 0.78 }
  if (out >= 2.5) return { cls: "versatile", strength: 0.62 }
  if (out >= 1) return { cls: "efficient", strength: 0.45 }
  return { cls: "fast", strength: 0.38 }
}

export function fromStatic(entry: StaticEntry): PoolModel {
  return {
    id: entry.id ?? slug(entry.name),
    name: entry.name,
    family: entry.family,
    class: entry.class,
    strength: entry.strength,
    price: entry.price,
    context: entry.context ?? 200_000,
    output: entry.output ?? 64_000,
    vision: entry.vision ?? true,
    tools: true,
    reasoningEfforts: entry.reasoningEfforts ?? [],
    endpoints: entry.endpoints ?? ["chat"],
    inFusionPool: entry.inFusionPool ?? true,
    lts: entry.lts,
  }
}

export function staticPool(): PoolModel[] {
  return STATIC_POOL.map(fromStatic)
}

const CLASS_RANK: Record<ModelClass, number> = { fast: 0, efficient: 1, versatile: 2, capable: 3, frontier: 4 }

export function classRank(cls: ModelClass): number {
  return CLASS_RANK[cls]
}

/** Estimated USD cost of a call at a model's token prices. */
export function estimateCost(model: Pick<PoolModel, "price">, usage: { input: number; cachedInput: number; output: number; cacheWrite?: number }): number | undefined {
  const p = model.price
  if (!p) return undefined
  const uncached = Math.max(0, usage.input - usage.cachedInput)
  return (uncached * p.input + usage.cachedInput * p.cachedInput + usage.output * p.output + (usage.cacheWrite ?? 0) * (p.cacheWrite ?? 0)) / 1_000_000
}
