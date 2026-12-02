/**
 * Plugin options, from the `options` object of the plugin entry in `opencode.json(c)`.
 */
import { modelKey, slug, type Endpoint } from "./core/catalog.ts"
import type { BillingMode, FusionSettings } from "./core/fusion-model.ts"
import { parseChoice, type ModelChoice, type RolePins } from "./core/router.ts"
import { normalizeFusionTier, normalizePlan, type CopilotPlan, type FusionTier } from "./core/tiers.ts"

export interface RawOptions {
  defaultTier?: string
  billing?: string
  /** Picker entries that run the main pass on a model of choice: ["gpt-6.2-sol#high", "claude-opus-5.5#high"]. */
  anchors?: string[]
  /** Restrict Fusion's pool to these models (`model#effort` fixes a model's effort), or include/exclude. */
  models?: string[] | { include?: string[]; exclude?: string[] }
  prefer?: string[]
  pins?: Record<string, { primary?: string; judge?: string; repair?: string; critics?: string[]; fallback?: string }>
  display?: { progress?: boolean; footer?: boolean }
  review?: { judgeThreshold?: number; skipReadOnly?: boolean; reviseWhenAllApprove?: boolean; maxCritics?: number }
  followUp?: { driftThreshold?: number }
  endpoint?: Endpoint | "auto"
  plan?: string
  baseURL?: string
  token?: string
  local?: { baseURL?: string; models?: string[] }
}

export interface ParsedOptions {
  settings: FusionSettings
  allowlist?: ModelChoice[]
  include: ModelChoice[]
  exclude: string[]
  anchors: ModelChoice[]
  endpoint: Endpoint | "auto"
  plan?: CopilotPlan
  baseURL?: string
  token?: string
  local?: { baseURL: string; models: string[] }
}

export const BASE_MODEL_ID = "fusion"

/** OpenCode model ID of a picker entry anchored on a model: "fusion-gpt-6.2-sol". */
export function anchorModelId(choice: ModelChoice): string {
  return `${BASE_MODEL_ID}-${slug(choice.model)}`
}

const list = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && x.trim().length > 0) : [])
const num = (v: unknown, d: number) => (typeof v === "number" && Number.isFinite(v) ? v : d)
const bool = (v: unknown, d: boolean) => (typeof v === "boolean" ? v : d)

export function parseOptions(raw: RawOptions | undefined): ParsedOptions {
  const o = raw ?? {}
  const anchors = list(o.anchors).map(parseChoice)
  const pins: Partial<Record<FusionTier, RolePins>> = {}
  for (const [tierName, p] of Object.entries(o.pins ?? {})) {
    const tier = normalizeFusionTier(tierName)
    if (!tier || !p) continue
    pins[tier] = {
      primary: p.primary ? parseChoice(p.primary) : undefined,
      judge: p.judge ? parseChoice(p.judge) : undefined,
      repair: p.repair ? parseChoice(p.repair) : undefined,
      critics: list(p.critics).map(parseChoice),
      fallback: p.fallback ? parseChoice(p.fallback) : undefined,
    }
  }
  const billing: BillingMode = o.billing === "choice" ? "choice" : "discount"
  const models = o.models
  const allowlist = Array.isArray(models) ? list(models).map(parseChoice) : undefined
  const include = !Array.isArray(models) ? list(models?.include).map(parseChoice) : []
  const exclude = !Array.isArray(models) ? list(models?.exclude).map(modelKey) : []
  return {
    settings: {
      defaultTier: normalizeFusionTier(o.defaultTier) ?? "standard",
      billing,
      display: { progress: bool(o.display?.progress, true), footer: bool(o.display?.footer, true) },
      review: {
        judgeThreshold: num(o.review?.judgeThreshold, 4),
        skipReadOnly: bool(o.review?.skipReadOnly, true),
        reviseWhenAllApprove: bool(o.review?.reviseWhenAllApprove, false),
        maxCritics: Math.max(1, Math.min(4, num(o.review?.maxCritics, 2))),
      },
      followUp: { driftThreshold: num(o.followUp?.driftThreshold, 0.3) },
      pins,
      prefer: list(o.prefer).map(parseChoice),
      anchors: Object.fromEntries(anchors.map((a) => [anchorModelId(a), a])),
      preferLocal: !!o.local?.models?.length,
    },
    allowlist,
    include,
    exclude,
    anchors,
    endpoint: o.endpoint ?? "auto",
    plan: o.plan ? normalizePlan(o.plan) : undefined,
    baseURL: o.baseURL?.replace(/\/+$/, ""),
    token: o.token,
    local: o.local?.models?.length ? { baseURL: (o.local.baseURL ?? "http://127.0.0.1:11434/v1").replace(/\/+$/, ""), models: list(o.local.models) } : undefined,
  }
}
