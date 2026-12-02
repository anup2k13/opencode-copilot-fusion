/**
 * Copilot Fusion effort levels.
 *
 * GitHub names the user-facing levels Standard, High and Max. Copilot clients send them to the
 * Copilot API as Auto routing tiers: Standard is the `balance` Auto tier, High is the
 * `hydrafusion` tier (falling back to Auto `intelligence` when HydraFusion is not offered), and
 * Max is `hydrafusion-max` (no fallback). Fast is the latency tier that VS Code uses for inline
 * chat only; users cannot select it.
 */
export const fusionTiers = ["standard", "high", "max", "fast"] as const
export type FusionTier = (typeof fusionTiers)[number]

/** Tiers a user can pick in the model picker. */
export const selectableFusionTiers: readonly FusionTier[] = ["standard", "high", "max"]

export const defaultFusionTier: FusionTier = "standard"

/** The Copilot API `/auto` routing preference each Fusion tier stands for, most specific first. */
export const fusionTierRoutingIds: Readonly<Record<FusionTier, readonly string[]>> = {
  standard: ["balance"],
  high: ["hydrafusion", "intelligence"],
  max: ["hydrafusion-max"],
  fast: ["fast"],
}

/** Usage-metrics `model_selection_mode` value GitHub reports for each tier. */
export const fusionSelectionMode: Readonly<Record<FusionTier, string>> = {
  standard: "fusion_standard",
  high: "fusion_high",
  max: "fusion_max",
  fast: "fusion_fast",
}

export const fusionTierLabel: Readonly<Record<FusionTier, string>> = {
  standard: "Standard",
  high: "High",
  max: "Max",
  fast: "Fast",
}

/** Picker descriptions, as the GitHub Copilot app words them. */
export const fusionTierDescription: Readonly<Record<FusionTier, string>> = {
  standard: "Prioritizes versatile models for everyday coding.",
  high: "Prioritizes capable models for challenging tasks and deeper reasoning.",
  max: "Prioritizes the most capable models for the most demanding tasks and complex reasoning.",
  fast: "Only used in scenarios that require fast models.",
}

/** Retired names that older configuration may still carry. */
const aliases: Readonly<Record<string, FusionTier>> = {
  balance: "standard",
  balanced: "standard",
  hydrafusion: "high",
  "hydrafusion-max": "max",
  "fusion-standard": "standard",
  "fusion-high": "high",
  "fusion-max": "max",
  fusion_standard: "standard",
  fusion_high: "high",
  fusion_max: "max",
}

export function normalizeFusionTier(value: unknown): FusionTier | undefined {
  if (typeof value !== "string") return undefined
  const lower = value.trim().toLowerCase()
  if ((fusionTiers as readonly string[]).includes(lower)) return lower as FusionTier
  return aliases[lower]
}

/** The model name Copilot clients show for an effort level, e.g. "Copilot Fusion High". */
export function fusionModelName(tier: FusionTier): string {
  return `Copilot Fusion ${fusionTierLabel[tier]}`
}

/**
 * Copilot plans and the effort levels each includes (docs: "Copilot Fusion effort level
 * availability by Copilot plan").
 */
export type CopilotPlan = "free" | "student" | "pro" | "pro_plus" | "max" | "business" | "enterprise" | "unknown"

export function tiersForPlan(plan: CopilotPlan): readonly FusionTier[] {
  switch (plan) {
    case "free":
    case "student":
    case "pro":
      return ["standard", "fast"]
    default:
      return ["standard", "high", "max", "fast"]
  }
}

export function normalizePlan(value: unknown): CopilotPlan {
  if (typeof value !== "string") return "unknown"
  const v = value.toLowerCase().replace(/[\s-]+/g, "_")
  if (v.includes("enterprise")) return "enterprise"
  if (v.includes("business")) return "business"
  if (v.includes("student") || v.includes("edu")) return "student"
  if (v.includes("free") || v.includes("limited")) return "free"
  if (v === "pro_plus" || v.includes("pro+") || v.includes("plus")) return "pro_plus"
  if (v.includes("max")) return "max"
  if (v.includes("pro") || v.includes("individual")) return "pro"
  return "unknown"
}

/** Paid plans get the Fusion promotional discount on model costs through 2026-12-31. */
export const FUSION_PROMO = { discount: 0.3, until: Date.parse("2027-01-01T00:00:00Z") }

/**
 * Discount on routed calls. A promotion the server attached to the effort level's routing
 * preference wins; without one, the documented promotion for paid plans applies.
 */
export function fusionPromoDiscount(plan: CopilotPlan, now = Date.now(), promo?: AutoTierPromo): number {
  if (promo) {
    const active = promo.discountPercent > 0 && (promo.startsAt === undefined || now >= promo.startsAt) && (promo.endsAt === undefined || now < promo.endsAt)
    return active ? promo.discountPercent / 100 : 0
  }
  if (now >= FUSION_PROMO.until) return 0
  return plan === "free" || plan === "student" ? 0 : FUSION_PROMO.discount
}

/**
 * Server-advertised routing preferences, the account-bound Auto tier metadata Copilot clients
 * read (Copilot SDK `AutoTierMetadata`): which preferences exist, which Fusion effort level each
 * serves, whether the account may use it, and any promotion attached to it.
 */
export interface AutoTierPromo {
  /** 0-100. 0 or absent: an announcement only, no discount. */
  discountPercent: number
  /** UNIX ms. Absent: already started. */
  startsAt?: number
  /** UNIX ms. Absent: open-ended. */
  endsAt?: number
  message?: string
}

export interface AutoTierDescriptor {
  /** Routing ID sent unchanged as `tier` on `POST /auto`. */
  id: string
  /** Fusion effort level this preference serves, when it serves one. */
  fusionTier?: FusionTier
  enabled: boolean
  pickerVisible: boolean
  promo?: AutoTierPromo
}

export interface AutoTierMetadata {
  defaultTier?: string
  tiers: AutoTierDescriptor[]
}

const str = (v: unknown) => (typeof v === "string" && v ? v : undefined)
const time = (v: unknown) => {
  const t = typeof v === "string" ? Date.parse(v) : typeof v === "number" ? v : NaN
  return Number.isFinite(t) ? t : undefined
}

/** Reads Auto tier metadata in either wire casing (`fusion_tier` or `fusionTier`); undefined when absent. */
export function parseAutoTierMetadata(raw: unknown): AutoTierMetadata | undefined {
  if (!raw || typeof raw !== "object") return undefined
  const r = raw as Record<string, unknown>
  const auto = (r.auto && typeof r.auto === "object" ? r.auto : r) as Record<string, unknown>
  if (!Array.isArray(auto.tiers)) return undefined
  const tiers: AutoTierDescriptor[] = []
  for (const item of auto.tiers) {
    if (!item || typeof item !== "object") continue
    const t = item as Record<string, unknown>
    const id = str(t.id)
    if (!id) continue
    const status = (t.status && typeof t.status === "object" ? t.status : {}) as Record<string, unknown>
    const billing = (t.billing && typeof t.billing === "object" ? t.billing : {}) as Record<string, unknown>
    const p = billing.promo && typeof billing.promo === "object" ? (billing.promo as Record<string, unknown>) : undefined
    const percent = p ? (p.discountPercent ?? p.discount_percent) : undefined
    tiers.push({
      id,
      fusionTier: normalizeFusionTier(t.fusionTier ?? t.fusion_tier) ?? aliases[id.toLowerCase()],
      enabled: status.enabled !== false,
      pickerVisible: (status.pickerVisible ?? status.picker_visible) !== false,
      promo: p
        ? {
            discountPercent: typeof percent === "number" && Number.isFinite(percent) ? percent : 0,
            startsAt: time(p.startsAt ?? p.starts_at),
            endsAt: time(p.endsAt ?? p.ends_at),
            message: str(p.message),
          }
        : undefined,
    })
  }
  return tiers.length ? { defaultTier: str(auto.defaultTier ?? auto.default_tier), tiers } : undefined
}

/**
 * The `/auto` routing IDs to try for an effort level, in order: the server's enabled bindings
 * first, then the built-in ones it does not list as disabled (High falls back to `intelligence`).
 */
export function routingIdsFor(tier: FusionTier, meta?: AutoTierMetadata): string[] {
  const builtIn = fusionTierRoutingIds[tier]
  if (!meta) return [...builtIn]
  const served = meta.tiers.filter((t) => t.fusionTier === tier)
  const ids = served.filter((t) => t.enabled).map((t) => t.id)
  for (const id of builtIn) {
    if (ids.includes(id)) continue
    const listed = meta.tiers.find((t) => t.id === id)
    if (!listed || listed.enabled) ids.push(id)
  }
  return ids
}

/** The server's promotion for an effort level, when it attached one. */
export function promoFor(tier: FusionTier | undefined, meta?: AutoTierMetadata): AutoTierPromo | undefined {
  if (!tier || !meta) return undefined
  const ids = routingIdsFor(tier, meta)
  return meta.tiers.find((t) => t.promo && (t.fusionTier === tier || ids[0] === t.id))?.promo
}

/**
 * Effort levels to offer in the picker. The plan decides first (docs: High and Max need Pro+, Max,
 * Business or Enterprise); server metadata, when it describes a level, can hide it or disable it.
 */
export function availableFusionTiers(plan: CopilotPlan, meta?: AutoTierMetadata): FusionTier[] {
  const byPlan = tiersForPlan(plan)
  return selectableFusionTiers.filter((tier) => {
    if (!byPlan.includes(tier)) return false
    if (!meta || tier === "standard") return true
    const own = meta.tiers.filter((t) => t.fusionTier === tier)
    if (!own.length) return true
    if (own.every((t) => !t.pickerVisible)) return false
    return routingIdsFor(tier, meta).length > 0
  })
}
