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
 *
 * Copilot serves them from `GET /meta`, as the Copilot CLI runtime reads it:
 *
 *     { "models": [...],
 *       "auto": { "default_tier": "balance", "provider_id": "...",
 *                 "tiers": [{ "id": "hydrafusion", "display_name": "...", "description": "...", "type": "fusion",
 *                             "tier_level": "...", "status": { "enabled": true, "pickerVisible": true, "reason": "...", "message": "..." } }] },
 *       "service_messages": [{ "id": "...", "kind": "promotion", "message": "...", "discount_percent": 30,
 *                              "starts_at": "...", "ends_at": "...", "show_banner": true,
 *                              "applies_to": [{ "type": "auto_tier", "id": "hydrafusion" }] }] }
 *
 * Field names are read in either casing. The SDK's own shape (`billing.promo` on a tier,
 * `fusionTier`) is accepted too. Which effort level a preference serves is the runtime's binding
 * (see `fusionTierRoutingIds`), not a server field.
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
  displayName?: string
  /** Fusion effort level this preference serves, when it serves one. */
  fusionTier?: FusionTier
  enabled: boolean
  pickerVisible: boolean
  /** Why the preference is unavailable, when it is: machine-readable, then for people. */
  reason?: string
  statusMessage?: string
  promo?: AutoTierPromo
}

export interface AutoTierMetadata {
  defaultTier?: string
  tiers: AutoTierDescriptor[]
}

type Json = Record<string, unknown>
const obj = (v: unknown): Json | undefined => (v && typeof v === "object" && !Array.isArray(v) ? (v as Json) : undefined)
/** The first present field among the names given, e.g. snake_case and camelCase spellings. */
const field = (o: Json | undefined, ...names: string[]) => {
  for (const n of names) if (o && o[n] !== undefined && o[n] !== null) return o[n]
  return undefined
}
const str = (v: unknown) => (typeof v === "string" && v ? v : undefined)
const time = (v: unknown) => {
  const t = typeof v === "string" ? Date.parse(v) : typeof v === "number" ? v : NaN
  return Number.isFinite(t) ? t : undefined
}

function parsePromo(p: Json): AutoTierPromo {
  const percent = field(p, "discount_percent", "discountPercent")
  return {
    discountPercent: typeof percent === "number" && Number.isFinite(percent) ? Math.min(100, Math.max(0, percent)) : 0,
    startsAt: time(field(p, "starts_at", "startsAt")),
    endsAt: time(field(p, "ends_at", "endsAt")),
    message: str(p.message),
  }
}

/** Promotions Copilot sends as service messages, by the routing preference they apply to. */
function promosByTier(messages: unknown): Map<string, AutoTierPromo> {
  const out = new Map<string, AutoTierPromo>()
  if (!Array.isArray(messages)) return out
  for (const raw of messages) {
    const m = obj(raw)
    if (!m || (m.kind !== undefined && m.kind !== "promotion")) continue
    const targets = field(m, "applies_to", "appliesTo")
    if (!Array.isArray(targets)) continue
    for (const t of targets) {
      const target = obj(t)
      const id = target ? str(target.id) : str(t)
      const type = target ? str(target.type) : undefined
      if (id && (type === undefined || type === "auto_tier") && !out.has(id)) out.set(id, parsePromo(m))
    }
  }
  return out
}

/** Reads Auto tier metadata from a `/meta` response (or its `auto` block alone); undefined when absent. */
export function parseAutoTierMetadata(raw: unknown): AutoTierMetadata | undefined {
  const r = obj(raw)
  if (!r) return undefined
  const auto = obj(r.auto) ?? r
  if (!Array.isArray(auto.tiers)) return undefined
  const promos = promosByTier(field(r, "service_messages", "serviceMessages"))
  const tiers: AutoTierDescriptor[] = []
  for (const item of auto.tiers) {
    const t = obj(item)
    const id = t && str(t.id)
    if (!t || !id) continue
    const status = obj(t.status) ?? {}
    const promo = obj(obj(t.billing)?.promo)
    tiers.push({
      id,
      displayName: str(field(t, "display_name", "displayName")),
      fusionTier: normalizeFusionTier(field(t, "fusionTier", "fusion_tier")) ?? aliases[id.toLowerCase()],
      enabled: status.enabled !== false,
      pickerVisible: field(status, "pickerVisible", "picker_visible") !== false,
      reason: str(status.reason),
      statusMessage: str(status.message),
      promo: promo ? parsePromo(promo) : promos.get(id),
    })
  }
  return tiers.length ? { defaultTier: str(field(auto, "default_tier", "defaultTier")), tiers } : undefined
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

/** Why the server does not offer an effort level, in its words, when it said. */
export function unavailableReason(tier: FusionTier, meta?: AutoTierMetadata): string | undefined {
  const own = meta?.tiers.filter((t) => t.fusionTier === tier) ?? []
  return own.find((t) => !t.enabled && t.statusMessage)?.statusMessage ?? own.find((t) => !t.enabled && t.reason)?.reason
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
