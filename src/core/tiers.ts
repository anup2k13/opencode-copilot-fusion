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

export function fusionPromoDiscount(plan: CopilotPlan, now = Date.now()): number {
  if (now >= FUSION_PROMO.until) return 0
  return plan === "free" || plan === "student" ? 0 : FUSION_PROMO.discount
}
