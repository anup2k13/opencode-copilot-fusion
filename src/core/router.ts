/**
 * The Copilot Fusion router: picks an execution pattern and the models that run it.
 *
 * The plan has the shape of Copilot's `session.fusion_resolved` event (pattern, phase plan,
 * primary/judge/repair/critic models, fallback and follow-up models, capability scores and the
 * policy rule that matched), so progress and replay read the same as in Copilot.
 *
 * Models of choice: `pins` force a model for a role; `prefer` ranks favourite models first
 * whenever the matched rule allows their capability class. Each chosen model carries how it was
 * chosen, so the response can say whether Copilot's router picked it (the route the Fusion
 * discount applies to) or the user did (standard rate).
 */
import { classRank, modelKey, type ModelClass, type ModelFamily, type PoolModel } from "./catalog.ts"
import { complexity, type CapabilityScores } from "./signals.ts"
import { fusionTierRoutingIds, type FusionTier } from "./tiers.ts"

export type FusionPattern = "single" | "cascade" | "critique"
export type FusionPhaseKind = "primary" | "judge" | "repair" | "draft" | "critic" | "revision" | "follow_up"
export type FusionScope = "root" | "review"
export type FollowUpAction = "reuse_primary" | "reroute"
export type ReasoningEffort = "low" | "medium" | "high" | "xhigh" | "max"
/** How a model came to fill a role. `copilot`: Copilot's router picked it. */
export type Selection = "copilot" | "fusion" | "preferred" | "pinned" | "sticky" | "fallback"

export const REASONING_EFFORTS: readonly ReasoningEffort[] = ["low", "medium", "high", "xhigh", "max"]

/** Version of the local routing policy (`POLICY`), reported as `policyVersion`. */
export const POLICY_VERSION = "opencode-copilot-fusion/2"
/** Version of the plan format, reported as `planVersion`. */
export const PLAN_VERSION = "1"

/** Stable short hash (FNV-1a, base 36) for identifiers that must not carry content. */
export function stableHash(text: string): string {
  let h = 2166136261
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619)
  return (h >>> 0).toString(36)
}

export interface PhasePlanStep {
  kind: FusionPhaseKind
  role: "solver" | "judge" | "critic"
  scope: FusionScope
  conditional: boolean
}

export interface CriticPlan {
  phaseId: string
  model: string
  reasoningEffort?: ReasoningEffort
  selection: Selection
}

export interface FusionPlan {
  contractVersion: 1
  fusionId: string
  turnId: string
  syntheticModel: string
  policy: string
  tier: FusionTier
  pattern: FusionPattern
  phasePlan: PhasePlanStep[]
  primaryModel: string
  primaryReasoningEffort?: ReasoningEffort
  primarySelection: Selection
  judgeModel?: string
  judgeReasoningEffort?: ReasoningEffort
  judgeSelection?: Selection
  repairModel?: string
  repairReasoningEffort?: ReasoningEffort
  repairSelection?: Selection
  secondaryModel: string | null
  critics?: CriticPlan[]
  fallbackModel: string
  followUpModel: string
  followUp: { userTurn: FollowUpAction; compactionTurn: FollowUpAction }
  scores: CapabilityScores
  complexity: number
  ruleId: string
  ruleIndex: number
  ruleName: string
  selectedRuleId?: string
  routeSource: "copilot" | "local"
  routingLatencyMs: number
  hint: string
  planVersion?: string
  policyVersion?: string
  /** Hash of the Fusion pool the plan chose from. */
  modelUniverseVersion?: string
}

/** A model reference with an optional effort, written `model#effort` (e.g. `gpt-6.2-sol#high`). */
export interface ModelChoice {
  model: string
  effort?: ReasoningEffort
}

export function parseChoice(value: string): ModelChoice {
  const [model, effort] = value.split("#")
  const e = effort?.trim().toLowerCase() as ReasoningEffort | undefined
  return { model: model!.trim(), effort: e && REASONING_EFFORTS.includes(e) ? e : undefined }
}

/** Models the user forces for a role. Unavailable choices fall back to Fusion's own pick. */
export interface RolePins {
  primary?: ModelChoice
  judge?: ModelChoice
  repair?: ModelChoice
  critics?: ModelChoice[]
  fallback?: ModelChoice
}

export interface RouteInput {
  tier: FusionTier
  scores: CapabilityScores
  pool: readonly PoolModel[]
  /** Root model of the previous turn, kept when the new rule allows it so the conversation stays cached. */
  previousRoot?: string
  /** Model Copilot's `/auto` router selected for this prompt, when it answered. */
  routerModel?: string
  /**
   * The router's pick runs the main pass of every pattern unless a pin or preference names another
   * model (discount billing). The other roles are then chosen around it, e.g. a judge from another family.
   */
  routerPrimary?: boolean
  hasImage: boolean
  /** Estimated prompt tokens, to keep each root phase within its model's context window. */
  promptTokens: number
  pins?: RolePins
  /** Favourite models, most preferred first. Used for any role whose rule allows their class. */
  prefer?: readonly ModelChoice[]
  /** Force a pattern (a subagent session always runs Single). */
  forcePattern?: FusionPattern
  maxCritics?: number
  preferLocal?: boolean
  fusionId: string
  turnId: string
  /** Synthetic model selected for the session (the picker entry, e.g. `fusion`). */
  syntheticModel?: string
  /** Routing policy (the `/auto` routing ID) that served the turn. */
  policy?: string
  now?: () => number
}

interface RoleSpec {
  cls: ModelClass
  effort?: ReasoningEffort
}

interface Rule {
  id: string
  name: string
  when: (c: number, s: CapabilityScores) => boolean
  pattern: FusionPattern
  primary: RoleSpec
  judge?: RoleSpec
  repair?: RoleSpec
  critics?: RoleSpec & { count: number }
}

const deep = (s: CapabilityScores) => Math.max(s.reasoning, s.debugging) >= 0.6

/** Local routing policy, one rule list per effort level; the first rule that matches wins. */
export const POLICY: Readonly<Record<FusionTier, readonly Rule[]>> = {
  // Standard: "Fusion selects one model for each task." Balances cost, quality and latency.
  standard: [
    { id: "standard.light", name: "Light task", when: (c) => c < 0.3, pattern: "single", primary: { cls: "efficient", effort: "low" } },
    { id: "standard.everyday", name: "Everyday task", when: (c) => c < 0.62, pattern: "single", primary: { cls: "versatile", effort: "medium" } },
    { id: "standard.demanding", name: "Demanding task", when: () => true, pattern: "single", primary: { cls: "capable", effort: "high" } },
  ],
  // High: balanced orchestration with moderate token savings.
  high: [
    { id: "high.direct", name: "Direct answer", when: (c) => c < 0.35, pattern: "single", primary: { cls: "versatile", effort: "medium" } },
    {
      id: "high.critique",
      name: "Hard reasoning or debugging",
      when: (c, s) => c >= 0.72 && deep(s),
      pattern: "critique",
      primary: { cls: "capable", effort: "high" },
      critics: { cls: "capable", effort: "medium", count: 1 },
    },
    {
      id: "high.cascade",
      name: "Draft and verify",
      when: () => true,
      pattern: "cascade",
      primary: { cls: "versatile", effort: "medium" },
      judge: { cls: "capable", effort: "low" },
      repair: { cls: "capable", effort: "high" },
    },
  ],
  // Max: frontier capability while still considering token efficiency.
  max: [
    { id: "max.direct", name: "Direct answer", when: (c) => c < 0.25, pattern: "single", primary: { cls: "capable", effort: "medium" } },
    {
      id: "max.cascade",
      name: "Draft and verify",
      when: (c, s) => c < 0.55 && !deep(s),
      pattern: "cascade",
      primary: { cls: "capable", effort: "high" },
      judge: { cls: "frontier", effort: "medium" },
      repair: { cls: "frontier", effort: "high" },
    },
    {
      id: "max.critique",
      name: "Deep reasoning",
      when: () => true,
      pattern: "critique",
      primary: { cls: "frontier", effort: "high" },
      critics: { cls: "frontier", effort: "medium", count: 2 },
    },
  ],
  // Fast: latency first. Copilot uses it only for VS Code inline chat.
  fast: [{ id: "fast.single", name: "Fast", when: () => true, pattern: "single", primary: { cls: "fast", effort: "low" } }],
}

const PHASE_PLANS: Record<FusionPattern, (critics: number) => PhasePlanStep[]> = {
  single: () => [],
  cascade: () => [
    { kind: "primary", role: "solver", scope: "root", conditional: false },
    { kind: "judge", role: "judge", scope: "review", conditional: false },
    { kind: "repair", role: "solver", scope: "root", conditional: true },
  ],
  critique: (n) => [
    { kind: "draft", role: "solver", scope: "root", conditional: false },
    ...Array.from({ length: n }, () => ({ kind: "critic" as const, role: "critic" as const, scope: "review" as const, conditional: false })),
    { kind: "revision", role: "solver", scope: "root", conditional: true },
  ],
}

export const PATTERN_LABEL: Record<FusionPattern, string> = { single: "Single", cascade: "Cascade", critique: "Critique" }

/** Models a phase may run on: tool-capable, fit the prompt, see images when needed, local only for Standard. */
export function eligible(pool: readonly PoolModel[], input: Pick<RouteInput, "tier" | "hasImage" | "promptTokens">, role: "root" | "review"): PoolModel[] {
  return pool.filter(
    (m) =>
      (role === "review" || m.tools) &&
      (!input.hasImage || m.vision || role === "review") &&
      (!m.local || (input.tier === "standard" && role === "root")) &&
      // Reviewers get only the context they need, so only root phases must fit the conversation.
      (role === "review" || m.context >= input.promptTokens + 4_000),
  )
}

const CHEAP_FIRST: ReadonlySet<ModelClass> = new Set(["fast", "efficient", "versatile"])

function price(m: PoolModel): number {
  return m.price ? m.price.input + m.price.output / 4 : 1e6
}

/** Best model of a class, walking to neighbouring classes when the class is empty. */
export function pickByClass(
  candidates: readonly PoolModel[],
  cls: ModelClass,
  opts: { avoidFamily?: ModelFamily; avoid?: ReadonlySet<string>; preferLocal?: boolean } = {},
): PoolModel | undefined {
  const rank = classRank(cls)
  const order = [rank, rank + 1, rank - 1, rank + 2, rank - 2, rank + 3, rank - 3, rank + 4, rank - 4]
  const usable = candidates.filter((m) => !opts.avoid?.has(m.id))
  for (const otherFamily of opts.avoidFamily ? [true, false] : [false]) {
    for (const r of order) {
      const group = usable.filter((m) => classRank(m.class) === r && (!otherFamily || m.family !== opts.avoidFamily))
      if (group.length === 0) continue
      return [...group].sort((a, b) => {
        if (opts.preferLocal && !!a.local !== !!b.local) return a.local ? -1 : 1
        if (CHEAP_FIRST.has(cls)) return price(a) - price(b) || b.strength - a.strength
        return b.strength - a.strength || price(a) - price(b)
      })[0]
    }
  }
  return undefined
}

export function findModel(pool: readonly PoolModel[], wanted: string | undefined): PoolModel | undefined {
  if (!wanted) return undefined
  const key = modelKey(wanted)
  return pool.find((m) => modelKey(m.id) === key || modelKey(m.name) === key)
}

export class NoModelAvailableError extends Error {
  override readonly name = "NoModelAvailableError"
}

interface Chosen {
  model: PoolModel
  /** Effort normalized to one the model supports. */
  effort?: ReasoningEffort
  /** Effort as planned, before normalization (`primaryReasoningEffort`). */
  planned?: ReasoningEffort
  selection: Selection
}

const choose = (model: PoolModel, wanted: ReasoningEffort | undefined, selection: Selection): Chosen => ({
  model,
  effort: clampEffort(model, wanted),
  planned: model.effort ?? wanted,
  selection,
})

/** A rule's role admits a model of its class or one step stronger. */
const admits = (cls: ModelClass, m: PoolModel) => classRank(m.class) >= classRank(cls) && classRank(m.class) <= classRank(cls) + 1

/**
 * A preferred model may fill a role when its class is the one the rule asks for or one step
 * stronger, and also one step weaker for the light roles (judge, critics) and light rules.
 */
function preferredFor(candidates: readonly PoolModel[], prefer: readonly ModelChoice[] | undefined, spec: RoleSpec, avoid: ReadonlySet<string>, avoidFamily?: ModelFamily): Chosen | undefined {
  if (!prefer?.length) return undefined
  const want = classRank(spec.cls)
  const fits = (m: PoolModel) => classRank(m.class) >= want - 1 && classRank(m.class) <= want + 1
  for (const otherFamily of avoidFamily ? [true, false] : [false]) {
    for (const choice of prefer) {
      const m = findModel(candidates, choice.model)
      if (m && !avoid.has(m.id) && fits(m) && (!otherFamily || m.family !== avoidFamily)) {
        return choose(m, choice.effort ?? spec.effort, "preferred")
      }
    }
  }
  return undefined
}

function pinned(candidates: readonly PoolModel[], choice: ModelChoice | undefined, spec: RoleSpec | undefined): Chosen | undefined {
  const m = findModel(candidates, choice?.model)
  return m ? choose(m, choice?.effort ?? spec?.effort, "pinned") : undefined
}

function byPolicy(candidates: readonly PoolModel[], spec: RoleSpec, opts: Parameters<typeof pickByClass>[2] = {}): Chosen | undefined {
  const m = pickByClass(candidates, spec.cls, opts)
  return m ? choose(m, spec.effort, "fusion") : undefined
}

export function route(input: RouteInput): FusionPlan {
  const start = input.now?.() ?? Date.now()
  const c = complexity(input.scores)
  const rules = POLICY[input.tier]
  let ruleIndex = rules.findIndex((r) => r.when(c, input.scores))
  if (ruleIndex < 0) ruleIndex = rules.length - 1
  let rule = rules[ruleIndex]!
  if (input.forcePattern && rule.pattern !== input.forcePattern) {
    const forced = rules.findIndex((r) => r.pattern === input.forcePattern)
    if (forced >= 0) {
      ruleIndex = forced
      rule = rules[forced]!
    } else rule = { ...rule, pattern: input.forcePattern }
  }

  const fusionPool = input.pool.filter((m) => m.inFusionPool)
  const root = eligible(fusionPool, input, "root")
  const review = eligible(fusionPool, input, "review").filter((m) => !m.local)
  const ltsModel = eligible(input.pool, input, "root").find((m) => m.lts)
  if (root.length === 0) {
    // The long-term support model serves when no other model is available.
    const fallback = ltsModel ?? input.pool[0]
    if (!fallback) throw new NoModelAvailableError("No Copilot Fusion model is available. Check your Copilot plan and model policies.")
    root.push(fallback)
  }
  if (review.length === 0) review.push(...root.filter((m) => !m.local))

  const pins = input.pins ?? {}
  // The workflow the plan runs: the matched rule's, unless sticky root routing substitutes another.
  let workflow = rule
  let selectedRuleId: string | undefined

  // Primary: a pin wins; then, for Single, Copilot's router pick (the discounted route); then a
  // preferred model; then the previous root model (warm cache); then policy.
  let primary: Chosen | undefined = pinned(root, pins.primary, workflow.primary)
  if (!primary && workflow.pattern === "single") {
    const pick = findModel(root, input.routerModel)
    if (pick) primary = choose(pick, workflow.primary.effort, "copilot")
  }
  primary ??= preferredFor(root, input.prefer, workflow.primary, new Set())
  if (!primary && input.routerPrimary) {
    const pick = findModel(root, input.routerModel)
    if (pick) primary = choose(pick, workflow.primary.effort, "copilot")
  }
  if (!primary && input.previousRoot) {
    const previous = findModel(root, input.previousRoot)
    if (previous && admits(workflow.primary.cls, previous)) {
      primary = choose(previous, workflow.primary.effort, "sticky")
    } else if (previous) {
      // Sticky root routing: keep the previous root model by running the workflow of a stronger rule
      // of this level that admits it (never a weaker one: a harder task must not stay on a weaker
      // model). `ruleId` stays the matched rule; `selectedRuleId` names the substituted workflow.
      const substitute = rules
        .filter((r) => r.id !== rule.id && (!input.forcePattern || r.pattern === input.forcePattern) && classRank(r.primary.cls) > classRank(rule.primary.cls) && admits(r.primary.cls, previous))
        .sort((a, b) => classRank(a.primary.cls) - classRank(b.primary.cls))[0]
      if (substitute) {
        workflow = substitute
        selectedRuleId = substitute.id
        primary = choose(previous, workflow.primary.effort, "sticky")
      }
    }
  }
  primary ??= byPolicy(root, workflow.primary, { preferLocal: input.preferLocal && input.tier === "standard" })
  if (!primary) throw new NoModelAvailableError("No Copilot Fusion model is available for this request.")

  const used = new Set<string>([primary.model.id])
  let judge: Chosen | undefined
  let repair: Chosen | undefined
  let critics: CriticPlan[] | undefined

  if (workflow.pattern === "cascade") {
    const spec = workflow.judge ?? { cls: "capable" }
    judge =
      pinned(review, pins.judge, spec) ??
      preferredFor(review, input.prefer, spec, used, primary.model.family) ??
      byPolicy(review, spec, { avoidFamily: primary.model.family, avoid: used }) ??
      byPolicy(review, spec)
    // Escalation goes to a stronger model than the one that drafted.
    const p = primary.model
    const stronger = root.filter((m) => m.id !== p.id && (classRank(m.class) > classRank(p.class) || m.strength > p.strength))
    const repairSpec = workflow.repair ?? { cls: "capable" }
    repair =
      pinned(root, pins.repair, repairSpec) ??
      preferredFor(stronger, input.prefer, repairSpec, used) ??
      byPolicy(stronger.length ? stronger : root, repairSpec, { avoid: used }) ??
      primary
    if (judge) used.add(judge.model.id)
  }

  if (workflow.pattern === "critique") {
    const spec = workflow.critics ?? { cls: "capable" as ModelClass, count: 1 }
    const wanted = Math.max(1, Math.min(input.maxCritics ?? 3, spec.count))
    const chosen: Chosen[] = []
    for (const pin of pins.critics ?? []) {
      const m = pinned(review, pin, spec)
      if (m && !chosen.some((x) => x.model.id === m.model.id) && chosen.length < wanted) chosen.push(m)
    }
    const families = new Set<ModelFamily>([primary.model.family])
    while (chosen.length < wanted) {
      const avoid = new Set([...used, ...chosen.map((x) => x.model.id)])
      const otherFamilies = review.filter((m) => !families.has(m.family))
      // Critics come from other model families so they don't share the drafter's blind spots.
      const next =
        preferredFor(otherFamilies, input.prefer, spec, avoid) ??
        byPolicy(otherFamilies, spec, { avoid }) ??
        preferredFor(review, input.prefer, spec, avoid) ??
        byPolicy(review, spec, { avoid })
      if (!next) break
      chosen.push(next)
      families.add(next.model.family)
    }
    // A critic may share the drafter's model only when nothing else is available.
    if (chosen.length === 0) chosen.push({ ...primary, effort: clampEffort(primary.model, spec.effort) })
    critics = chosen.map((x, i) => ({ phaseId: `critic-${i + 1}`, model: x.model.id, reasoningEffort: x.effort, selection: x.selection }))
  }

  const fallback =
    pinned(root, pins.fallback, undefined)?.model ??
    (ltsModel && ltsModel.id !== primary.model.id ? ltsModel : undefined) ??
    pickByClass(root, primary.model.class, { avoid: new Set([primary.model.id]) }) ??
    primary.model

  const pattern = workflow.pattern
  const plan: FusionPlan = {
    contractVersion: 1,
    fusionId: input.fusionId,
    turnId: input.turnId,
    syntheticModel: input.syntheticModel ?? "fusion",
    policy: input.policy ?? fusionTierRoutingIds[input.tier][0]!,
    tier: input.tier,
    pattern,
    phasePlan: PHASE_PLANS[pattern](critics?.length ?? 0),
    primaryModel: primary.model.id,
    // As planned; each phase normalizes it to a level its model supports.
    primaryReasoningEffort: primary.planned,
    primarySelection: primary.selection,
    judgeModel: judge?.model.id,
    judgeReasoningEffort: judge?.effort,
    judgeSelection: judge?.selection,
    repairModel: repair?.model.id,
    repairReasoningEffort: repair?.effort,
    repairSelection: repair?.selection,
    secondaryModel: critics?.[0]?.model ?? judge?.model.id ?? null,
    critics,
    fallbackModel: fallback.id,
    followUpModel: primary.model.id,
    // A Single route keeps later turns on its model (cache) until complexity drifts; an orchestrated
    // route is evaluated again on the next prompt, keeping the root model when the new rule allows it.
    followUp: { userTurn: pattern === "single" ? "reuse_primary" : "reroute", compactionTurn: "reuse_primary" },
    scores: input.scores,
    complexity: c,
    ruleId: rule.id,
    ruleIndex,
    ruleName: rule.name,
    selectedRuleId,
    routeSource: input.routerModel ? "copilot" : "local",
    routingLatencyMs: 0,
    hint: "",
    planVersion: PLAN_VERSION,
    policyVersion: POLICY_VERSION,
    modelUniverseVersion: stableHash(fusionPool.map((m) => m.id).sort().join(",")),
  }
  plan.hint = describePlan(plan, input.pool)
  plan.routingLatencyMs = (input.now?.() ?? Date.now()) - start
  return plan
}

export function clampEffort(model: PoolModel, wanted: ReasoningEffort | undefined): ReasoningEffort | undefined {
  // An effort the user fixed for the model wins over the rule's.
  if (model.effort) return model.effort
  if (!wanted || model.reasoningEfforts.length === 0) return undefined
  if (model.reasoningEfforts.includes(wanted)) return wanted
  const idx = REASONING_EFFORTS.indexOf(wanted)
  for (let d = 1; d < REASONING_EFFORTS.length; d++) {
    for (const i of [idx - d, idx + d]) {
      const e = REASONING_EFFORTS[i]
      if (e && model.reasoningEfforts.includes(e)) return e
    }
  }
  return undefined
}

export function displayName(pool: readonly PoolModel[], id: string | undefined): string {
  if (!id) return ""
  return findModel(pool, id)?.name ?? id
}

/** Short human-readable summary of the selected workflow, like Copilot's `hint`. */
export function describePlan(plan: FusionPlan, pool: readonly PoolModel[]): string {
  const n = (id?: string) => displayName(pool, id)
  switch (plan.pattern) {
    case "single":
      return `Using Single: ${n(plan.primaryModel)} completes the task.`
    case "cascade":
      return `Using Cascade: ${n(plan.primaryModel)} drafts, ${n(plan.judgeModel)} reviews, and ${n(plan.repairModel)} takes over if the review asks for changes.`
    case "critique":
      return `Using Critique: ${n(plan.primaryModel)} drafts, ${plan.critics!.map((c) => n(c.model)).join(" and ")} critique in parallel, and ${n(plan.primaryModel)} revises.`
  }
}
