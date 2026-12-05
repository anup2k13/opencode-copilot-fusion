import { describe, expect, test } from "bun:test"
import { parseReview, judgeAccepts } from "../src/core/review.ts"
import { parseChoice, route } from "../src/core/router.ts"
import { normalizeRouterScores, scoreTurn } from "../src/core/signals.ts"
import { DEFAULT_POOL, HARD, MEDIUM, poolOf } from "./helpers.ts"

const scores = (prompt: string) => scoreTurn({ prompt, priorTurns: 0, historyChars: 0, toolCount: 12, hasImage: false, fileRefs: 0 })
const base = { pool: DEFAULT_POOL(), hasImage: false, promptTokens: 2_000, fusionId: "f", turnId: "t" }

describe("router", () => {
  test("Standard always runs a single model, cheaper for light work", () => {
    const light = route({ ...base, tier: "standard", scores: scores("what does this function do?") })
    const hard = route({ ...base, tier: "standard", scores: scores(HARD) })
    expect(light.pattern).toBe("single")
    expect(hard.pattern).toBe("single")
    expect(light.phasePlan).toEqual([])
    expect(["fast", "efficient"]).toContain(base.pool.find((m) => m.id === light.primaryModel)!.class)
    expect(["capable", "frontier"]).toContain(base.pool.find((m) => m.id === hard.primaryModel)!.class)
  })

  test("High cascades a substantial task: judge from another family, stronger repair", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM) })
    expect(plan.pattern).toBe("cascade")
    expect(plan.phasePlan.map((p) => p.kind)).toEqual(["primary", "judge", "repair"])
    expect(plan.phasePlan[2]!.conditional).toBe(true)
    const primary = base.pool.find((m) => m.id === plan.primaryModel)!
    const judge = base.pool.find((m) => m.id === plan.judgeModel)!
    const repair = base.pool.find((m) => m.id === plan.repairModel)!
    expect(judge.family).not.toBe(primary.family)
    expect(repair.strength).toBeGreaterThan(primary.strength)
  })

  test("Max critiques hard reasoning with critics from other families", () => {
    const plan = route({ ...base, tier: "max", scores: scores(HARD) })
    expect(plan.pattern).toBe("critique")
    expect(plan.critics!.length).toBe(2)
    const drafter = base.pool.find((m) => m.id === plan.primaryModel)!
    expect(drafter.class).toBe("frontier")
    const families = plan.critics!.map((c) => base.pool.find((m) => m.id === c.model)!.family)
    expect(families).not.toContain(drafter.family)
    expect(new Set(families).size).toBe(2)
    expect(plan.phasePlan.map((p) => p.kind)).toEqual(["draft", "critic", "critic", "revision"])
  })

  test("an allowlist of two models routes only between them", () => {
    const pool = poolOf("GPT-6.2 Sol", "Claude Opus 5.5").map((m) => ({ ...m, effort: "high" as const }))
    const plan = route({ ...base, pool, tier: "max", scores: scores(HARD) })
    const used = new Set([plan.primaryModel, ...(plan.critics ?? []).map((c) => c.model), plan.judgeModel, plan.repairModel].filter(Boolean))
    for (const id of used) expect(["gpt-6.2-sol", "claude-opus-5.5"]).toContain(id!)
    expect(plan.primaryReasoningEffort).toBe("high")
    expect(plan.critics?.[0]?.model).not.toBe(plan.primaryModel)
  })

  test("a pinned main model with effort wins; reviewers stay Fusion's", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM), pins: { primary: parseChoice("gpt-6.2-sol#high") } })
    expect(plan.primaryModel).toBe("gpt-6.2-sol")
    expect(plan.primarySelection).toBe("pinned")
    expect(plan.primaryReasoningEffort).toBe("high")
    expect(plan.judgeModel).toBeDefined()
  })

  test("Copilot's router pick serves a Single route", () => {
    const plan = route({ ...base, tier: "standard", scores: scores(MEDIUM), routerModel: "claude-sonnet-5" })
    expect(plan.primaryModel).toBe("claude-sonnet-5")
    expect(plan.primarySelection).toBe("copilot")
    expect(plan.routeSource).toBe("copilot")
  })

  test("sticky root keeps the previous turn's model when the rule allows its class", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM), previousRoot: "claude-sonnet-5" })
    expect(plan.primaryModel).toBe("claude-sonnet-5")
    expect(plan.primarySelection).toBe("sticky")
    // No workflow was substituted, so the contract leaves selectedRuleId absent.
    expect(plan.selectedRuleId).toBeUndefined()
  })

  test("sticky root substitutes a stronger rule's workflow to keep the previous root model", () => {
    const plan = route({ ...base, tier: "standard", scores: scores("what does this function do?"), previousRoot: "claude-opus-5.5" })
    expect(plan.ruleId).toBe("standard.light")
    expect(plan.selectedRuleId).toBe("standard.demanding")
    expect(plan.primaryModel).toBe("claude-opus-5.5")
    expect(plan.primarySelection).toBe("sticky")
  })

  test("sticky root never keeps a weaker model for a harder task", () => {
    const plan = route({ ...base, tier: "standard", scores: scores(HARD), previousRoot: "gpt-6-luna" })
    expect(plan.primaryModel).not.toBe("gpt-6-luna")
    expect(plan.selectedRuleId).toBeUndefined()
  })

  test("the primary effort is reported as planned; phases normalize it", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM), pins: { primary: parseChoice("claude-opus-5.5#xhigh") } })
    expect(plan.primaryModel).toBe("claude-opus-5.5")
    expect(plan.primaryReasoningEffort).toBe("xhigh")
  })

  test("plans carry the synthetic model, policy and version fields", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM), syntheticModel: "fusion-gpt-6.2-sol", policy: "intelligence" })
    expect(plan.syntheticModel).toBe("fusion-gpt-6.2-sol")
    expect(plan.policy).toBe("intelligence")
    expect(plan.policyVersion).toBeDefined()
    expect(plan.modelUniverseVersion).toBe(route({ ...base, tier: "standard", scores: scores("hi there") }).modelUniverseVersion)
    expect(route({ ...base, tier: "max", scores: scores(HARD) }).policy).toBe("hydrafusion-max")
  })

  test("subagent turns are forced to Single", () => {
    const plan = route({ ...base, tier: "max", scores: scores(HARD), forcePattern: "single" })
    expect(plan.pattern).toBe("single")
  })

  test("the LTS model is the deterministic fallback", () => {
    const plan = route({ ...base, tier: "high", scores: scores(MEDIUM) })
    expect(plan.fallbackModel).toBe("gpt-5.3-codex")
  })

  test("images exclude models without vision from root phases", () => {
    const pool = DEFAULT_POOL().map((m) => (m.id === "claude-opus-5.5" ? m : { ...m, vision: false }))
    const plan = route({ ...base, pool, tier: "standard", scores: scores("what is in this screenshot?"), hasImage: true })
    expect(plan.primaryModel).toBe("claude-opus-5.5")
  })
})

describe("signals and reviews", () => {
  test("router scores of any scale normalize to 0..1", () => {
    expect(normalizeRouterScores({ reasoning: 4, code_gen: 5, debugging: 1, tool_use: 2.5 })).toEqual({ reasoning: 0.8, codeGen: 1, debugging: 0.2, toolUse: 0.5 })
    expect(normalizeRouterScores({ reasoning: 0.4 })!.codeGen).toBe(0.5)
    expect(normalizeRouterScores({})).toBeUndefined()
  })

  test("review verdicts parse from fenced JSON, prose, or plain text", () => {
    expect(parseReview('```json\n{"assessment":"revise","score":2,"feedback":"bug","defect":{"target":"a.ts","evidence":"off by one"}}\n```')).toEqual({
      assessment: "revise",
      score: 2,
      feedback: "bug",
      defect: { target: "a.ts", evidence: "off by one" },
    })
    expect(parseReview('Here: {"assessment": "approve", "score": 5}').assessment).toBe("approve")
    expect(parseReview("LGTM, looks good").assessment).toBe("approve")
    expect(parseReview("The change misses the null case.").assessment).toBe("revise")
    expect(judgeAccepts({ assessment: "approve", score: 3 })).toBe(false)
    expect(judgeAccepts({ assessment: "approve", score: 4 })).toBe(true)
  })
})
