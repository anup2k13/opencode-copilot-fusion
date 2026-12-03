/**
 * Parity with Copilot's HydraFusion runtime: the event contract of `@microsoft/copilot-sdk`
 * (session events), review-skip reasons, cancellation, routing failure, compaction routing and
 * billing attribution.
 */
import { describe, expect, test } from "bun:test"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { copilotCharge, FusionRouterUnavailableError } from "../src/core/fusion-model.ts"
import { runCommand } from "../src/status.ts"
import { HARD, harness, MEDIUM, Models, Router, settings, step, user, withToolResults } from "./helpers.ts"

const REJECT = '{"assessment":"revise","score":2,"feedback":"The flag is never parsed.","defect":{"target":"src/cli.ts","evidence":"argv not read"}}'
const of = (events: { type: string; data: any }[], type: string) => events.filter((e) => e.type === type)

async function planFor(prompt: string, tier: string) {
  const probe = harness()
  await step(probe.lm, [user(prompt)], tier)
  return probe.events.find((e) => e.type === "session.fusion_resolved")!.data
}

function abortError() {
  return Object.assign(new Error("The operation was aborted."), { name: "AbortError" })
}

describe("event contract", () => {
  test("resolved plans carry the synthetic model, policy, latency and versions", async () => {
    const { lm, events } = harness({ modelId: "fusion" })
    await step(lm, [user(MEDIUM)], "high")
    const plan = of(events, "session.fusion_resolved")[0]!.data
    expect(plan.syntheticModel).toBe("fusion")
    expect(plan.policy).toBe("hydrafusion")
    expect(typeof plan.routingLatencyMs).toBe("number")
    expect(plan.planVersion).toBeDefined()
    expect(plan.policyVersion).toBeDefined()
    const started = of(events, "session.fusion_route_started")[0]!.data
    expect(started).toMatchObject({ syntheticModel: "fusion", policy: "hydrafusion", turnKind: "user" })
    const completed = of(events, "session.fusion_completed")[0]!.data
    expect(completed.syntheticModel).toBe("fusion")
  })

  test("the policy names the routing ID that served the turn", async () => {
    const router = new Router(() => "gpt-6.2-sol", { policy: () => "intelligence" })
    const { lm, events } = harness({ router })
    await step(lm, [user(MEDIUM)], "high")
    expect(of(events, "session.fusion_resolved")[0]!.data.policy).toBe("intelligence")
  })

  test("completion reports token totals; phases report their output and verdicts", async () => {
    const { lm, events } = harness()
    await step(lm, [user(MEDIUM)], "high")
    const completed = of(events, "session.fusion_completed")[0]!.data
    expect(completed).toMatchObject({ outcome: "completed", requestCount: 2, inputTokens: 1100, outputTokens: 220, cachedTokens: 0 })
    const [primary, judge] = of(events, "assistant.fusion_phase_completed").map((e) => e.data)
    expect(primary.phaseKind).toBe("primary")
    expect(primary.content).toContain("answer from")
    expect(primary.verdict).toBeNull()
    expect(primary.readOnly).toBeUndefined()
    expect(judge.phaseKind).toBe("judge")
    expect(judge.verdict).toBe("accept")
    expect(judge.content).toContain("approve")
  })

  test("critics report their verdicts", async () => {
    const plan = await planFor(HARD, "max")
    const models = new Models().script(plan.critics[0].model, { text: REJECT })
    const { lm, events } = harness({ models })
    await step(lm, [user(HARD)], "max")
    const critics = of(events, "assistant.fusion_phase_completed").filter((e) => e.data.phaseKind === "critic")
    expect(critics.map((e) => e.data.verdict).sort()).toEqual(["accept", "reject"])
  })

  test("a phase-free Single reports its effort and no phase events", async () => {
    const { lm, events } = harness()
    await step(lm, [user("what does this function do?")])
    expect(of(events, "assistant.fusion_phase_started")).toHaveLength(0)
    const completed = of(events, "session.fusion_completed")[0]!.data
    expect(completed.finalSourcePhaseId).toBeNull()
    expect(completed.reasoningEffort).toBeDefined()
  })

  test("tool activity is reported with an opaque ID, matched across steps", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "edit", input: { file: "src/cli.ts" } } }, { text: "Done." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    await step(lm, withToolResults([user(MEDIUM)], s1), "high")
    const activity = of(events, "assistant.fusion_phase_activity").map((e) => e.data)
    const started = activity.find((a) => a.activity === "tool_started")!
    const completed = activity.find((a) => a.activity === "tool_completed")!
    expect(started.toolCallId).toBe(completed.toolCallId)
    expect(started.toolCallId).not.toBe(s1.toolCalls[0]!.toolCallId)
    expect(activity.some((a) => a.activity === "model_output" && a.totalResponseSizeBytes > 0)).toBe(true)
    expect(activity.every((a) => a.model === undefined && a.phaseKind === "primary")).toBe(true)
  })

  test("a read-only first pass is marked readOnly", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "read", input: {} } }, { text: "It's in src/cli.ts." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    await step(lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(of(events, "assistant.fusion_phase_completed")[0]!.data.readOnly).toBe(true)
  })
})

describe("review skipped", () => {
  test("selection_changed: the effort level changed while the first pass ran", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "edit", input: { file: "src/cli.ts" } } }, { text: "Done." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    const s2 = await step(lm, withToolResults([user(MEDIUM)], s1), "max")
    expect(models.calls.some((c) => c.kind === "generate")).toBe(false)
    expect(of(events, "session.fusion_completed")[0]!.data.reviewSkippedReason).toBe("selection_changed")
    expect(s2.text).toContain("review skipped: selection changed")
  })

  test("awaiting_background_work: the first pass left work running", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "bash", input: { command: "npm run dev", background: true } } }, { text: "Started the dev server." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    await step(lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(models.calls.some((c) => c.kind === "generate")).toBe(false)
    expect(of(events, "assistant.fusion_phase_completed")[0]!.data.endedWithBackgroundWork).toBe(true)
    const completed = of(events, "session.fusion_completed")[0]!.data
    expect(completed.reviewSkippedReason).toBe("awaiting_background_work")
    expect(completed.awaitingBackgroundWork).toBe(true)
  })

  test("without OpenCode's job list, a subagent call counts as background work", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "subagent", input: { description: "write the tests", prompt: "..." } } }, { text: "A subagent is writing the tests." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    await step(lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(of(events, "session.fusion_completed")[0]!.data.reviewSkippedReason).toBe("awaiting_background_work")
  })

  test("OpenCode's job list decides: work still running skips review, even when no tool asked for the background", async () => {
    const plan = await planFor(MEDIUM, "high")
    // A foreground command that moved to the background when its timeout ran out.
    const models = new Models().script(plan.primaryModel, { tool: { name: "shell", input: { command: "npm test" } } }, { text: "The tests are still running." })
    const h = harness({ models })
    const asked: [string, number][] = []
    h.deps.backgroundJobs = (sessionID, since) => (asked.push([sessionID, since]), 1)
    const s1 = await step(h.lm, [user(MEDIUM)], "high")
    await step(h.lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(asked.at(-1)![0]).toBe("s1")
    expect(of(h.events, "assistant.fusion_phase_completed")[0]!.data.endedWithBackgroundWork).toBe(true)
    expect(of(h.events, "session.fusion_completed")[0]!.data.reviewSkippedReason).toBe("awaiting_background_work")
  })

  test("OpenCode's job list decides: background work that already finished does not skip review", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { tool: { name: "shell", input: { command: "make", background: true } } }, { text: "Built and fixed." })
    const h = harness({ models })
    h.deps.backgroundJobs = () => 0
    const s1 = await step(h.lm, [user(MEDIUM)], "high")
    await step(h.lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(h.models.calls.some((c) => c.kind === "generate")).toBe(true)
    expect(of(h.events, "session.fusion_completed")[0]!.data.reviewSkippedReason).toBeUndefined()
  })
})

describe("failure and cancellation", () => {
  test("a degraded phase is reported and recorded as the fallback model, not the failed one", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.primaryModel, { fail: Object.assign(new Error("overloaded"), { statusCode: 503 }) })
    const h = harness({ models })
    const out = await step(h.lm, [user(MEDIUM)], "high")
    const completedPhases = of(h.events, "assistant.fusion_phase_completed").map((e) => e.data)
    expect(completedPhases[0]).toMatchObject({ phaseKind: "primary", model: plan.fallbackModel })
    expect(of(h.events, "session.fusion_completed")[0]!.data).toMatchObject({ outcome: "degraded", finalSourceModel: plan.fallbackModel })
    expect(out.text).toContain("GPT-5.3-Codex (main pass")
    expect((await h.deps.sessions.get("s1")).followUpModel).toBe(plan.fallbackModel)
  })

  test("a phase-free Single that fails reports a failed completion", async () => {
    const plan = await planFor("what does this function do?", "standard")
    const fail = () => Object.assign(new Error("bad request"), { statusCode: 400 })
    const models = new Models().script(plan.primaryModel, { fail: fail() }).script(plan.fallbackModel, { fail: fail() })
    const h = harness({ models })
    await expect(step(h.lm, [user("what does this function do?")])).rejects.toThrow("bad request")
    expect(of(h.events, "session.fusion_completed").at(-1)!.data).toMatchObject({ outcome: "failed", failureReason: "http_400", finalSourceModel: null })
    expect((await h.deps.sessions.get("s1")).history.at(-1)!.outcome).toBe("failed")
  })

  test("a cancelled Single reports a cancelled completion", async () => {
    const plan = await planFor("what does this function do?", "standard")
    const abort = new AbortController()
    const models = new Models().script(plan.primaryModel, { onCall: () => abort.abort(), fail: abortError() })
    const h = harness({ models })
    await step(h.lm, [user("what does this function do?")], "standard", "s1", { signal: abort.signal })
    expect(of(h.events, "session.fusion_completed").at(-1)!.data.outcome).toBe("cancelled")
  })

  test("a cancelled staged turn closes its running phase as cancelled, without a completion", async () => {
    const plan = await planFor(MEDIUM, "high")
    const abort = new AbortController()
    const models = new Models().script(plan.judgeModel, { onCall: () => abort.abort(), fail: abortError() })
    const h = harness({ models })
    await step(h.lm, [user(MEDIUM)], "high", "s1", { signal: abort.signal })
    const failed = of(h.events, "assistant.fusion_phase_failed").map((e) => e.data)
    expect(failed).toHaveLength(1)
    expect(failed[0]).toMatchObject({ phaseKind: "judge", status: "cancelled" })
    expect(of(h.events, "session.fusion_completed")).toHaveLength(0)
    expect((await h.deps.sessions.get("s1")).history.at(-1)!.outcome).toBe("cancelled")
  })

  test("a new user message ends a turn that was still working", async () => {
    const plan = await planFor("what does this function do?", "standard")
    const models = new Models().script(plan.primaryModel, { tool: { name: "read", input: {} } })
    const h = harness({ models })
    const p1: LanguageModelV3Prompt = [user("what does this function do?")]
    const s1 = await step(h.lm, p1)
    await step(h.lm, [...withToolResults(p1, s1), user("never mind, what does main() do?")])
    const completions = of(h.events, "session.fusion_completed").map((e) => e.data.outcome)
    expect(completions).toEqual(["cancelled", "completed"])
  })
})

describe("routing", () => {
  test("discount: when the router is down, the fallback model runs on a legacy Auto token", async () => {
    const router = new Router(() => new Error("503 Service Unavailable"))
    router.legacy = (hints) => (hints.includes("gpt-5.3-codex") ? { availableModels: ["gpt-5.3-codex"], sessionToken: "legacy-tok", expiresAt: Date.now() + 3600_000 } : undefined)
    const { lm, models, events } = harness({ router, settings: settings({ billing: "discount" }) })
    const out = await step(lm, [user(MEDIUM)], "high")
    expect(of(events, "session.fusion_route_failed")[0]!.data).toMatchObject({ reason: "router_unavailable", fallbackModel: "gpt-5.3-codex" })
    expect(models.calls.map((c) => [c.model, c.meta.sessionToken])).toEqual([["gpt-5.3-codex", "legacy-tok"]])
    expect(of(events, "session.fusion_completed")[0]!.data).toMatchObject({ outcome: "degraded", degradedReason: "route_failed" })
    expect(out.progress.some((p) => p.includes("routing failed; continuing with GPT-5.3-Codex"))).toBe(true)
  })

  test("discount: without a covered fallback, the routing failure names no fallback and nothing is sent", async () => {
    const router = new Router(() => new Error("503"))
    const { lm, models, events } = harness({ router, settings: settings({ billing: "discount" }) })
    await expect(step(lm, [user(MEDIUM)], "high")).rejects.toBeInstanceOf(FusionRouterUnavailableError)
    expect(of(events, "session.fusion_route_failed")[0]!.data.fallbackModel).toBe("none")
    expect(models.calls).toHaveLength(0)
  })

  test("router tokens are kept per routing tier", async () => {
    const router = new Router((prompt) => (prompt.startsWith("Review this solution") ? "gpt-6.2-sol" : "claude-sonnet-5.5"), { tokenPerTier: true })
    const { lm, models } = harness({ router, settings: settings({ billing: "discount" }) })
    // A Standard turn mints a token for GPT-6.2 Sol...
    const p1: LanguageModelV3Prompt = [user("Review this solution: is this loop correct?")]
    const s1 = await step(lm, p1, "standard")
    expect(models.calls[0]!.meta.sessionToken).toBe("tok-gpt-6.2-sol@standard")
    // ...which must not bill GPT-6.2 Sol's review in a High turn.
    await step(lm, [...p1, { role: "assistant", content: [{ type: "text", text: s1.text }] }, user(MEDIUM)], "high")
    const review = models.calls.find((c) => c.kind === "generate")!
    expect(review.model).toBe("gpt-6.2-sol")
    expect(review.meta.sessionToken).toBe("tok-gpt-6.2-sol@high")
  })

  test("discount: a judge comes from another family than the router's main-pass pick", async () => {
    const router = new Router((prompt) => (prompt.startsWith("Review this solution") ? "gpt-6.2-sol" : "claude-sonnet-5.5"))
    const { lm, models, events } = harness({ router, settings: settings({ billing: "discount" }) })
    await step(lm, [user(MEDIUM)], "high")
    const plan = of(events, "session.fusion_resolved")[0]!.data
    expect(plan.primaryModel).toBe("claude-sonnet-5.5")
    expect(plan.judgeModel).toBe("gpt-6.2-sol")
    expect(models.calls.map((c) => c.model)).toEqual(["claude-sonnet-5.5", "gpt-6.2-sol"])
  })

  test("discount: the router's pick runs even while it is cooling down locally", async () => {
    const router = new Router(() => "claude-sonnet-5")
    const h = harness({ router, settings: settings({ billing: "discount" }) })
    h.deps.health.fail("claude-sonnet-5", 503)
    await step(h.lm, [user("what does this function do?")])
    expect(h.models.calls[0]!.model).toBe("claude-sonnet-5")
    expect(h.models.calls[0]!.meta.sessionToken).toBe("tok-claude-sonnet-5")
  })

  test("a planned effort a model lacks is normalized for the call", async () => {
    const anchors = { "fusion-claude-opus-5.5": { model: "claude-opus-5.5", effort: "xhigh" as const } }
    const { lm, models, events } = harness({ modelId: "fusion-claude-opus-5.5", settings: settings({ anchors }) })
    await step(lm, [user(MEDIUM)], "high")
    expect(of(events, "session.fusion_resolved")[0]!.data.primaryReasoningEffort).toBe("xhigh")
    expect(models.calls[0]!.options.providerOptions).toEqual({ mock: { effort: "high" } })
    expect(of(events, "assistant.fusion_phase_started")[0]!.data.reasoningEffort).toBe("high")
  })
})

describe("compaction", () => {
  test("compaction routes as a compaction turn and stays on the conversation's model", async () => {
    const h = harness()
    const p1: LanguageModelV3Prompt = [user("what does this function do?")]
    const s1 = await step(h.lm, p1)
    const model = h.models.calls[0]!.model
    const history: LanguageModelV3Prompt = [...p1, { role: "assistant", content: [{ type: "text", text: s1.text }] }, user("Summarize the conversation so far.")]
    const out = await step(h.lm, history, "standard", "s1", { kind: "compaction" })
    expect(out.progress).toHaveLength(0)
    const compaction = h.models.calls.at(-1)!
    expect(compaction.model).toBe(model)
    expect(compaction.meta.interaction).toBe("conversation-compaction")
    const started = of(h.events, "session.fusion_route_started").at(-1)!.data
    expect(started.turnKind).toBe("compaction")
    expect(of(h.events, "session.fusion_resolved").at(-1)!.data).toMatchObject({ primaryModel: model, primarySelection: "sticky", pattern: "single" })
    expect(of(h.events, "session.fusion_completed").at(-1)!.data).toMatchObject({ outcome: "completed", finalSourceModel: model })
    expect((await h.deps.sessions.get("s1")).rerouteNext).toBe(true)
  })

  test("a compaction the last route said to reroute asks the router again", async () => {
    const router = new Router(() => "claude-opus-5.5")
    const h = harness({ router })
    const state = await h.deps.sessions.get("s1")
    Object.assign(state, { followUpModel: "gpt-6.1-terra", nextCompactionTurn: "reroute" })
    await step(h.lm, [user("Summarize the conversation so far.")], "max", "s1", { kind: "compaction" })
    expect(router.calls).toHaveLength(1)
    expect(h.models.calls[0]!.model).toBe("claude-opus-5.5")
  })
})

describe("AI credits", () => {
  test("Copilot's charge is read where each wire API reports it", () => {
    expect(copilotCharge({ choices: [], usage: {}, copilot_usage: { total_nano_aiu: 1200 } })).toBe(1200)
    expect(copilotCharge({ type: "response.completed", response: { usage: {}, copilot_usage: { total_nano_aiu: 7 } } })).toBe(7)
    expect(copilotCharge({ type: "message_delta", usage: { output_tokens: 3 } })).toBeUndefined()
    expect(copilotCharge({ copilot_usage: { total_nano_aiu: -1 } })).toBeUndefined()
    expect(copilotCharge(undefined)).toBeUndefined()
  })

  test("the completion reports Copilot's charge for every call, and the record uses it", async () => {
    const models = new Models()
    models.charge = 2_000_000_000
    const h = harness({ models })
    await step(h.lm, [user(MEDIUM)], "high")
    // Raw frames are requested for the charge and are not passed on.
    expect(h.models.calls.filter((c) => c.kind === "stream").every((c) => c.options.includeRawChunks === true)).toBe(true)
    const completed = of(h.events, "session.fusion_completed")[0]!.data
    expect(completed).toMatchObject({ requestCount: 2, totalNanoAiu: 4_000_000_000, aiCreditsStatus: "complete" })
    expect(of(h.events, "assistant.fusion_phase_completed").map((e) => e.data.usage.nanoAiu)).toEqual([2_000_000_000, 2_000_000_000])
    const record = (await h.deps.sessions.get("s1")).history.at(-1)!
    expect(record.aiCreditsStatus).toBe("complete")
    expect(record.discountedCost).toBeCloseTo(0.04, 10)
    const status = await runCommand({ sessionID: "s1", args: "status", pool: h.pool, modelId: "fusion", sessions: h.deps.sessions, settings: settings(), plan: "pro_plus" })
    expect(status).toContain("charged 4.00 AI credits ($0.040), as reported by Copilot")
  })

  test("a turn where some calls reported no charge is partial; the rest is estimated", async () => {
    const plan = await planFor(MEDIUM, "high")
    const models = new Models().script(plan.judgeModel, { text: '{"assessment":"approve","score":5,"feedback":""}', nanoAiu: null })
    models.charge = 1_000_000_000
    const h = harness({ models })
    await step(h.lm, [user(MEDIUM)], "high")
    const completed = of(h.events, "session.fusion_completed")[0]!.data
    expect(completed).toMatchObject({ totalNanoAiu: 1_000_000_000, aiCreditsStatus: "partial" })
    const record = (await h.deps.sessions.get("s1")).history.at(-1)!
    const judge = record.models.find((m) => m.phase === "Review pass")!
    expect(record.discountedCost).toBeCloseTo(0.01 + judge.usage.cost, 10)
  })

  test("without reported charges the status is unavailable, not a zero charge", async () => {
    const h = harness()
    await step(h.lm, [user("what does this function do?")])
    const completed = of(h.events, "session.fusion_completed")[0]!.data
    expect(completed).toMatchObject({ totalNanoAiu: 0, aiCreditsStatus: "unavailable" })
    const status = await runCommand({ sessionID: "s1", args: "status", pool: h.pool, modelId: "fusion", sessions: h.deps.sessions, settings: settings(), plan: "pro_plus" })
    expect(status).toContain("Copilot reported no charge")
  })

  test("titles and compaction pass raw frames on only when OpenCode asked for them", async () => {
    const models = new Models()
    models.charge = 5
    const h = harness({ models })
    const quiet = await step(h.lm, [user("Generate a title for this conversation: fix the CLI")], "standard", "s1", { kind: "title" })
    expect(quiet.parts.some((p) => p.type === "raw")).toBe(false)
    expect(h.models.calls.at(-1)!.options.includeRawChunks).toBe(true)
    const verbose = await step(h.lm, [user("Generate a title for this conversation: fix the CLI")], "standard", "s1", { kind: "title", includeRawChunks: true })
    expect(verbose.parts.some((p) => p.type === "raw")).toBe(true)
  })
})

describe("billing", () => {
  test("a promotion the server attached to the effort level sets the discounted cost", async () => {
    const router = new Router(() => "gpt-6.1-terra")
    const h = harness({ router, settings: settings({ billing: "discount" }) })
    h.deps.autoTiers = () => ({ tiers: [{ id: "balance", fusionTier: "standard", enabled: true, pickerVisible: true, promo: { discountPercent: 50 } }] })
    await step(h.lm, [user("what does this function do?")])
    const record = (await h.deps.sessions.get("s1")).history.at(-1)!
    expect(record.discountedCost).toBeCloseTo(record.usage.cost * 0.5, 10)
  })
})
