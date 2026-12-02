import { describe, expect, test } from "bun:test"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { cleanPrompt, COMMAND_MARK, FusionRouterUnavailableError } from "../src/core/fusion-model.ts"
import { HARD, harness, MEDIUM, Models, poolOf, Router, settings, step, system, user, withToolResults } from "./helpers.ts"

const REJECT = '{"assessment":"revise","score":2,"feedback":"The flag is never parsed.","defect":{"target":"src/cli.ts","evidence":"argv not read"}}'
const APPROVE = '{"assessment":"approve","score":5,"feedback":""}'

describe("Single", () => {
  test("streams the model's answer live, shows the model, adds a footer", async () => {
    const { lm, models, events } = harness()
    const out = await step(lm, [system("sys"), user("what does this function do?")], "standard")
    expect(models.calls.length).toBe(1)
    const used = models.calls[0]!.model
    expect(out.text).toContain(`answer from ${used}`)
    expect(out.progress[0]).toBe("Copilot Fusion · Choosing a Copilot Fusion workflow...")
    expect(out.progress.some((p) => p.includes("Selected Single workflow"))).toBe(true)
    expect(out.text).toMatch(/Copilot Fusion Standard · Single/)
    expect(out.finish?.finishReason.unified).toBe("stop")
    expect(events.map((e) => e.type)).toEqual(["session.fusion_route_started", "session.fusion_resolved", "session.fusion_completed"])
  })

  test("tool calls go back to OpenCode and the next step continues the same model", async () => {
    const models = new Models()
    const { lm } = harness({ models })
    const prompt: LanguageModelV3Prompt = [user("what does this function do?")]
    // Find which model Single picks, then script it.
    const first = await step(harness().lm, prompt)
    const picked = first.text.match(/answer from ([\w.-]+)/)![1]!
    models.script(picked, { tool: { name: "read", input: { path: "a.ts" } } }, { text: "It parses input." })
    const s1 = await step(lm, prompt)
    expect(s1.toolCalls.length).toBe(1)
    expect(s1.finish?.finishReason.unified).toBe("tool-calls")
    const s2 = await step(lm, withToolResults(prompt, s1))
    expect(s2.text).toContain("It parses input.")
    expect(models.calls.map((c) => c.model)).toEqual([picked, picked])
    expect(models.calls[0]!.meta.initiator).toBe("user")
    expect(models.calls[1]!.meta.initiator).toBe("agent")
  })
})

describe("Cascade", () => {
  test("a judge that approves releases the held-back draft", async () => {
    const { lm, models, events } = harness()
    const out = await step(lm, [user(MEDIUM)], "high")
    const plan = events.find((e) => e.type === "session.fusion_resolved")!.data
    expect(plan.pattern).toBe("cascade")
    expect(models.calls.map((c) => c.model)).toEqual([plan.primaryModel, plan.judgeModel])
    expect(models.calls[1]!.kind).toBe("generate")
    expect(models.calls[1]!.options.tools).toBeUndefined()
    expect(out.text.split(`answer from ${plan.primaryModel}`).length).toBe(2)
    expect(out.progress.some((p) => p.includes("Review pass completed"))).toBe(true)
    expect(out.progress.some((p) => p.includes("Review accepted the result."))).toBe(true)
    expect(out.text).toContain("accepted")
  })

  test("a judge that rejects escalates to a stronger model with the feedback", async () => {
    const models = new Models()
    const probe = harness()
    await step(probe.lm, [user(MEDIUM)], "high")
    const plan = probe.events.find((e) => e.type === "session.fusion_resolved")!.data
    models.script(plan.judgeModel, { text: REJECT })
    models.script(plan.repairModel, { text: "Fixed: the flag is parsed now." })
    const { lm, events } = harness({ models })
    const out = await step(lm, [user(MEDIUM)], "high")
    expect(models.calls.map((c) => c.model)).toEqual([plan.primaryModel, plan.judgeModel, plan.repairModel])
    expect(out.text).not.toContain(`answer from ${plan.primaryModel}`)
    expect(out.text).toContain("Fixed: the flag is parsed now.")
    const repairPrompt = models.calls[2]!.options.prompt
    const injected = repairPrompt.map((m) => JSON.stringify(m)).join("\n")
    expect(injected).toContain("The flag is never parsed.")
    expect(injected).toContain(`answer from ${plan.primaryModel}`)
    expect(out.progress.some((p) => p.includes("Review requested changes."))).toBe(true)
    expect(out.progress.some((p) => p.startsWith("Copilot Fusion · Fix-up pass running"))).toBe(true)
    expect(events.at(-1)!.data.finalSourceModel).toBe(plan.repairModel)
  })

  test("a repair pass that uses tools keeps its injected feedback across steps", async () => {
    const models = new Models()
    const probe = harness()
    await step(probe.lm, [user(MEDIUM)], "high")
    const plan = probe.events.find((e) => e.type === "session.fusion_resolved")!.data
    models.script(plan.judgeModel, { text: REJECT })
    models.script(plan.repairModel, { tool: { name: "edit", input: { file: "src/cli.ts" } } }, { text: "Done." })
    const { lm } = harness({ models })
    const prompt = [user(MEDIUM)]
    const s1 = await step(lm, prompt, "high")
    expect(s1.toolCalls.length).toBe(1)
    const s2 = await step(lm, withToolResults(prompt, s1), "high")
    expect(s2.text).toContain("Done.")
    expect(JSON.stringify(models.calls.at(-1)!.options.prompt)).toContain("The flag is never parsed.")
  })

  test("a first pass that only read files skips review", async () => {
    const models = new Models()
    const probe = harness()
    await step(probe.lm, [user(MEDIUM)], "high")
    const plan = probe.events.find((e) => e.type === "session.fusion_resolved")!.data
    models.script(plan.primaryModel, { tool: { name: "read", input: {} } }, { text: "It's in src/cli.ts." })
    const { lm, events } = harness({ models })
    const s1 = await step(lm, [user(MEDIUM)], "high")
    const s2 = await step(lm, withToolResults([user(MEDIUM)], s1), "high")
    expect(models.calls.length).toBe(2)
    expect(s2.text).toContain("review skipped: read only first pass")
    expect(events.at(-1)!.data.reviewSkippedReason).toBe("read_only_first_pass")
  })
})

describe("Critique", () => {
  test("critics review in parallel and the drafter revises", async () => {
    const models = new Models()
    const probe = harness()
    await step(probe.lm, [user(HARD)], "max")
    const plan = probe.events.find((e) => e.type === "session.fusion_resolved")!.data
    expect(plan.pattern).toBe("critique")
    models.script(plan.critics[0].model, { text: REJECT })
    models.script(plan.primaryModel, { text: "draft" }, { text: "revised answer" })
    const { lm } = harness({ models })
    const out = await step(lm, [user(HARD)], "max")
    const order = models.calls.map((c) => c.model)
    expect(order[0]).toBe(plan.primaryModel)
    expect(order.slice(1, 3).sort()).toEqual(plan.critics.map((c: { model: string }) => c.model).sort())
    expect(order[3]).toBe(plan.primaryModel)
    expect(out.text).toContain("revised answer")
    expect(out.text).not.toContain("draft\n")
    expect(out.progress.some((p) => p.includes("Revision pass running"))).toBe(true)
  })

  test("when every critic approves, the draft is committed without a revision", async () => {
    const { lm, models } = harness()
    await step(lm, [user(HARD)], "max")
    expect(models.calls.length).toBe(3)
  })
})

describe("follow-up turns", () => {
  test("a Single conversation stays on its model without routing again", async () => {
    const router = new Router(() => "claude-sonnet-5")
    const { lm, models, events } = harness({ router })
    const p1: LanguageModelV3Prompt = [user("what does this function do?")]
    const s1 = await step(lm, p1)
    const p2: LanguageModelV3Prompt = [...p1, { role: "assistant", content: [{ type: "text", text: s1.text }] }, user("and what does it return?")]
    const s2 = await step(lm, p2)
    expect(router.calls.length).toBe(1)
    expect(models.calls.map((c) => c.model)).toEqual(["claude-sonnet-5", "claude-sonnet-5"])
    expect(s2.progress[0]).toContain("Continuing with Claude Sonnet 5")
    // The footer from turn 1 never reaches the model.
    expect(JSON.stringify(models.calls[1]!.options.prompt)).not.toContain("Copilot Fusion Standard")
  })
})

describe("billing", () => {
  test("discount: Copilot's router picks the model and the call carries its session token", async () => {
    const router = new Router(() => "gpt-6.1-terra")
    const { lm, models } = harness({ router, settings: settings({ billing: "discount" }) })
    const out = await step(lm, [user("what does this function do?")])
    expect(models.calls[0]!.model).toBe("gpt-6.1-terra")
    expect(models.calls[0]!.meta.sessionToken).toBe("tok-gpt-6.1-terra")
    expect(out.text).toContain("GPT-6.1 Terra (main pass, Copilot-routed)")
  })

  test("discount: a model of choice runs when the router picks it", async () => {
    const router = new Router(() => "gpt-6.2-sol")
    const anchors = { "fusion-gpt-6.2-sol": { model: "gpt-6.2-sol", effort: "high" as const } }
    const { lm, models } = harness({ router, modelId: "fusion-gpt-6.2-sol", settings: settings({ billing: "discount", anchors }) })
    await step(lm, [user(MEDIUM)], "high")
    expect(models.calls[0]!.model).toBe("gpt-6.2-sol")
    expect(models.calls[0]!.meta.sessionToken).toBe("tok-gpt-6.2-sol")
    expect(models.calls[0]!.options.providerOptions).toEqual({ mock: { effort: "high" } })
  })

  test("discount: when the router picks another model, Fusion keeps the discount and says so", async () => {
    const router = new Router(() => "claude-sonnet-5.5")
    const anchors = { "fusion-claude-opus-5.5": { model: "claude-opus-5.5", effort: "high" as const } }
    const { lm, models } = harness({ router, modelId: "fusion-claude-opus-5.5", settings: settings({ billing: "discount", anchors }) })
    const out = await step(lm, [user("what does this function do?")])
    expect(models.calls[0]!.model).toBe("claude-sonnet-5.5")
    expect(models.calls[0]!.meta.sessionToken).toBe("tok-claude-sonnet-5.5")
    expect(out.text).toContain("instead of Claude Opus 5.5")
  })

  test("discount: never sends an unrouted request when the router is down", async () => {
    const router = new Router(() => new Error("503"))
    const { lm, models } = harness({ router, settings: settings({ billing: "discount" }) })
    await expect(step(lm, [user("hi there, what is this?")])).rejects.toBeInstanceOf(FusionRouterUnavailableError)
    expect(models.calls.length).toBe(0)
  })

  test("choice: the model of choice always runs; standard rate when the router disagrees", async () => {
    const router = new Router(() => "claude-sonnet-5")
    const anchors = { "fusion-gpt-6.2-sol": { model: "gpt-6.2-sol", effort: "high" as const } }
    const { lm, models } = harness({ router, modelId: "fusion-gpt-6.2-sol", settings: settings({ billing: "choice", anchors }) })
    const out = await step(lm, [user("what does this function do?")])
    expect(models.calls[0]!.model).toBe("gpt-6.2-sol")
    expect(models.calls[0]!.meta.sessionToken).toBeUndefined()
    expect(out.text).toContain("GPT-6.2 Sol (main pass, standard rate)")
  })
})

describe("resilience and commands", () => {
  test("a failing model degrades to the fallback model", async () => {
    const models = new Models()
    const probe = harness()
    await step(probe.lm, [user(MEDIUM)], "high")
    const plan = probe.events.find((e) => e.type === "session.fusion_resolved")!.data
    models.script(plan.primaryModel, { fail: Object.assign(new Error("overloaded"), { statusCode: 503 }) })
    const { lm, events } = harness({ models })
    const out = await step(lm, [user(MEDIUM)], "high")
    expect(models.calls.map((c) => c.model)).toContain(plan.fallbackModel)
    expect(events.some((e) => e.type === "assistant.fusion_phase_failed" && e.data.degradedToPhaseId)).toBe(true)
    expect(out.progress.some((p) => p.includes("Continuing with a fallback phase..."))).toBe(true)
    expect(events.at(-1)!.data.outcome).toBe("degraded")
  })

  test("/fusion commands answer locally without a model call", async () => {
    const h = harness()
    h.deps.command = async ({ args }) => `status: ${args}`
    const out = await step(h.lm, [user(`${COMMAND_MARK} status`)])
    expect(out.text).toBe("status: status")
    expect(h.models.calls.length).toBe(0)
  })

  test("history is cleaned of footers, progress and earlier commands", () => {
    const prompt: LanguageModelV3Prompt = [
      user(`${COMMAND_MARK} status`),
      { role: "assistant", content: [{ type: "text", text: "status table" }] },
      user("question"),
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "Copilot Fusion · Selected Single workflow · X" },
          { type: "text", text: "answer\n\n⁣_Copilot Fusion Standard · Single · X_" },
        ],
      },
      user("next"),
    ]
    const cleaned = cleanPrompt(prompt, "copilot-fusion")
    expect(cleaned.length).toBe(3)
    expect(cleaned[1]).toEqual({ role: "assistant", content: [{ type: "text", text: "answer" }] })
  })

  test("pool from a two-model allowlist uses both models", async () => {
    const pool = poolOf("GPT-6.2 Sol", "Claude Opus 5.5").map((m) => ({ ...m, effort: "high" as const }))
    const { lm, models } = harness({ pool })
    await step(lm, [user(HARD)], "max")
    expect(new Set(models.calls.map((c) => c.model))).toEqual(new Set(["gpt-6.2-sol", "claude-opus-5.5"]))
  })
})
