/**
 * A stand-in for the Copilot API, for end-to-end runs of OpenCode with this plugin.
 * Serves /models, /meta (Auto tier metadata and promotions, in the shape the Copilot CLI runtime
 * reads), /auto and streaming /chat/completions with Copilot's `copilot_usage` charge, and logs
 * every model request.
 *
 *   bun test/e2e/mock-copilot.ts <port> <log-file>
 */
import { appendFileSync, writeFileSync } from "node:fs"

const port = Number(process.argv[2] ?? 4141)
const log = process.argv[3] ?? "mock-copilot.log"
writeFileSync(log, "")

const MODELS = [
  { id: "gpt-6-luna", name: "GPT-6 Luna", vendor: "OpenAI" },
  { id: "gpt-6.1-terra", name: "GPT-6.1 Terra", vendor: "OpenAI" },
  { id: "gpt-6.2-sol", name: "GPT-6.2 Sol", vendor: "OpenAI" },
  { id: "claude-sonnet-5.5", name: "Claude Sonnet 5.5", vendor: "Anthropic" },
  { id: "claude-opus-5.5", name: "Claude Opus 5.5", vendor: "Anthropic" },
  { id: "gemini-3.8-flash", name: "Gemini 3.8 Flash", vendor: "Google" },
  { id: "gpt-5.3-codex", name: "GPT-5.3-Codex", vendor: "OpenAI", noAuto: true },
].map((m) => ({
  id: m.id,
  name: m.name,
  vendor: m.vendor,
  model_picker_enabled: true,
  capabilities: { type: "chat", family: m.id, limits: { max_context_window_tokens: 200000, max_prompt_tokens: 180000, max_output_tokens: 32000 }, supports: { tool_calls: true, vision: true, streaming: true, reasoning_effort: ["low", "medium", "high"] } },
  policy: { state: "enabled" },
  billing: m.noAuto ? { multiplier: 1 } : { multiplier: 1, auto_discount: 0.1 },
  supported_endpoints: ["/chat/completions"],
}))

/** The router prefers Sol for prompts that mention "sol", Opus for "opus", else by tier. */
function pick(prompt: string, tier: string): string {
  const p = prompt.toLowerCase()
  if (p.includes("[route:sol]")) return "gpt-6.2-sol"
  if (p.includes("[route:opus]")) return "claude-opus-5.5"
  if (p.startsWith("critique this solution")) return "gpt-6.2-sol"
  if (p.startsWith("review this solution")) return "claude-sonnet-5.5"
  return tier === "hydrafusion-max" ? "claude-opus-5.5" : tier === "hydrafusion" ? "gpt-6.2-sol" : "gpt-6.1-terra"
}

function sse(chunks: object[]): Response {
  const body = chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n"
  return new Response(body, { headers: { "Content-Type": "text/event-stream" } })
}

Bun.serve({
  port,
  hostname: "127.0.0.1",
  async fetch(req) {
    const url = new URL(req.url)
    if (req.headers.get("authorization") !== "Bearer test-token") return new Response("unauthorized", { status: 401 })
    if (url.pathname === "/models") return Response.json({ data: MODELS })
    if (url.pathname === "/meta") {
      appendFileSync(log, JSON.stringify({ kind: "meta", apiVersion: req.headers.get("x-github-api-version") }) + "\n")
      return Response.json({
        models: MODELS,
        auto: {
          default_tier: "balance",
          provider_id: "github-copilot",
          tiers: [
            { id: "balance", display_name: "Balanced", description: "", type: "auto", tier_level: "standard", status: { enabled: true } },
            { id: "hydrafusion", display_name: "HydraFusion", description: "", type: "fusion", tier_level: "high", status: { enabled: true } },
            { id: "intelligence", display_name: "Intelligence", description: "", type: "auto", tier_level: "high", status: { enabled: true, pickerVisible: false } },
            { id: "hydrafusion-max", display_name: "HydraFusion Max", description: "", type: "fusion", tier_level: "max", status: { enabled: true } },
          ],
        },
        service_messages: [
          { id: "fusion-max-promo", kind: "promotion", message: "30% off Fusion Max", discount_percent: 30, ends_at: "2027-01-01T00:00:00Z", show_banner: true, applies_to: [{ type: "auto_tier", id: "hydrafusion-max" }] },
        ],
      })
    }
    if (url.pathname === "/auto") {
      const body = (await req.json()) as { prompt: string; tier?: string }
      const model = pick(body.prompt, body.tier ?? "balance")
      appendFileSync(log, JSON.stringify({ kind: "auto", tier: body.tier, model }) + "\n")
      return Response.json({
        session_token: `session-${model}`,
        expires_at: Math.floor(Date.now() / 1000) + 86400,
        selected_model: { id: model },
        hydra_scores: /root cause|deadlock|race condition/i.test(body.prompt) ? { reasoning: 0.8, code_gen: 0.8, debugging: 0.9, tool_use: 0.6 } : { reasoning: 0.2, code_gen: 0.2, debugging: 0.1, tool_use: 0.2 },
        discounted_costs: { [model]: 0.3 },
      })
    }
    if (url.pathname === "/chat/completions") {
      const body = (await req.json()) as { model: string; messages: { role: string; content: unknown }[]; tools?: unknown[]; stream?: boolean }
      const system = JSON.stringify(body.messages.filter((m) => m.role === "system"))
      const last = body.messages.at(-1)!
      const review = system.includes("review pass") || system.includes("You are critic")
      const hasToolResult = body.messages.some((m) => m.role === "tool")
      const revising = JSON.stringify(body.messages).includes("[Copilot Fusion review]")
      appendFileSync(
        log,
        JSON.stringify({
          kind: "chat",
          model: body.model,
          review,
          revising,
          tools: body.tools?.length ?? 0,
          sessionToken: req.headers.get("copilot-session-token"),
          initiator: req.headers.get("x-initiator"),
          interaction: req.headers.get("x-interaction-type"),
          apiVersion: req.headers.get("x-github-api-version"),
        }) + "\n",
      )
      const id = `chatcmpl-${Math.random().toString(36).slice(2)}`
      const base = { id, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: body.model }
      const usage = { prompt_tokens: 1200, completion_tokens: 150, total_tokens: 1350 }
      // Copilot's charge for the call, beside the usage: 0.25 AI credits, less on a routed session.
      const copilot_usage = { total_nano_aiu: req.headers.get("copilot-session-token") ? 175_000_000 : 250_000_000 }
      let text: string
      if (review) {
        // Critics ask for one change; the judge approves.
        text = system.includes("You are critic 1")
          ? JSON.stringify({ assessment: "revise", score: 3, feedback: "Also cover the timeout path.", defect: { target: "pool.ts", evidence: "timeout unhandled" } })
          : JSON.stringify({ assessment: "approve", score: 5, feedback: "" })
        if (!body.stream) return Response.json({ ...base, object: "chat.completion", choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" }], usage, copilot_usage })
      } else if (body.tools?.length && !hasToolResult && !revising && JSON.stringify(last).includes("[use-tool]")) {
        return sse([
          { ...base, choices: [{ index: 0, delta: { role: "assistant", content: null, tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "read", arguments: JSON.stringify({ path: "README.md" }) } }] }, finish_reason: null }] },
          { ...base, choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }], usage, copilot_usage },
        ])
      } else {
        text = revising ? `Revised answer from ${body.model}.` : `Answer from ${body.model}.`
      }
      return sse([
        { ...base, choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }] },
        { ...base, choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage, copilot_usage },
      ])
    }
    return new Response("not found", { status: 404 })
  },
})
console.log(`mock copilot on ${port}`)
