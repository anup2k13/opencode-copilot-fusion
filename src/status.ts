/**
 * `/fusion` command: status, models used, pool, and a per-session model of choice.
 */
import { classRank, type PoolModel } from "./core/catalog.ts"
import { aiCreditsStatus, chargedUsd, formatDuration, nanoAiuToCredits, type PhaseUsage } from "./core/events.ts"
import type { FusionSettings } from "./core/fusion-model.ts"
import { findModel, parseChoice } from "./core/router.ts"
import type { SessionStore, TurnRecord } from "./core/state.ts"
import { fusionModelName, fusionPromoDiscount, fusionTierLabel, promoFor, type AutoTierMetadata, type CopilotPlan } from "./core/tiers.ts"

const usd = (n: number) => (n === 0 ? "$0" : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(3)}`)
const tok = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n))
const credits = (nanoAiu: number) => {
  const c = nanoAiuToCredits(nanoAiu)
  return `${c === 0 ? "0" : c < 0.01 ? c.toFixed(4) : c.toFixed(2)} AI credits`
}

/** A model's cost: Copilot's reported charge when every call reported one, else marked as an estimate. */
function costCell(u: PhaseUsage, discount: number): string {
  const status = aiCreditsStatus(u)
  if (status === "complete" && u.requestCount > 0) return `${usd(chargedUsd(u))} (${credits(u.nanoAiu)})`
  return `~${usd(chargedUsd(u, discount))}${status === "partial" ? " (partly reported)" : ""}`
}

function totalLine(t: TurnRecord): string {
  const tokens = `${tok(t.usage.inputTokens)} in (${tok(t.usage.cachedTokens)} cached) · ${tok(t.usage.outputTokens)} out`
  switch (t.aiCreditsStatus ?? "unavailable") {
    case "complete":
      return `Total: ${tokens} · charged ${credits(t.usage.nanoAiu)} (${usd(t.discountedCost)}), as reported by Copilot · ${usd(t.usage.cost)} at standard token rates`
    case "partial":
      return `Total: ${tokens} · ${usd(t.discountedCost)}: ${credits(t.usage.nanoAiu)} reported by Copilot for ${t.usage.billedRequests} of ${t.usage.requestCount} calls, the rest estimated`
    default:
      return `Total: ${tokens} · Copilot reported no charge; est. ${usd(t.usage.cost)} at standard rates, ${usd(t.discountedCost)} after the Fusion promotion on routed calls`
  }
}

function turnBlock(t: TurnRecord, i: number): string {
  const lines = [`**${i}. ${fusionModelName(t.tier)} · ${t.pattern === "follow_up" ? "Follow-up" : t.pattern[0]!.toUpperCase() + t.pattern.slice(1)}** · ${t.outcome} · ${formatDuration(t.durationMs)}${t.ruleId ? ` · rule \`${t.ruleId}\`` : ""}${t.reviewSkippedReason ? ` · review skipped (${t.reviewSkippedReason.replaceAll("_", " ")})` : ""}`]
  lines.push("", "| Model | Pass | Verdict | Billing | In | Out | Cost |", "|---|---|---|---|---|---|---|")
  for (const m of t.models) {
    lines.push(
      `| ${m.name} | ${m.phase} | ${m.verdict === "accept" ? "accepted" : m.verdict === "reject" ? "changes requested" : ""} | ${m.routed ? "Copilot-routed" : "standard rate"} (${m.selection}) | ${tok(m.usage.inputTokens)} | ${tok(m.usage.outputTokens)} | ${costCell(m.usage, m.routed ? (t.promoDiscount ?? 0) : 0)} |`,
    )
  }
  lines.push("", totalLine(t))
  if (t.aiCreditsStatus !== "complete") lines.push("", "_~ marks an estimate from published token prices; Copilot's own charge is on your GitHub billing page._")
  return lines.join("\n")
}

export interface CommandContext {
  sessionID: string
  args: string
  pool: readonly PoolModel[]
  modelId: string
  sessions: SessionStore
  settings: FusionSettings
  plan: CopilotPlan
  /** Server-advertised routing preferences, for the promotion that applies. */
  autoTiers?: AutoTierMetadata
}

export const HELP = `**/fusion** — Copilot Fusion
- \`/fusion\` or \`/fusion status\`: models used by the last turns of this session
- \`/fusion models\`: the models Fusion can route to
- \`/fusion pin <model>[#effort]\`: run this session's main pass on a model of choice (e.g. \`/fusion pin gpt-6.2-sol#high\`)
- \`/fusion unpin\`: let Fusion choose again`

export async function runCommand(c: CommandContext): Promise<string> {
  const [verb = "status", ...rest] = c.args.split(/\s+/).filter(Boolean)
  const state = await c.sessions.get(c.sessionID)
  switch (verb.toLowerCase()) {
    case "help":
      return HELP
    case "pin": {
      const choice = rest[0] ? parseChoice(rest[0]) : undefined
      const model = findModel(c.pool, choice?.model)
      if (!choice || !model) return `Unknown model \`${rest[0] ?? ""}\`. Run \`/fusion models\` to see the models available.`
      state.pin = choice.effort ? `${model.id}#${choice.effort}` : model.id
      state.rerouteNext = true
      await c.sessions.save(state)
      const billing =
        c.settings.billing === "discount"
          ? `Billing mode is "discount": ${model.name} runs when Copilot's router covers it; otherwise the router's pick runs to keep the discount, and the footer says so.`
          : `Billing mode is "choice": ${model.name} always runs; calls the router did not pick are billed at the standard rate.`
      return `This session's main pass is pinned to **${model.name}**${choice.effort ? ` at ${choice.effort} effort` : ""}. Fusion still chooses the workflow and the reviewers.\n\n${billing}`
    }
    case "unpin":
      state.pin = undefined
      state.rerouteNext = true
      await c.sessions.save(state)
      return "Fusion chooses the main model again."
    case "models": {
      const rows = [...c.pool]
        .filter((m) => m.inFusionPool || m.lts)
        .sort((a, b) => classRank(b.class) - classRank(a.class) || b.strength - a.strength)
        .map((m) => `| ${m.name} | \`${m.id}\` | ${m.class} | ${m.family} | ${m.price ? `$${m.price.input}/$${m.price.output}` : "?"} | ${m.lts ? "fallback only" : m.local ? "local (Standard only)" : m.autoDiscount !== undefined ? "Copilot Fusion pool" : "your choice"}${m.effort ? `, ${m.effort} effort` : ""} |`)
      return ["| Model | ID | Class | Family | $/1M in/out | Pool |", "|---|---|---|---|---|---|", ...rows].join("\n")
    }
    default: {
      const anchor = c.settings.anchors[c.modelId]
      const promo = promoFor(state.tier ?? c.settings.defaultTier, c.autoTiers)
      const discount = fusionPromoDiscount(c.plan, Date.now(), promo)
      const head = [
        `**Copilot Fusion** · billing: ${c.settings.billing} · plan: ${c.plan}${discount ? ` (Fusion promotion: ${Math.round(discount * 100)}% off routed calls${promo?.message ? `: ${promo.message}` : ""})` : ""}`,
        anchor ? `Main pass model of choice for this picker entry: **${findModel(c.pool, anchor.model)?.name ?? anchor.model}**${anchor.effort ? ` (${anchor.effort})` : ""}` : "",
        state.pin ? `Pinned for this session: **${state.pin}**` : "",
        state.followUpModel ? `Conversation model (kept for cache): ${findModel(c.pool, state.followUpModel)?.name ?? state.followUpModel}${state.tier ? ` · last effort level: ${fusionTierLabel[state.tier]}` : ""}` : "",
      ].filter(Boolean)
      const turns = state.history.slice(-5)
      if (!turns.length) return [...head, "", "No Fusion turns in this session yet.", "", HELP].join("\n")
      return [...head, "", ...turns.map((t, i) => turnBlock(t, state.history.length - turns.length + i + 1)).join("\n\n").split("\n")].join("\n")
    }
  }
}
