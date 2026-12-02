/**
 * Fusion workflow events and how they read to the user.
 *
 * Event names and payloads follow the Copilot runtime's experimental HydraFusion events
 * (`session.fusion_route_started`, `session.fusion_resolved`, `assistant.fusion_phase_started`,
 * `assistant.fusion_phase_activity`, `assistant.fusion_phase_completed`,
 * `assistant.fusion_phase_failed`, `session.fusion_route_failed`, `session.fusion_completed`).
 * The labels match the ones VS Code shows ("Main pass", "Review pass", "Critique pass", …).
 */
import type { FusionPattern, FusionPhaseKind, FusionPlan, FusionScope } from "./router.ts"
import { PATTERN_LABEL } from "./router.ts"

export interface PhaseUsage {
  requestCount: number
  inputTokens: number
  outputTokens: number
  cachedTokens: number
  cacheWriteTokens: number
  reasoningTokens: number
  /** Estimated USD at the model's standard rate, before discounts. */
  cost: number
}

export const emptyUsage = (): PhaseUsage => ({ requestCount: 0, inputTokens: 0, outputTokens: 0, cachedTokens: 0, cacheWriteTokens: 0, reasoningTokens: 0, cost: 0 })

export function addUsage(into: PhaseUsage, from: PhaseUsage): PhaseUsage {
  into.requestCount += from.requestCount
  into.inputTokens += from.inputTokens
  into.outputTokens += from.outputTokens
  into.cachedTokens += from.cachedTokens
  into.cacheWriteTokens += from.cacheWriteTokens
  into.reasoningTokens += from.reasoningTokens
  into.cost += from.cost
  return into
}

interface PhaseBase {
  fusionId: string
  phaseId: string
  phaseKind: FusionPhaseKind
  role: string
  conversationScope: FusionScope
  model: string
  pattern: FusionPattern
  reasoningEffort?: string
}

export type FusionEvent =
  | { type: "session.fusion_route_started"; data: { attemptId: string; policy: string; syntheticModel: string; turnKind: "user" | "compaction" } }
  | { type: "session.fusion_resolved"; data: FusionPlan }
  | { type: "session.fusion_route_failed"; data: { attemptId: string; fusionId?: string; policy: string; syntheticModel: string; reason: string; errorMessage?: string; fallbackModel: string; routingLatencyMs?: number } }
  | { type: "assistant.fusion_phase_started"; data: PhaseBase }
  | { type: "assistant.fusion_phase_activity"; data: Omit<PhaseBase, "model" | "reasoningEffort"> & { activity: "model_output" | "tool_started" | "tool_completed" } }
  | {
      type: "assistant.fusion_phase_completed"
      data: PhaseBase & { status: "succeeded" | "failed" | "cancelled"; content: string; verdict: "accept" | "reject" | null; durationMs: number; usage: PhaseUsage; readOnly?: boolean }
    }
  | { type: "assistant.fusion_phase_failed"; data: PhaseBase & { status: "failed" | "cancelled"; reason: string; errorMessage?: string; durationMs: number; usage: PhaseUsage; degradedToPhaseId?: string } }
  | {
      type: "session.fusion_completed"
      data: {
        fusionId: string
        commitId: string
        turnId: string
        syntheticModel: string
        pattern: FusionPattern
        outcome: "completed" | "degraded" | "failed" | "cancelled"
        degradedReason: string | null
        reviewSkippedReason?: "user_halted" | "awaiting_background_work" | "selection_changed" | "read_only_first_pass"
        finalSourcePhaseId: string | null
        finalSourceModel: string | null
        followUpModel: string
        phaseCount: number
        durationMs: number
        usage: PhaseUsage
      }
    }

export function phaseLabel(kind: FusionPhaseKind, pattern: FusionPattern | undefined): string {
  switch (kind) {
    case "primary":
      return "Main pass"
    case "judge":
      return "Review pass"
    case "repair":
      return "Fix-up pass"
    case "draft":
      return pattern === "critique" ? "First pass" : "Main pass"
    case "critic":
      return "Critique pass"
    case "revision":
      return "Revision pass"
    case "follow_up":
      return "Follow-up pass"
  }
}

export function patternLabel(pattern: FusionPattern): string {
  return PATTERN_LABEL[pattern]
}

export function formatDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`
  const s = ms / 1000
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)}s`
  const m = Math.floor(s / 60)
  return `${m}m ${Math.round(s - m * 60)}s`
}

export interface Review {
  assessment: "approve" | "revise"
  score?: number
  feedback?: string
  defect?: { target?: string; evidence?: string }
}

/** Renders a judge or critic verdict the way VS Code does: Approved / Changes requested, Score: n/5, feedback, Issue. */
export function formatReview(review: Review): string {
  const lines: string[] = [review.assessment === "approve" ? "Approved" : "Changes requested"]
  if (typeof review.score === "number") lines.push(`Score: ${review.score}/5`)
  if (review.feedback) lines.push(review.feedback)
  const issue = [review.defect?.target, review.defect?.evidence].filter(Boolean).join(" — ")
  if (issue) lines.push(`Issue: ${issue}`)
  return lines.join("\n")
}

export type NameOf = (id: string | undefined) => string

/** The progress line a Fusion event adds to the response, or undefined when it adds none. */
export function progressLine(event: FusionEvent, name: NameOf): string | undefined {
  switch (event.type) {
    case "session.fusion_route_started":
      return "Choosing a Copilot Fusion workflow..."
    case "session.fusion_resolved": {
      const p = event.data
      const parts: string[] = []
      if (p.pattern === "single") parts.push(name(p.primaryModel))
      if (p.pattern === "cascade") parts.push(`Main pass: ${name(p.primaryModel)}`, `Review pass: ${name(p.judgeModel)}`, `Fix-up pass if needed: ${name(p.repairModel)}`)
      if (p.pattern === "critique")
        parts.push(`First pass: ${name(p.primaryModel)}`, `Critique pass: ${p.critics!.map((c) => name(c.model)).join(", ")}`, `Revision pass: ${name(p.primaryModel)}`)
      return `Selected ${patternLabel(p.pattern)} workflow · ${parts.join(" · ")}`
    }
    case "session.fusion_route_failed":
      return `Copilot Fusion routing failed; continuing with ${name(event.data.fallbackModel)}`
    case "assistant.fusion_phase_started": {
      const d = event.data
      const effort = d.reasoningEffort ? ` (${d.reasoningEffort} effort)` : ""
      return `${phaseLabel(d.phaseKind, d.pattern)} running · ${name(d.model)}${effort}`
    }
    case "assistant.fusion_phase_activity":
      return undefined
    case "assistant.fusion_phase_completed": {
      const d = event.data
      const label = phaseLabel(d.phaseKind, d.pattern)
      const lines = [`${label} ${d.status === "succeeded" ? "completed" : d.status} · ${name(d.model)} · Duration: ${formatDuration(d.durationMs)}`]
      if (d.verdict === "accept") lines.push("Review accepted the result.")
      if (d.verdict === "reject") lines.push("Review requested changes.")
      return lines.join("\n")
    }
    case "assistant.fusion_phase_failed": {
      const d = event.data
      const lines = [`${phaseLabel(d.phaseKind, d.pattern)} ${d.status} · ${name(d.model)}${d.errorMessage ? ` (${d.errorMessage})` : ""}`]
      if (d.degradedToPhaseId) lines.push("Continuing with a fallback phase...")
      return lines.join("\n")
    }
    case "session.fusion_completed": {
      const d = event.data
      if (d.outcome === "degraded") return "Copilot Fusion workflow completed with a fallback"
      if (d.outcome !== "completed") return `Copilot Fusion workflow ended: ${d.outcome}`
      return undefined
    }
  }
}
