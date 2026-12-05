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
  /** Copilot's charge, in nano-AIU (`copilot_usage.total_nano_aiu`), summed over the calls that reported one. */
  nanoAiu: number
  /** Calls that reported a charge. */
  billedRequests: number
  /** Estimated standard-rate USD of the calls that reported no charge. */
  unbilledCost: number
}

export const emptyUsage = (): PhaseUsage => ({
  requestCount: 0,
  inputTokens: 0,
  outputTokens: 0,
  cachedTokens: 0,
  cacheWriteTokens: 0,
  reasoningTokens: 0,
  cost: 0,
  nanoAiu: 0,
  billedRequests: 0,
  unbilledCost: 0,
})

export function addUsage(into: PhaseUsage, from: PhaseUsage): PhaseUsage {
  into.requestCount += from.requestCount
  into.inputTokens += from.inputTokens
  into.outputTokens += from.outputTokens
  into.cachedTokens += from.cachedTokens
  into.cacheWriteTokens += from.cacheWriteTokens
  into.reasoningTokens += from.reasoningTokens
  into.cost += from.cost
  into.nanoAiu += from.nanoAiu
  into.billedRequests += from.billedRequests
  into.unbilledCost += from.unbilledCost
  return into
}

/**
 * Copilot bills in AI credits: an AI credit costs $0.01, and calls report their charge in nano-AIU,
 * billionths of a credit. Copilot clients show that charge and do not price tokens themselves.
 */
export const NANO_AIU_PER_CREDIT = 1_000_000_000
export const USD_PER_CREDIT = 0.01
export const nanoAiuToCredits = (nanoAiu: number) => nanoAiu / NANO_AIU_PER_CREDIT
export const nanoAiuToUsd = (nanoAiu: number) => nanoAiuToCredits(nanoAiu) * USD_PER_CREDIT

/** Whether Copilot reported the charge of every call (`complete`), some (`partial`) or none (`unavailable`). */
export type AiCreditsStatus = "complete" | "partial" | "unavailable"

export function aiCreditsStatus(u: Pick<PhaseUsage, "requestCount"> & Partial<Pick<PhaseUsage, "billedRequests">>): AiCreditsStatus {
  const billed = u.billedRequests ?? 0
  if (billed === 0) return u.requestCount === 0 ? "complete" : "unavailable"
  return billed >= u.requestCount ? "complete" : "partial"
}

/**
 * What calls cost in USD: Copilot's charge where it reported one, and the standard-rate estimate,
 * less `discount`, for the rest. Usage recorded before charges were captured counts as unbilled.
 */
export function chargedUsd(u: Pick<PhaseUsage, "cost"> & Partial<Pick<PhaseUsage, "nanoAiu" | "unbilledCost">>, discount = 0): number {
  const nano = u.nanoAiu ?? 0
  const unbilled = u.unbilledCost ?? (nano ? 0 : u.cost)
  return nanoAiuToUsd(nano) + unbilled * (1 - discount)
}

/** Why a committed first pass was not reviewed. */
export type ReviewSkippedReason = "user_halted" | "awaiting_background_work" | "selection_changed" | "read_only_first_pass"

export type FusionOutcome = "completed" | "degraded" | "failed" | "cancelled"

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
  | {
      type: "assistant.fusion_phase_activity"
      data: Omit<PhaseBase, "model" | "reasoningEffort"> & {
        activity: "model_output" | "tool_started" | "tool_completed"
        /** Opaque hash for matching tool_started and tool_completed; not the tool call ID. */
        toolCallId?: string
        /** Cumulative response bytes of the model call; never its text. */
        totalResponseSizeBytes?: number
      }
    }
  | {
      type: "assistant.fusion_phase_completed"
      data: PhaseBase & {
        status: "succeeded" | "failed" | "cancelled"
        /** The phase's textual output: the draft, the final answer, or the reviewer's reply. */
        content: string
        /** Judge or critic verdict; null for solver phases. */
        verdict: "accept" | "reject" | null
        durationMs: number
        usage: PhaseUsage
        /** First passes only: every tool the phase called was read-only. */
        readOnly?: boolean
        /** First passes only: the phase ended with background work outstanding. */
        endedWithBackgroundWork?: boolean
      }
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
        /** Phase-free Single: completed, failed or cancelled. Staged patterns: completed or degraded only. */
        outcome: FusionOutcome
        degradedReason: string | null
        reviewSkippedReason?: ReviewSkippedReason
        awaitingBackgroundWork?: boolean
        finalSourcePhaseId: string | null
        finalSourceModel: string | null
        followUpModel: string
        phaseCount: number
        durationMs: number
        inputTokens: number
        outputTokens: number
        cachedTokens: number
        cacheWriteTokens: number
        requestCount: number
        /** Phase-free Single only: the effort it ran at. */
        reasoningEffort?: string
        /** Failed phase-free Single only, which has no phase failure record. */
        failureReason?: string
        errorMessage?: string
        /** Copilot's reported charge for the turn's calls, in nano-AIU. */
        totalNanoAiu: number
        /** Whether every call reported its charge; zero is not a claim of free usage unless `complete`. */
        aiCreditsStatus: AiCreditsStatus
        /** The same totals with the standard-rate cost estimate (this plugin's addition). */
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
      return event.data.fallbackModel && event.data.fallbackModel !== "none"
        ? `Copilot Fusion routing failed; continuing with ${name(event.data.fallbackModel)}`
        : `Copilot Fusion routing failed${event.data.errorMessage ? ` (${event.data.errorMessage})` : ""}`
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
      // Critics' verdicts read in their own review line; the judge's decides the workflow.
      if (d.phaseKind === "judge" && d.verdict === "accept") lines.push("Review accepted the result.")
      if (d.phaseKind === "judge" && d.verdict === "reject") lines.push("Review requested changes.")
      return lines.join("\n")
    }
    case "assistant.fusion_phase_failed": {
      const d = event.data
      const lines = [`${phaseLabel(d.phaseKind, d.pattern)} ${d.status === "cancelled" ? "cancelled" : "failed"} · ${name(d.model)}${d.errorMessage ? ` (${d.errorMessage})` : ""}`]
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
