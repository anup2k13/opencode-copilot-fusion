/**
 * Review phases: the Cascade judge and the Critique critics.
 *
 * Reviewers run in an isolated, read-only review scope. They never see the agent's tools and
 * receive only the context they need: the task, what the solver did this turn, and its draft.
 * Their output is the structured verdict Copilot's runtime records (`assessment`, `score` out of
 * 5, `feedback`, and an optional `defect` with `target` and `evidence`).
 */
import type { LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider"
import type { Review } from "./events.ts"

const MAX_TASK_CHARS = 8_000
const MAX_HISTORY_CHARS = 6_000
const MAX_ACTIONS_CHARS = 12_000
const MAX_DRAFT_CHARS = 24_000

function truncate(text: string, max: number): string {
  if (text.length <= max) return text
  const head = Math.floor(max * 0.7)
  return `${text.slice(0, head)}\n…[${text.length - max} characters omitted]…\n${text.slice(text.length - (max - head))}`
}

export function messageText(message: LanguageModelV3Message): string {
  if (message.role === "system") return message.content
  const out: string[] = []
  for (const part of message.content) {
    switch (part.type) {
      case "text":
        out.push(part.text)
        break
      case "file":
        out.push(`[attachment: ${part.filename ?? part.mediaType}]`)
        break
      case "tool-call":
        out.push(`→ ${part.toolName}(${truncate(typeof part.input === "string" ? part.input : JSON.stringify(part.input), 600)})`)
        break
      case "tool-result":
        out.push(`← ${part.toolName}: ${truncate(toolOutputText(part.output), 1_200)}`)
        break
      case "reasoning":
        break
    }
  }
  return out.join("\n")
}

function toolOutputText(output: unknown): string {
  if (!output || typeof output !== "object") return String(output ?? "")
  const o = output as { type?: string; value?: unknown }
  if (o.type === "text" || o.type === "error-text") return String(o.value ?? "")
  if (o.type === "json" || o.type === "error-json") return JSON.stringify(o.value)
  if (o.type === "content" && Array.isArray(o.value)) return o.value.map((v: { type?: string; text?: string }) => (v.type === "text" ? v.text : `[${v.type}]`)).join("\n")
  if (o.type === "execution-denied") return "[denied]"
  return JSON.stringify(output)
}

export function lastUserIndex(prompt: LanguageModelV3Prompt): number {
  for (let i = prompt.length - 1; i >= 0; i--) if (prompt[i]!.role === "user") return i
  return -1
}

export interface ReviewContext {
  task: string
  history: string
  actions: string
  draft: string
}

/** Collects the context a reviewer needs from the root conversation. */
export function reviewContext(prompt: LanguageModelV3Prompt, draft: string): ReviewContext {
  const u = lastUserIndex(prompt)
  const task = u >= 0 ? messageText(prompt[u]!) : ""
  const earlier = prompt
    .slice(0, Math.max(0, u))
    .filter((m) => m.role !== "system")
    .map((m) => `${m.role}: ${messageText(m)}`)
  const history = truncate(earlier.slice(-8).join("\n\n"), MAX_HISTORY_CHARS)
  const actions = truncate(
    prompt
      .slice(u + 1)
      .map((m) => messageText(m))
      .filter(Boolean)
      .join("\n"),
    MAX_ACTIONS_CHARS,
  )
  return { task: truncate(task, MAX_TASK_CHARS), history, actions, draft: truncate(draft, MAX_DRAFT_CHARS) }
}

const VERDICT_FORMAT = `Reply with one JSON object and nothing else:
{"assessment": "approve" | "revise", "score": <integer 1-5>, "feedback": "<what is wrong or missing, and how to fix it; empty when approving>", "defect": {"target": "<file, function, claim or step at fault>", "evidence": "<why it is wrong>"} | null}`

function contextBlock(ctx: ReviewContext): string {
  return [
    ctx.history ? `<earlier_conversation>\n${ctx.history}\n</earlier_conversation>` : "",
    `<task>\n${ctx.task}\n</task>`,
    ctx.actions ? `<actions_this_turn>\n${ctx.actions}\n</actions_this_turn>` : "",
    `<draft_response>\n${ctx.draft}\n</draft_response>`,
  ]
    .filter(Boolean)
    .join("\n\n")
}

export function judgePrompt(ctx: ReviewContext): LanguageModelV3Prompt {
  return [
    {
      role: "system",
      content: `You are the review pass of a multi-model coding workflow. A solver model worked on the user's task (its tool calls and their results are listed) and wrote the draft response below. Decide whether the draft can be shown to the user as it is, or whether a stronger model must take over and fix it.

Approve when the work is correct and complete for what was asked. Ask for revision only for concrete, material defects: wrong or unverified claims, bugs in the changes, missed requirements, an unfinished task, or unsafe actions. Style preferences are not defects. Do not solve the task yourself.

Score: 5 = correct and complete, 4 = minor gaps that do not need another pass, 3 = noticeable gaps, 2 = significant errors, 1 = wrong or unusable.

${VERDICT_FORMAT}`,
    },
    { role: "user", content: [{ type: "text", text: contextBlock(ctx) }] },
  ]
}

export function criticPrompt(ctx: ReviewContext, index: number, total: number): LanguageModelV3Prompt {
  return [
    {
      role: "system",
      content: `You are critic ${index} of ${total} in a multi-model coding workflow. Other critics review the same draft independently. A solver model worked on the user's task (its tool calls and their results are listed) and wrote the draft response below. Critique it so the solver can revise it.

Check correctness, completeness against the task, edge cases, verification of claims, and the quality of any code changes. Be specific and actionable: name the file, function, claim or step and say what to change. Do not rewrite the whole response and do not solve the task yourself. If the draft is already correct and complete, approve it with empty feedback.

${VERDICT_FORMAT}`,
    },
    { role: "user", content: [{ type: "text", text: contextBlock(ctx) }] },
  ]
}

/** Parses a reviewer's reply. Lenient: accepts fenced JSON, prose around it, or plain-text verdicts. */
export function parseReview(text: string): Review {
  const trimmed = text.trim()
  const candidates: string[] = []
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/)
  if (fenced) candidates.push(fenced[1]!)
  const start = trimmed.indexOf("{")
  const end = trimmed.lastIndexOf("}")
  if (start >= 0 && end > start) candidates.push(trimmed.slice(start, end + 1))
  candidates.push(trimmed)
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate) as Record<string, unknown>
      if (!parsed || typeof parsed !== "object") continue
      const raw = String(parsed.assessment ?? parsed.verdict ?? "").toLowerCase()
      const score = typeof parsed.score === "number" ? Math.max(1, Math.min(5, Math.round(parsed.score))) : undefined
      const assessment: Review["assessment"] =
        raw.startsWith("approve") || raw === "accept" || raw === "pass" ? "approve" : raw ? "revise" : score !== undefined && score >= 4 ? "approve" : "revise"
      const feedback = typeof parsed.feedback === "string" ? parsed.feedback : typeof parsed.rationale === "string" ? parsed.rationale : undefined
      const d = parsed.defect as Record<string, unknown> | null | undefined
      const defect = d && typeof d === "object" ? { target: typeof d.target === "string" ? d.target : undefined, evidence: typeof d.evidence === "string" ? d.evidence : undefined } : undefined
      return { assessment, score, feedback: feedback || undefined, defect: defect && (defect.target || defect.evidence) ? defect : undefined }
    } catch {
      // try the next candidate
    }
  }
  const approve = /\b(approve[ds]?|lgtm|looks good|no (material )?issues)\b/i.test(trimmed) && !/\b(revise|reject|changes requested)\b/i.test(trimmed)
  return { assessment: approve ? "approve" : "revise", feedback: approve ? undefined : truncate(trimmed, 4_000) }
}

/** A judge accepts the draft when it approves with a passing score. */
export function judgeAccepts(review: Review, threshold = 4): boolean {
  return review.assessment === "approve" && (review.score === undefined || review.score >= threshold)
}

function reviewXml(review: Review): string {
  const lines = [`assessment: ${review.assessment}`]
  if (review.score !== undefined) lines.push(`score: ${review.score}/5`)
  if (review.feedback) lines.push(`feedback: ${review.feedback}`)
  if (review.defect?.target || review.defect?.evidence) lines.push(`issue: ${[review.defect.target, review.defect.evidence].filter(Boolean).join(" — ")}`)
  return lines.join("\n")
}

/** The note a Cascade repair pass receives after the judge rejected the draft. */
export function repairInstruction(review: Review): string {
  return `[Copilot Fusion review] A reviewer checked the response above and requested changes.

<review>
${reviewXml(review)}
</review>

Take over the task from here. Fix the issues the review found, verify your changes, make any further changes the task needs, and then give your complete final response to the original request. Do not mention the review.`
}

/** The note a Critique revision pass receives with the critics' combined feedback. */
export function revisionInstruction(reviews: readonly Review[]): string {
  const blocks = reviews.map((r, i) => `<critique reviewer="${i + 1}">\n${reviewXml(r)}\n</critique>`).join("\n\n")
  return `[Copilot Fusion review] Independent reviewers critiqued your response above.

${blocks}

Revise your work: address the feedback that is correct (ignore feedback that is wrong), apply any changes needed, and then give your complete final response to the original request. Do not mention the critique.`
}
