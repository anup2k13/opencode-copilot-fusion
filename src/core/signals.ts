/**
 * Capability signals.
 *
 * Copilot Fusion "evaluates each task and uses capability signals for reasoning, code generation,
 * debugging, and tool use". The Copilot API router returns these as `hydra_scores`
 * (`reasoning`, `code_gen`, `debugging`, `tool_use`) on `POST /auto`. When the router is not
 * reachable, this module estimates the same four signals locally from the turn.
 *
 * Routing should depend on what the user is trying to do, not the language they ask in, so the
 * structural features (code, stack traces, paths, diffs, conversation shape, tool activity) carry
 * most of the weight and the keyword features only refine them.
 */

export interface CapabilityScores {
  reasoning: number
  codeGen: number
  debugging: number
  toolUse: number
}

export interface TurnFeatures {
  /** Text of the user message that started the turn. */
  prompt: string
  /** Number of earlier user turns in the conversation. */
  priorTurns: number
  /** Total characters of conversation history before this turn. */
  historyChars: number
  /** Tools available to the agent. */
  toolCount: number
  /** Images attached to the turn. */
  hasImage: boolean
  /** Number of file attachments or @-references. */
  fileRefs: number
}

const clamp = (n: number) => Math.max(0, Math.min(1, n))

function count(re: RegExp, text: string): number {
  return (text.match(re) ?? []).length
}

const REASONING_TERMS =
  /\b(why|design|architect\w*|trade-?offs?|compare|plan|strategy|prove|derive|analy[sz]e|reason|optimi[sz]e|complex\w*|algorithm\w*|concurren\w*|race condition|invariant|migrat\w*|refactor\w*|scal\w*|security|threat model|performance|correctness)\b/gi
const CODEGEN_TERMS =
  /\b(implement\w*|write|create|add|build|generate|scaffold|feature|function|class|endpoint|component|module|api|test(s|ing)?|script|cli|support for|port|convert|rewrite)\b/gi
const DEBUG_TERMS =
  /\b(bug|fix\w*|error\w*|exception|crash\w*|fail\w*|broken|regression|stack ?trace|traceback|segfault|panic|undefined|null pointer|doesn'?t work|not working|flaky|hang\w*|leak\w*|debug\w*|investigat\w*|root cause)\b/gi
const TOOL_TERMS =
  /\b(run|execute|install|deploy|search|find|grep|across (the )?(repo|codebase|files)|all files|every file|multiple files|several files|rename|update (all|every)|open a pr|commit|terminal|shell|command|migrat\w*|repo(sitory)?-wide)\b/gi
const TRIVIAL =
  /^\s*(hi|hello|hey|thanks?( you)?|thx|ok(ay)?|yes|no|sure|cool|great|nice|lgtm|continue|go on|proceed|do it|sounds good)[\s.!?]*$/i

export function scoreTurn(f: TurnFeatures): CapabilityScores {
  const text = f.prompt
  const len = text.length
  const codeBlocks = count(/```/g, text) / 2
  const inlineCode = count(/`[^`\n]+`/g, text)
  const paths = count(/(?:^|[\s(])(?:\.{0,2}\/)?[\w.-]+\/[\w./-]+\.\w{1,6}\b/g, text) + count(/\b[\w-]+\.(?:ts|tsx|js|jsx|py|go|rs|java|kt|cs|cpp|c|h|rb|php|swift|scala|sql|yml|yaml|json|toml|md)\b/g, text)
  const stack = count(/^\s+at\s+\S+.*\(.*:\d+:\d+\)|Traceback \(most recent call last\)|^\s*File ".*", line \d+|\bat [\w$.]+\([\w.]+:\d+\)|panicked at|Exception in thread|Error:\s|\bE\d{3,4}\b|exit code \d+/gm, text)
  const diff = count(/^[+-]{3} |^@@ .* @@/gm, text)
  const lists = count(/^\s*(?:\d+[.)]|[-*•])\s+/gm, text)
  const questions = count(/[?？؟]/g, text)
  const lengthScore = clamp(Math.log10(1 + len) / 4) // ~0.5 at 100 chars, ~0.75 at 1000, 1 at 10k
  const historyScore = clamp(Math.log10(1 + f.historyChars) / 6)
  const trivial = TRIVIAL.test(text) || len < 12

  const reasoningKw = count(REASONING_TERMS, text)
  const codegenKw = count(CODEGEN_TERMS, text)
  const debugKw = count(DEBUG_TERMS, text)
  const toolKw = count(TOOL_TERMS, text)

  let reasoning = 0.15 + 0.35 * lengthScore + 0.06 * Math.min(reasoningKw, 5) + 0.05 * Math.min(lists, 6) + 0.03 * Math.min(questions, 4) + 0.1 * historyScore
  let codeGen = 0.1 + 0.25 * lengthScore + 0.07 * Math.min(codegenKw, 5) + 0.12 * Math.min(codeBlocks, 3) + 0.03 * Math.min(inlineCode, 5) + 0.04 * Math.min(paths, 5)
  let debugging = 0.05 + 0.1 * lengthScore + 0.1 * Math.min(debugKw, 5) + 0.15 * Math.min(stack, 3) + 0.06 * Math.min(diff, 3)
  let toolUse = 0.1 + (f.toolCount > 0 ? 0.15 : 0) + 0.07 * Math.min(toolKw, 5) + 0.05 * Math.min(paths, 6) + 0.05 * Math.min(f.fileRefs, 5) + 0.05 * Math.min(lists, 6)

  if (f.hasImage) reasoning += 0.05
  if (trivial) {
    reasoning *= 0.3
    codeGen *= 0.3
    debugging *= 0.3
    toolUse *= 0.3
  }
  return { reasoning: clamp(reasoning), codeGen: clamp(codeGen), debugging: clamp(debugging), toolUse: clamp(toolUse) }
}

/** One number for how demanding the turn is. Weighted mean, pulled toward the strongest signal. */
export function complexity(s: CapabilityScores): number {
  const weighted = 0.35 * s.reasoning + 0.25 * s.codeGen + 0.25 * s.debugging + 0.15 * s.toolUse
  const peak = Math.max(s.reasoning, s.codeGen, s.debugging, s.toolUse)
  return clamp(0.65 * weighted + 0.35 * peak)
}

/** Normalizes router scores of unknown scale (0..1, 0..5, 0..10, 0..100) to 0..1. */
export function normalizeRouterScores(raw: Record<string, unknown> | undefined): CapabilityScores | undefined {
  if (!raw) return undefined
  const pick = (...keys: string[]) => {
    for (const k of keys) {
      const v = raw[k]
      if (typeof v === "number" && Number.isFinite(v)) return v
    }
    return undefined
  }
  const values = {
    reasoning: pick("reasoning"),
    codeGen: pick("code_gen", "codeGen", "code_generation"),
    debugging: pick("debugging"),
    toolUse: pick("tool_use", "toolUse"),
  }
  const present = Object.values(values).filter((v): v is number => v !== undefined)
  if (present.length === 0) return undefined
  const max = Math.max(...present)
  const scale = max <= 1 ? 1 : max <= 5 ? 5 : max <= 10 ? 10 : 100
  const n = (v: number | undefined) => (v === undefined ? 0.5 : clamp(v / scale))
  return { reasoning: n(values.reasoning), codeGen: n(values.codeGen), debugging: n(values.debugging), toolUse: n(values.toolUse) }
}

/** Distance between two turns' capability vectors, used to detect a large change in complexity. */
export function drift(a: CapabilityScores, b: CapabilityScores): number {
  return Math.max(
    Math.abs(a.reasoning - b.reasoning),
    Math.abs(a.codeGen - b.codeGen),
    Math.abs(a.debugging - b.debugging),
    Math.abs(a.toolUse - b.toolUse),
    Math.abs(complexity(a) - complexity(b)) * 1.5,
  )
}
