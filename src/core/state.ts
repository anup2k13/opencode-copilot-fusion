/**
 * Per-session Fusion state: the sticky root model, the capability vector the route was anchored
 * on, a pinned model of choice, and a record of recent turns for the status command.
 */
import type { AiCreditsStatus, FusionOutcome, PhaseUsage, ReviewSkippedReason } from "./events.ts"
import type { FollowUpAction, FusionPattern } from "./router.ts"
import type { CapabilityScores } from "./signals.ts"
import type { FusionTier } from "./tiers.ts"

export interface ModelUse {
  model: string
  name: string
  phase: string
  verdict?: "accept" | "reject"
  usage: PhaseUsage
  /** How the model was chosen: copilot (router), fusion (local policy), preferred, pinned, sticky, fallback. */
  selection: string
  /** The call carried a Copilot router session token (the route Auto/Fusion discounts apply to). */
  routed: boolean
}

export interface TurnRecord {
  fusionId: string
  at: number
  tier: FusionTier
  pattern: FusionPattern | "follow_up"
  ruleId?: string
  outcome: FusionOutcome
  reviewSkippedReason?: ReviewSkippedReason
  models: ModelUse[]
  durationMs: number
  usage: PhaseUsage
  /**
   * What the turn cost in USD: Copilot's reported charge for the calls that reported one, and for
   * the rest the standard-rate estimate less the Fusion promotion on routed calls.
   */
  discountedCost: number
  /** Promotion applied to routed calls without a reported charge (0-1). */
  promoDiscount?: number
  /** Whether Copilot reported the charge of every call. Absent on turns recorded before charges were captured. */
  aiCreditsStatus?: AiCreditsStatus
}

export interface SessionState {
  sessionID: string
  tier?: FusionTier
  /** Model that produced the last final response; follow-up turns stay on it to keep the cache warm. */
  followUpModel?: string
  followUpEffort?: string
  /** Router recommendation for the next user turn. */
  nextUserTurn?: FollowUpAction
  /** Router recommendation for the next compaction turn. */
  nextCompactionTurn?: FollowUpAction
  anchorScores?: CapabilityScores
  /** Set after compaction, a natural cache boundary: the next turn routes again. */
  rerouteNext?: boolean
  turnsSinceAnchor: number
  /** Model of choice for this session, set with `/fusion pin`. */
  pin?: string
  history: TurnRecord[]
}

export interface StateStorage {
  get(key: string): Promise<unknown>
  set(key: string, value: unknown): Promise<void>
}

const MAX_SESSIONS = 200
const MAX_HISTORY = 20

export class SessionStore {
  private readonly sessions = new Map<string, SessionState>()

  constructor(private readonly storage?: StateStorage) {}

  private key(sessionID: string) {
    return `session/${sessionID}`
  }

  async get(sessionID: string): Promise<SessionState> {
    let s = this.sessions.get(sessionID)
    if (s) return s
    const saved = (await this.storage?.get(this.key(sessionID)).catch(() => undefined)) as SessionState | undefined
    s = saved && typeof saved === "object" && saved.sessionID === sessionID ? { ...saved, history: saved.history ?? [] } : { sessionID, turnsSinceAnchor: 0, history: [] }
    this.remember(s)
    return s
  }

  peek(sessionID: string): SessionState | undefined {
    return this.sessions.get(sessionID)
  }

  async save(state: SessionState): Promise<void> {
    if (state.history.length > MAX_HISTORY) state.history.splice(0, state.history.length - MAX_HISTORY)
    this.remember(state)
    await this.storage?.set(this.key(state.sessionID), state as unknown).catch(() => undefined)
  }

  private remember(state: SessionState) {
    this.sessions.delete(state.sessionID)
    this.sessions.set(state.sessionID, state)
    while (this.sessions.size > MAX_SESSIONS) {
      const oldest = this.sessions.keys().next().value
      if (oldest === undefined) break
      this.sessions.delete(oldest)
    }
  }
}
