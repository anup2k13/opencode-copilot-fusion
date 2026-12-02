/**
 * Real-time model health. Fusion "considers real-time system health and availability when
 * choosing models": a model that keeps failing is left out of routing for a while.
 */
export class ModelHealth {
  private readonly failures = new Map<string, { count: number; until: number }>()

  constructor(
    private readonly now: () => number = Date.now,
    private readonly baseCooldownMs = 30_000,
    private readonly maxCooldownMs = 10 * 60_000,
  ) {}

  healthy(modelId: string): boolean {
    const f = this.failures.get(modelId)
    return !f || f.until <= this.now()
  }

  fail(modelId: string, status?: number): void {
    const prev = this.failures.get(modelId)
    const count = (prev?.count ?? 0) + 1
    // Rate limits and outages cool down at once; other errors after a repeat.
    const immediate = status === 429 || (status !== undefined && status >= 500)
    const cooldown = immediate || count >= 2 ? Math.min(this.maxCooldownMs, this.baseCooldownMs * 2 ** (count - 1)) : 0
    this.failures.set(modelId, { count, until: this.now() + cooldown })
  }

  succeed(modelId: string): void {
    this.failures.delete(modelId)
  }

  snapshot(): Record<string, { count: number; until: number }> {
    return Object.fromEntries(this.failures)
  }
}
