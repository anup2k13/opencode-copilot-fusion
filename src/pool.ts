/**
 * Builds Fusion's model pool from the account's Copilot model list and the user's choices.
 */
import { fromStatic, modelKey, staticEntryFor, staticPool, type PoolModel } from "./core/catalog.ts"
import type { ModelChoice } from "./core/router.ts"
import { toPoolModel, type CapiModel } from "./copilot/client.ts"
import type { ParsedOptions } from "./options.ts"

function find(pool: PoolModel[], id: string): PoolModel | undefined {
  const k = modelKey(id)
  return pool.find((m) => modelKey(m.id) === k || modelKey(m.name) === k)
}

/** A model the user named that the account list lacks: use the catalog entry, or a bare guess. */
function ensure(pool: PoolModel[], choice: ModelChoice, listed: boolean): PoolModel | undefined {
  const existing = find(pool, choice.model)
  if (existing) return existing
  // Only invent entries when /models was unreachable; otherwise the account cannot use the model.
  if (listed) return undefined
  const entry = staticEntryFor(choice.model)
  if (!entry) return undefined
  const model = fromStatic(entry)
  pool.push(model)
  return model
}

export function buildPool(capi: CapiModel[] | undefined, opts: ParsedOptions): PoolModel[] {
  const listed = !!capi?.length
  const pool: PoolModel[] = listed ? capi!.map(toPoolModel).filter((m): m is PoolModel => !!m) : staticPool()

  if (opts.allowlist?.length) {
    // An allowlist is the whole pool: Fusion routes only between these models.
    for (const m of pool) if (!m.lts) m.inFusionPool = false
    for (const choice of opts.allowlist) {
      const m = ensure(pool, choice, listed)
      if (!m) continue
      m.inFusionPool = true
      m.userSelected = true
      if (choice.effort) m.effort = choice.effort
    }
  }
  for (const choice of opts.include) {
    const m = ensure(pool, choice, listed)
    if (!m) continue
    m.inFusionPool = true
    m.userSelected = true
    if (choice.effort) m.effort = choice.effort
  }
  for (const key of opts.exclude) {
    const m = find(pool, key)
    if (m) m.inFusionPool = false
  }
  // Models of choice (anchors, preferences, pins) are always usable for their roles.
  const chosen = [...opts.anchors, ...opts.settings.prefer, ...Object.values(opts.settings.pins).flatMap((p) => [p?.primary, p?.judge, p?.repair, p?.fallback, ...(p?.critics ?? [])])]
  for (const choice of chosen) {
    if (!choice) continue
    const m = ensure(pool, choice, listed)
    if (m) {
      m.inFusionPool = true
      m.userSelected = true
    }
  }
  if (opts.local) {
    for (const id of opts.local.models) {
      if (find(pool, id)) continue
      const known = staticEntryFor(id)
      pool.push({
        id,
        name: known?.name ?? id,
        family: "local",
        class: "efficient",
        strength: known?.strength ?? 0.35,
        context: 32_000,
        output: 8_000,
        vision: false,
        tools: true,
        reasoningEfforts: [],
        endpoints: ["chat"],
        inFusionPool: true,
        local: true,
        baseURL: opts.local.baseURL,
      })
    }
  }
  return pool
}

/** Fusion has no context window of its own: report the smallest among the models it uses. */
export function conservativeLimits(pool: readonly PoolModel[]): { context: number; output: number } {
  const used = pool.filter((m) => m.inFusionPool && !m.local)
  if (!used.length) return { context: 128_000, output: 16_000 }
  return { context: Math.min(...used.map((m) => m.context)), output: Math.min(...used.map((m) => m.output)) }
}
