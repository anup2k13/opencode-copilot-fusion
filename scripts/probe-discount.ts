#!/usr/bin/env bun
/**
 * Read-only probe: can a client choose its model AND keep the Auto/Fusion discount?
 *
 * Makes no chat or completion requests, so it bills nothing. It calls:
 *   GET  /models            which models carry billing.auto_discount (Auto/Fusion pool) and promos
 *   GET  /meta              server-advertised Auto/Fusion tiers (`auto`) and promotions
 *                           (`service_messages`), with the API version the Copilot CLI sends
 *   POST /auto              per tier (balance, hydrafusion, hydrafusion-max): selected model,
 *                           discounted_costs (which models the minted session token discounts)
 *   POST /models/session    legacy Auto token: available_models + discounted_costs, with and
 *                           without a model hint
 *
 * Usage:
 *   COPILOT_GITHUB_TOKEN=<token> bun scripts/probe-discount.ts [model ...]
 * Token: a fine-grained personal access token with the "Copilot Requests" permission, or
 * `gh auth token`. Default models: gpt-6.2-sol claude-opus-5.5
 */
const API_VERSION = "2026-08-01"
/** The Copilot CLI runtime requests `/meta` with this API version. */
const META_API_VERSION = "2026-09-21"
const token = process.env.COPILOT_GITHUB_TOKEN ?? process.env.GH_TOKEN ?? process.env.GITHUB_TOKEN
if (!token) {
  console.error("Set COPILOT_GITHUB_TOKEN (a PAT with the Copilot Requests permission, or `gh auth token`).")
  process.exit(1)
}
const wanted = process.argv.slice(2).length ? process.argv.slice(2) : ["gpt-6.2-sol", "claude-opus-5.5"]
const key = (s: string) => s.toLowerCase().replace(/[^a-z0-9.]/g, "")
const PROMPT = "Refactor the retry logic in src/http/client.ts to use exponential backoff with jitter and add unit tests for it."

async function call(base: string, path: string, init: RequestInit = {}) {
  const res = await fetch(`${base}${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/json",
      "Content-Type": "application/json",
      "User-Agent": "opencode-copilot-fusion-probe/0.1",
      "X-GitHub-Api-Version": API_VERSION,
      ...(init.headers ?? {}),
    },
    signal: AbortSignal.timeout(15_000),
  }).catch((e: Error) => ({ ok: false, status: 0, statusText: e.message, text: async () => "" }) as unknown as Response)
  const text = await res.text().catch(() => "")
  let json: any
  try {
    json = JSON.parse(text)
  } catch {
    json = undefined
  }
  return { status: res.status, ok: res.ok, json, text: text.slice(0, 400) }
}

async function apiBase(): Promise<string> {
  const user = await call("https://api.github.com", "/copilot_internal/user", { headers: { "X-GitHub-Api-Version": "2025-04-01" } })
  const plan = user.json?.copilot_plan ?? user.json?.access_type_sku
  console.log(`Copilot user: ${user.status}${plan ? ` plan=${plan}` : ""}`)
  return (user.json?.endpoints?.api as string | undefined)?.replace(/\/+$/, "") ?? "https://api.githubcopilot.com"
}

const base = await apiBase()
console.log(`API: ${base}\nModels of interest: ${wanted.join(", ")}\n`)

console.log("== GET /models")
const models = await call(base, "/models")
if (!models.ok) console.log(`  ${models.status} ${models.text}`)
const list: any[] = models.json?.data ?? models.json?.models ?? []
for (const w of wanted) {
  const m = list.find((x) => key(x.id) === key(w) || key(x.name ?? "") === key(w))
  if (!m) {
    console.log(`  ${w}: not listed for this account`)
    continue
  }
  console.log(`  ${m.id}: policy=${m.policy?.state ?? "n/a"} picker=${m.model_picker_enabled} auto_discount=${m.billing?.auto_discount ?? "none"} promo=${JSON.stringify(m.billing?.promo ?? null)} endpoints=${JSON.stringify(m.supported_endpoints ?? [])}`)
}
const pool = list.filter((x) => x.billing?.auto_discount !== undefined).map((x) => x.id)
console.log(`  Auto/Fusion pool (auto_discount set): ${pool.join(", ") || "none"}\n`)

console.log("== GET /meta")
const meta = await call(base, "/meta", { headers: { "X-GitHub-Api-Version": META_API_VERSION } })
const auto = meta.json?.auto ?? meta.json ?? {}
const tiers: any[] = auto.tiers ?? []
if (!meta.ok) console.log(`  ${meta.status} ${meta.text}`)
else console.log(`  keys=${JSON.stringify(Object.keys(meta.json ?? {}))} default_tier=${auto.default_tier ?? auto.defaultTier ?? "-"}`)
for (const t of tiers)
  console.log(
    `  tier ${t.id} (${t.display_name ?? t.displayName ?? ""}) type=${t.type} tier_level=${t.tier_level ?? t.tierLevel ?? "-"} enabled=${t.status?.enabled} pickerVisible=${t.status?.pickerVisible ?? t.status?.picker_visible ?? "-"}${t.status?.reason ? ` reason=${t.status.reason}` : ""}${t.status?.message ? ` "${t.status.message}"` : ""}`,
  )
for (const m of (meta.json?.service_messages ?? meta.json?.serviceMessages ?? []) as any[])
  console.log(`  message ${m.id} kind=${m.kind} discount_percent=${m.discount_percent ?? "-"} ${m.starts_at ?? ""}..${m.ends_at ?? ""} applies_to=${JSON.stringify(m.applies_to ?? [])} "${m.message ?? ""}"`)
console.log("")

for (const tier of ["balance", "hydrafusion", "hydrafusion-max"]) {
  console.log(`== POST /auto tier=${tier}`)
  const r = await call(base, "/auto", { method: "POST", body: JSON.stringify({ prompt: PROMPT, tier }) })
  if (!r.ok) {
    console.log(`  ${r.status} ${r.text}\n`)
    continue
  }
  const extra = Object.keys(r.json ?? {}).filter((k) => !["session_token", "expires_at", "selected_model", "hydra_scores", "discounted_costs"].includes(k))
  console.log(`  selected=${r.json.selected_model?.id} discounted_costs=${JSON.stringify(r.json.discounted_costs ?? null)}`)
  console.log(`  hydra_scores=${JSON.stringify(r.json.hydra_scores ?? null)}${extra.length ? ` other fields: ${extra.join(", ")}` : ""}`)
  for (const w of wanted) {
    const covered = Object.keys(r.json.discounted_costs ?? {}).some((k) => key(k) === key(w))
    console.log(`  token discount covers ${w}: ${covered ? "YES" : "no"}`)
  }
  console.log("")
}

for (const hints of [["auto"], wanted]) {
  console.log(`== POST /models/session model_hints=${JSON.stringify(hints)} (legacy Auto token)`)
  const r = await call(base, "/models/session", { method: "POST", body: JSON.stringify({ auto_mode: { model_hints: hints } }) })
  if (!r.ok) {
    console.log(`  ${r.status} ${r.text}\n`)
    continue
  }
  console.log(`  available_models=${JSON.stringify(r.json.available_models ?? null)}`)
  console.log(`  discounted_costs=${JSON.stringify(r.json.discounted_costs ?? null)}`)
  for (const w of wanted) {
    const inList = (r.json.available_models ?? []).some((k: string) => key(k) === key(w))
    console.log(`  ${w} in available_models: ${inList ? "YES" : "no"}`)
  }
  console.log("")
}

console.log(`Paste this output back to the plugin author. It contains model names and discount numbers only, no tokens.`)
