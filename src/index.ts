/**
 * OpenCode plugin: GitHub Copilot Fusion.
 *
 * Adds the "GitHub Copilot Fusion" provider with a "Copilot Fusion" model whose variants are the
 * Fusion effort levels (Standard, High, Max), plus one entry per model of choice in `anchors`
 * ("Copilot Fusion · GPT-6.2 Sol"). It signs in with OpenCode's GitHub Copilot connection.
 */
import { Model, Plugin, Provider } from "@opencode/plugin"
import { ModelHealth } from "./core/health.ts"
import { FusionLanguageModel, COMMAND_MARK, KIND_HEADER, type FusionDeps } from "./core/fusion-model.ts"
import { BackgroundJobs } from "./core/jobs.ts"
import { findModel } from "./core/router.ts"
import { SessionStore } from "./core/state.ts"
import { availableFusionTiers, fusionModelName, fusionTierDescription, type AutoTierMetadata, type CopilotPlan, type FusionTier } from "./core/tiers.ts"
import { CopilotClient, type CapiModel, type CopilotAuth } from "./copilot/client.ts"
import { anchorModelId, BASE_MODEL_ID, parseOptions, type RawOptions } from "./options.ts"
import { buildPool, conservativeLimits } from "./pool.ts"
import { HELP, runCommand } from "./status.ts"
import { appendFileSync } from "node:fs"

export const PROVIDER_ID = "copilot-fusion"
const PACKAGE = "aisdk:opencode-copilot-fusion"
const VERSION = "0.1.0"
const POOL_REFRESH_MS = 30 * 60_000

/** The Copilot API base: the connection's, else the one Copilot reports for the account, else the enterprise or public host. */
function copilotBaseURL(metadata: Record<string, unknown> | undefined, discovered?: string): string {
  const endpoint = metadata?.apiEndpoint
  if (typeof endpoint === "string" && endpoint) return endpoint.replace(/\/+$/, "")
  if (discovered) return discovered
  const enterprise = metadata?.enterpriseUrl
  if (typeof enterprise === "string" && enterprise) return `https://copilot-api.${enterprise.replace(/^https?:\/\//, "").replace(/\/$/, "")}`
  return "https://api.githubcopilot.com"
}

export default Plugin.define({
  id: "copilot-fusion",
  async setup(ctx) {
    const opts = parseOptions(ctx.options as RawOptions)
    const settings = () => opts.settings

    const live: { capi?: CapiModel[]; plan: CopilotPlan; autoTiers?: AutoTierMetadata; apiEndpoint?: string; loadedAt: number } = { plan: opts.plan ?? "unknown", loadedAt: 0 }

    // Sign in: an explicit token, else OpenCode's GitHub Copilot connection. Business and Enterprise
    // accounts are served from their own API host, which `copilot_internal/user` reports.
    const auth = async (): Promise<CopilotAuth | undefined> => {
      const token = opts.token ?? process.env.COPILOT_FUSION_TOKEN ?? process.env.COPILOT_GITHUB_TOKEN
      if (token) return { token, baseURL: opts.baseURL ?? live.apiEndpoint ?? "https://api.githubcopilot.com" }
      const connection = await ctx.integration.connection.active("github-copilot").catch(() => undefined)
      if (!connection) return undefined
      const credential = (await ctx.integration.connection.resolve(connection).catch(() => undefined)) as
        | { type: string; refresh?: string; access?: string; key?: string; metadata?: Record<string, unknown> }
        | undefined
      if (!credential) return undefined
      const value = credential.type === "oauth" ? (credential.refresh ?? credential.access) : credential.key
      if (!value) return undefined
      const enterprise = typeof credential.metadata?.enterpriseUrl === "string" ? credential.metadata.enterpriseUrl : undefined
      return { token: value, baseURL: opts.baseURL ?? copilotBaseURL(credential.metadata, live.apiEndpoint), enterpriseUrl: enterprise }
    }

    const client = new CopilotClient(auth, { userAgent: `opencode-copilot-fusion/${VERSION} opencode/${ctx.app.version}`, endpoint: opts.endpoint })
    let pool = buildPool(undefined, opts)

    const refresh = async () => {
      // The account (plan, API host) first: the model list and tier metadata come from that host.
      const account = await client.plan().catch(() => ({ plan: "unknown" as const, apiEndpoint: undefined }))
      if (account.apiEndpoint) live.apiEndpoint = account.apiEndpoint
      live.plan = opts.plan ?? account.plan
      const [capi, autoTiers] = await Promise.all([client.models().catch(() => undefined), client.autoTiers()])
      if (capi?.length) live.capi = capi
      live.autoTiers = autoTiers
      live.loadedAt = Date.now()
      pool = buildPool(live.capi, opts)
      await ctx.provider.reload()
    }
    void refresh().catch(() => undefined)
    const timer = setInterval(() => void refresh().catch(() => undefined), POOL_REFRESH_MS)

    const storage = {
      get: (key: string) => ctx.storage.get(key) as Promise<unknown>,
      set: (key: string, value: unknown) => ctx.storage.set(key, value as never),
    }
    const sessions = new SessionStore(storage)
    const health = new ModelHealth()

    // Background work, from OpenCode's job list: a first pass that leaves some running is committed
    // unreviewed (awaiting_background_work), as Copilot does. Without the job stream, the tool calls
    // that start background work stand in for it.
    const jobs = new BackgroundJobs()
    const stopJobs = new AbortController()
    void (async () => {
      let backoff = 1_000
      while (!stopJobs.signal.aborted) {
        try {
          // Transport activity (keepalives included) shows the stream is connected.
          const stream = ctx.event.subscribe({ types: ["experimental.job.updated"], signal: stopJobs.signal, onActivity: () => (jobs.live = true) })
          for await (const event of stream) {
            jobs.live = true
            backoff = 1_000
            if (event.type === "experimental.job.updated") jobs.update(event.data.info)
          }
        } catch {}
        jobs.disconnect()
        if (stopJobs.signal.aborted) break
        await new Promise((resolve) => setTimeout(resolve, backoff))
        backoff = Math.min(backoff * 2, 60_000)
      }
    })()
    // When a session goes idle, OpenCode lists the work still running: it corrects a missed update.
    await ctx.session.hook("experimental.idle", (evt) => jobs.reconcile(evt.sessionID, evt.background)).catch(() => undefined)

    const deps: FusionDeps = {
      providerID: PROVIDER_ID,
      pool: async () => {
        if (Date.now() - live.loadedAt > POOL_REFRESH_MS) await refresh().catch(() => undefined)
        return pool
      },
      languageModel: (model, meta) => client.languageModel(model, meta),
      providerOptions: (model, effort) => client.providerOptions(model, effort),
      routing: client,
      settings,
      sessions,
      health,
      plan: () => live.plan,
      autoTiers: () => live.autoTiers,
      backgroundJobs: (sessionID, since) => jobs.count(sessionID, since),
      command: (input) => runCommand({ ...input, sessions, settings: settings(), plan: live.plan, autoTiers: live.autoTiers }),
      // COPILOT_FUSION_DEBUG=<file> appends every Fusion event as a JSON line.
      onEvent: process.env.COPILOT_FUSION_DEBUG
        ? (sessionID, event) => {
            try {
              appendFileSync(process.env.COPILOT_FUSION_DEBUG!, JSON.stringify({ sessionID, ...event }) + "\n")
            } catch {}
          }
        : undefined,
    }
    const models = new Map<string, FusionLanguageModel>()
    const languageModel = (id: string) => {
      let m = models.get(id)
      if (!m) models.set(id, (m = new FusionLanguageModel(id, deps)))
      return m
    }

    // The provider and its picker entries. The plan and the server's tier metadata decide which
    // effort levels exist; Max also needs a frontier model in the pool.
    const availableTiers = (): FusionTier[] => {
      const hasFrontier = pool.some((m) => m.inFusionPool && m.class === "frontier")
      const userPool = !!opts.allowlist?.length
      return availableFusionTiers(live.plan, live.autoTiers).filter((t) => t !== "max" || hasFrontier || userPool)
    }
    const entry = (id: string, name: string) => {
      const providerID = Provider.ID.make(PROVIDER_ID)
      const limits = conservativeLimits(pool)
      const base = Model.Info.default(providerID, Model.ID.make(id))
      return {
        ...base,
        name,
        limit: { context: limits.context, output: limits.output },
        capabilities: { tools: true, input: pool.some((m) => m.inFusionPool && m.vision) ? ["text", "image"] : ["text"], output: ["text"] },
        variants: availableTiers().map((tier) => ({ id: Model.VariantID.make(tier), settings: { fusionTier: tier } })),
        cost: [],
      }
    }
    await ctx.provider.transform((editor) => {
      const entries = [entry(BASE_MODEL_ID, "Copilot Fusion")]
      for (const anchor of opts.anchors) {
        const model = findModel(pool, anchor.model)
        entries.push(entry(anchorModelId(anchor), `Copilot Fusion · ${model?.name ?? anchor.model}${anchor.effort ? ` (${anchor.effort})` : ""}`))
      }
      editor.add({
        info: { ...Provider.Info.empty(Provider.ID.make(PROVIDER_ID)), name: "GitHub Copilot Fusion", activation: "enabled", package: PACKAGE },
        models: entries as never,
      })
    })

    // The language model behind every entry.
    await ctx.aisdk.hook(
      "sdk",
      (evt) => {
        evt.sdk = { languageModel }
      },
      { providerID: PROVIDER_ID },
    )

    // Tell the model which kind of request it serves (agent loop, compaction, title, generate).
    await ctx.session.hook(
      "model.request",
      (evt) => {
        evt.headers[KIND_HEADER] = evt.kind
      },
      { providerID: PROVIDER_ID },
    )

    await ctx.command.transform((editor) => {
      editor.add({
        name: "fusion",
        description: "Copilot Fusion: models used, pool, pin a model of choice (/fusion help)",
        execute: async ({ sessionID, prompt, delivery }) => {
          await ctx.session.prompt({ ...prompt, sessionID, text: `${COMMAND_MARK} ${prompt.text ?? ""}`.trim(), delivery } as never)
        },
      })
    })

    return () => {
      clearInterval(timer)
      stopJobs.abort()
    }
  },
})

export { fusionModelName, fusionTierDescription, HELP }
