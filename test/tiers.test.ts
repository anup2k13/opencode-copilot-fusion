import { describe, expect, test } from "bun:test"
import { CopilotClient, CopilotHttpError, META_API_VERSION } from "../src/copilot/client.ts"
import { availableFusionTiers, fusionPromoDiscount, parseAutoTierMetadata, promoFor, routingIdsFor, unavailableReason } from "../src/core/tiers.ts"

/** A `GET /meta` answer, in the shape the Copilot CLI runtime reads. */
const META = {
  models: [],
  auto: {
    default_tier: "balance",
    provider_id: "github-copilot",
    tiers: [
      { id: "balance", display_name: "Balanced", description: "Everyday coding", type: "auto", tier_level: "1", status: { enabled: true } },
      { id: "hydrafusion", display_name: "HydraFusion", description: "", type: "fusion", tier_level: "2", status: { enabled: false, reason: "not_entitled", message: "HydraFusion needs Copilot Pro+." } },
      { id: "intelligence", display_name: "Intelligence", description: "", type: "auto", tier_level: "2", status: { enabled: true } },
      { id: "hydrafusion-max", display_name: "HydraFusion Max", description: "", type: "fusion", tier_level: "3", status: { enabled: true, pickerVisible: true } },
    ],
  },
  service_messages: [
    { id: "notice", kind: "banner", message: "Scheduled maintenance", applies_to: [{ type: "auto_tier", id: "balance" }] },
    {
      id: "fusion-promo",
      kind: "promotion",
      message: "30% off Fusion",
      discount_percent: 30,
      ends_at: "2027-01-01T00:00:00Z",
      show_banner: true,
      applies_to: [{ type: "model", id: "claude-opus-5.5" }, { type: "auto_tier", id: "hydrafusion-max" }],
    },
  ],
}

describe("Auto tier metadata", () => {
  test("parses the /meta answer: tiers, availability and promotions from service messages", () => {
    const meta = parseAutoTierMetadata(META)!
    expect(meta.defaultTier).toBe("balance")
    expect(meta.tiers.map((t) => [t.id, t.fusionTier, t.enabled, t.displayName])).toEqual([
      ["balance", "standard", true, "Balanced"],
      ["hydrafusion", "high", false, "HydraFusion"],
      ["intelligence", undefined, true, "Intelligence"],
      ["hydrafusion-max", "max", true, "HydraFusion Max"],
    ])
    expect(meta.tiers[3]!.promo).toEqual({ discountPercent: 30, startsAt: undefined, endsAt: Date.parse("2027-01-01T00:00:00Z"), message: "30% off Fusion" })
    // A service message that is not a promotion is no discount.
    expect(meta.tiers[0]!.promo).toBeUndefined()
    expect(unavailableReason("high", meta)).toBe("HydraFusion needs Copilot Pro+.")
    expect(parseAutoTierMetadata({ data: [] })).toBeUndefined()
  })

  test("also reads the Copilot SDK's shape", () => {
    const meta = parseAutoTierMetadata({
      auto: {
        defaultTier: "balance",
        tiers: [{ id: "hydrafusion", displayName: "HydraFusion", type: "fusion", fusionTier: "high", status: { enabled: true, pickerVisible: false }, billing: { promo: { discountPercent: 20, startsAt: "2026-01-01T00:00:00Z" } } }],
      },
    })!
    expect(meta.defaultTier).toBe("balance")
    expect(meta.tiers[0]).toMatchObject({ id: "hydrafusion", fusionTier: "high", pickerVisible: false, promo: { discountPercent: 20, startsAt: Date.parse("2026-01-01T00:00:00Z") } })
  })

  test("routing IDs follow the server's bindings; High falls back to Auto intelligence", () => {
    const meta = parseAutoTierMetadata(META)!
    expect(routingIdsFor("high", meta)).toEqual(["intelligence"])
    expect(routingIdsFor("max", meta)).toEqual(["hydrafusion-max"])
    expect(routingIdsFor("high")).toEqual(["hydrafusion", "intelligence"])
    const noFallback = parseAutoTierMetadata({ tiers: [{ id: "hydrafusion", fusionTier: "high", status: { enabled: false } }, { id: "intelligence", status: { enabled: false } }] })
    expect(routingIdsFor("high", noFallback)).toEqual([])
  })

  test("effort levels by plan, narrowed by the server", () => {
    const meta = parseAutoTierMetadata(META)!
    expect(availableFusionTiers("pro_plus")).toEqual(["standard", "high", "max"])
    expect(availableFusionTiers("pro", meta)).toEqual(["standard"])
    expect(availableFusionTiers("pro_plus", meta)).toEqual(["standard", "high", "max"])
    const maxOff = parseAutoTierMetadata({ tiers: [{ id: "hydrafusion-max", fusionTier: "max", status: { enabled: false } }] })
    expect(availableFusionTiers("enterprise", maxOff)).toEqual(["standard", "high"])
    const hidden = parseAutoTierMetadata({ tiers: [{ id: "hydrafusion", fusionTier: "high", status: { enabled: true, pickerVisible: false } }] })
    expect(availableFusionTiers("business", hidden)).toEqual(["standard", "max"])
  })

  test("a server promotion applies only inside its window", () => {
    const meta = parseAutoTierMetadata(META)!
    const promo = promoFor("max", meta)!
    expect(fusionPromoDiscount("pro_plus", Date.parse("2026-12-02T00:00:00Z"), promo)).toBe(0.3)
    expect(fusionPromoDiscount("pro_plus", Date.parse("2027-01-02T00:00:00Z"), promo)).toBe(0)
    expect(fusionPromoDiscount("pro_plus", 0, { discountPercent: 20, startsAt: 1000 })).toBe(0)
    expect(fusionPromoDiscount("pro_plus", 0, { discountPercent: 0 })).toBe(0)
    // Without server metadata, the documented promotion for paid plans.
    expect(promoFor("high", meta)).toBeUndefined()
    expect(fusionPromoDiscount("pro_plus", Date.parse("2026-12-02T00:00:00Z"))).toBe(0.3)
    expect(fusionPromoDiscount("free", Date.parse("2026-12-02T00:00:00Z"))).toBe(0)
  })
})

describe("Copilot client routing", () => {
  function fakeCopilot(handler: (path: string, body: any) => Response) {
    const requests: { path: string; body: any; headers: Headers }[] = []
    const fetchImpl = (async (url: RequestInfo | URL, init?: RequestInit) => {
      const path = new URL(String(url)).pathname
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      requests.push({ path, body, headers: new Headers(init?.headers) })
      return handler(path, body)
    }) as typeof fetch
    const client = new CopilotClient(async () => ({ token: "t", baseURL: "http://copilot.test" }), { userAgent: "test", fetch: fetchImpl })
    return { client, requests }
  }
  const answer = (model: string) => Response.json({ session_token: `tok-${model}`, expires_at: 2_000_000_000, selected_model: { id: model } })

  test("High falls back from hydrafusion to intelligence and reports the policy that answered", async () => {
    const { client, requests } = fakeCopilot((_path, body) => (body.tier === "hydrafusion" ? new Response("no", { status: 404 }) : answer("gpt-6.2-sol")))
    const r = await client.route({ prompt: "x", tier: "high", hasImage: false, sessionID: "s" })
    expect(requests.map((q) => q.body.tier)).toEqual(["hydrafusion", "intelligence"])
    expect(r).toMatchObject({ model: "gpt-6.2-sol", policy: "intelligence" })
  })

  test("the server's tier metadata decides the bindings", async () => {
    const { client, requests } = fakeCopilot((path) => (path === "/meta" ? Response.json(META) : answer("gpt-6.2-sol")))
    await client.autoTiers()
    expect(requests[0]!.headers.get("X-GitHub-Api-Version")).toBe(META_API_VERSION)
    await client.route({ prompt: "x", tier: "high", hasImage: false, sessionID: "s" })
    expect(requests.filter((q) => q.path === "/auto").map((q) => q.body.tier)).toEqual(["intelligence"])
  })

  test("an effort level the server disables says why", async () => {
    const meta = { auto: { tiers: [{ id: "hydrafusion-max", type: "fusion", status: { enabled: false, message: "Max is not enabled by your organization." } }] } }
    const { client, requests } = fakeCopilot((path) => (path === "/meta" ? Response.json(meta) : answer("gpt-6.2-sol")))
    await client.autoTiers()
    await expect(client.route({ prompt: "x", tier: "max", hasImage: false, sessionID: "s" })).rejects.toThrow("Copilot Fusion Max is not available for this account: Max is not enabled by your organization.")
    expect(requests.filter((q) => q.path === "/auto")).toHaveLength(0)
  })

  test("an unauthorized answer is final", async () => {
    const { client, requests } = fakeCopilot(() => new Response("no", { status: 401 }))
    await expect(client.route({ prompt: "x", tier: "high", hasImage: false, sessionID: "s" })).rejects.toBeInstanceOf(CopilotHttpError)
    expect(requests).toHaveLength(1)
  })
})
