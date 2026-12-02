import { describe, expect, test } from "bun:test"
import { CopilotClient, CopilotHttpError } from "../src/copilot/client.ts"
import { availableFusionTiers, fusionPromoDiscount, parseAutoTierMetadata, promoFor, routingIdsFor } from "../src/core/tiers.ts"

const META = {
  auto: {
    default_tier: "balance",
    tiers: [
      { id: "balance", type: "auto", fusion_tier: "standard", status: { enabled: true } },
      { id: "hydrafusion", type: "fusion", fusionTier: "high", status: { enabled: false, reason: "not_entitled" } },
      { id: "intelligence", type: "auto", status: { enabled: true } },
      {
        id: "hydrafusion-max",
        type: "fusion",
        fusion_tier: "max",
        status: { enabled: true },
        billing: { promo: { discount_percent: 30, ends_at: "2027-01-01T00:00:00Z", message: "30% off Fusion" } },
      },
    ],
  },
}

describe("Auto tier metadata", () => {
  test("parses either wire casing", () => {
    const meta = parseAutoTierMetadata(META)!
    expect(meta.defaultTier).toBe("balance")
    expect(meta.tiers.map((t) => [t.id, t.fusionTier, t.enabled])).toEqual([
      ["balance", "standard", true],
      ["hydrafusion", "high", false],
      ["intelligence", undefined, true],
      ["hydrafusion-max", "max", true],
    ])
    expect(meta.tiers[3]!.promo).toEqual({ discountPercent: 30, startsAt: undefined, endsAt: Date.parse("2027-01-01T00:00:00Z"), message: "30% off Fusion" })
    expect(parseAutoTierMetadata({ data: [] })).toBeUndefined()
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
    const requests: { path: string; body: any }[] = []
    const fetchImpl = (async (url: RequestInfo | URL, init?: RequestInit) => {
      const path = new URL(String(url)).pathname
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      requests.push({ path, body })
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
    await client.route({ prompt: "x", tier: "high", hasImage: false, sessionID: "s" })
    expect(requests.filter((q) => q.path === "/auto").map((q) => q.body.tier)).toEqual(["intelligence"])
  })

  test("an unauthorized answer is final", async () => {
    const { client, requests } = fakeCopilot(() => new Response("no", { status: 401 }))
    await expect(client.route({ prompt: "x", tier: "high", hasImage: false, sessionID: "s" })).rejects.toBeInstanceOf(CopilotHttpError)
    expect(requests).toHaveLength(1)
  })
})
