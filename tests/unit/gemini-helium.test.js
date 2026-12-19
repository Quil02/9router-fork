import { describe, expect, it } from "vitest";

import { getModelsByProviderId, getModelUpstreamId, isValidModel } from "../../open-sse/config/providerModels.js";
import { AntigravityExecutor } from "../../open-sse/executors/antigravity.js";
import { getCapabilitiesForModel, isGemini4Model } from "../../open-sse/providers/capabilities.js";
import { getPricingForModel } from "../../open-sse/providers/pricing.js";
import { getThinkingLevels } from "../../open-sse/providers/thinkingLevels.js";
import { applyThinking, stripThinkingSuffix } from "../../open-sse/translator/concerns/thinkingUnified.js";
import { getAntigravityModelFamily, getAntigravityModelQuota } from "../../src/sse/services/antigravityQuota.js";

const HELIUM_MODELS = [
  "gemini-helium",
  "gemini-helium-xhigh",
  "gemini-helium-high",
  "gemini-helium-medium",
  "gemini-helium-low",
];

describe("Gemini Helium registry & capabilities", () => {
  it("registers tiered variants and the bare alias for Antigravity", () => {
    const ids = getModelsByProviderId("antigravity").map((m) => m.id);
    for (const model of HELIUM_MODELS) {
      expect(ids).toContain(model);
      expect(isValidModel("ag", model)).toBe(true);
    }
  });

  it("registers the bare model for Gemini API and Google AI Plan", () => {
    expect(getModelsByProviderId("gemini").map((m) => m.id)).toContain("gemini-helium");
    expect(getModelsByProviderId("google-ai-plan").map((m) => m.id)).toContain("gemini-helium");
  });

  it("declares Helium capabilities, pricing, and provider-specific thinking levels", () => {
    const expectedPricing = { input: 1.5, output: 7.5, cached: 0.075, reasoning: 7.5, cache_creation: 1.5 };
    for (const model of HELIUM_MODELS) {
      const caps = getCapabilitiesForModel("antigravity", model);
      expect(caps.vision).toBe(true);
      expect(caps.audioInput).toBe(true);
      expect(caps.videoInput).toBe(true);
      expect(caps.reasoning).toBe(true);
      expect(caps.search).toBe(true);
      expect(caps.thinkingFormat).toBe("gemini-level");
      expect(caps.thinkingCanDisable).toBe(false);
      expect(caps.contextWindow).toBe(1048576);
      expect(caps.maxOutput).toBe(65536);
      expect(caps.longDecode).toBe(true);
      expect(getPricingForModel("antigravity", model)).toEqual(expectedPricing);
      expect(getThinkingLevels("antigravity", model)).toEqual(["low", "medium", "high", "xhigh"]);
      expect(isGemini4Model(model)).toBe(true);
    }
    expect(getThinkingLevels("gemini", "gemini-helium")).toEqual([
      "minimal",
      "low",
      "medium",
      "high",
      "xhigh",
    ]);
  });
});

describe("Gemini Helium Antigravity tier mapping", () => {
  it.each([
    ["gemini-helium-xhigh", "xhigh"],
    ["gemini-helium-high", "high"],
    ["gemini-helium-medium", "medium"],
    ["gemini-helium-low", "low"],
  ])("maps %s to the wire model with a %s thinking level", (modelId, expectedLevel) => {
    const upstreamModel = getModelUpstreamId("ag", modelId);
    expect(upstreamModel).toBe(`${modelId}(${expectedLevel})`);

    const body = {
      model: stripThinkingSuffix(upstreamModel),
      request: {
        contents: [{ role: "user", parts: [{ text: "hello" }] }],
        generationConfig: {},
      },
    };

    applyThinking("antigravity", upstreamModel, body, "antigravity");
    const finalBody = new AntigravityExecutor().transformRequest(
      modelId,
      body,
      true,
      { projectId: "project", connectionId: "connection" }
    );

    expect(finalBody.model).toBe(modelId);
    expect(finalBody.request.generationConfig.thinkingConfig).toEqual({
      thinkingLevel: expectedLevel,
      includeThoughts: true,
    });
  });

  it("resolves bare gemini-helium to high by default and adapts to reasoning_effort", () => {
    expect(getModelUpstreamId("ag", "gemini-helium", {})).toBe("gemini-helium-high(high)");
    expect(getModelUpstreamId("ag", "gemini-helium", { reasoning_effort: "high" })).toBe("gemini-helium-high(high)");
    expect(getModelUpstreamId("ag", "gemini-helium", { reasoning_effort: "low" })).toBe("gemini-helium-low(low)");
    expect(getModelUpstreamId("ag", "gemini-helium", { reasoning_effort: "minimal" })).toBe("gemini-helium-low(low)");
    expect(getModelUpstreamId("ag", "gemini-helium", { reasoning_effort: "xhigh" })).toBe("gemini-helium-xhigh(xhigh)");
  });
});

describe("Gemini Helium Antigravity quota resolution", () => {
  it("maps Helium to the shared Gemini quota family and resolves the high alias", () => {
    expect(getAntigravityModelFamily("gemini-helium")).toBe("gemini");
    expect(getAntigravityModelFamily("gemini-helium-xhigh")).toBe("gemini");

    const quotas = {
      "gemini-helium-high": { remainingPercentage: 80, resetAt: "2026-12-20T00:00:00Z" },
      gemini_session: { remainingPercentage: 90, resetAt: "2026-12-19T12:00:00Z" },
    };
    expect(getAntigravityModelQuota(quotas, "gemini-helium")).toEqual({
      remainingPercentage: 80,
      resetAt: "2026-12-20T00:00:00Z",
    });
  });
});
