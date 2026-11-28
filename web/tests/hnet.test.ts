import fs from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { HnetInspectResultSchema, PERTURBATION_KINDS } from "@/contracts/hnet";
import { tokenizeBpeWithByteSpans } from "@/lib/bpe";
import { runFixtureInspect } from "@/lib/fixture";
import { LLM_PROVIDER_LIST, LLM_PROVIDERS } from "@/lib/llm-providers";
import { applyPerturbation } from "@/lib/perturb";
import { buildBytesAndChunks, computeTelemetry } from "@/lib/telemetry";

interface GoldenFile {
  seed: number;
  vectors: Array<{
    id: string;
    label: string;
    text: string;
    utf8ByteLength: number;
    perturbations: Record<string, string>;
  }>;
}

const goldenPath = path.resolve(__dirname, "../../fixtures/golden_vectors.json");
const golden = JSON.parse(fs.readFileSync(goldenPath, "utf-8")) as GoldenFile;

describe("H06: Perturbation determinism across Python and TypeScript", () => {
  it("matches golden_vectors.json byte-for-byte for every vector and perturbation kind", () => {
    for (const vec of golden.vectors) {
      for (const kind of PERTURBATION_KINDS) {
        const actual = applyPerturbation(vec.text, kind, golden.seed);
        expect(actual).toBe(vec.perturbations[kind]);
      }
    }
  });
});

describe("H05 & H07: UTF-8 reconstruction and telemetry invariants", () => {
  it("reconstructs evaluatedText byte-for-byte for H-Net chunks and BPE tokens with zero U+FFFD", () => {
    for (const vec of golden.vectors) {
      const res = runFixtureInspect({ text: vec.text, perturbation: "none", seed: golden.seed });
      expect(() => HnetInspectResultSchema.parse(res)).not.toThrow();

      const hnetJoined = res.hnetChunks.map((c) => c.text).join("");
      const bpeJoined = res.bpeTokens.map((t) => t.text).join("");

      expect(hnetJoined).toBe(res.evaluatedText);
      expect(bpeJoined).toBe(res.evaluatedText);
      expect(hnetJoined).not.toContain("\uFFFD");
      expect(bpeJoined).not.toContain("\uFFFD");

      // H07 telemetry invariants
      expect(res.telemetry.encoderOnlyBytes + res.telemetry.mainNetworkSteps).toBe(res.telemetry.totalBytes);
      expect(res.telemetry.mainNetworkSteps).toBe(res.hnetChunks.length);
      expect(res.telemetry.mainBypassPercent).toBeGreaterThanOrEqual(0);
      expect(res.telemetry.mainBypassPercent).toBeLessThanOrEqual(100);
    }
  });

  it("handles chunk splits mid-UTF-8-codepoint cleanly via TextDecoder stream", () => {
    const hindi = "भारत";
    const raw = new TextEncoder().encode(hindi);
    // Force a boundary mid-codepoint (e.g., byte 0 and byte 2)
    const probs = new Array(raw.length).fill(0.1);
    const flags = new Array(raw.length).fill(0);
    probs[0] = 1.0;
    flags[0] = 1;
    probs[2] = 0.8;
    flags[2] = 1;

    const { hnetChunks } = buildBytesAndChunks(raw, probs, flags);
    const joined = hnetChunks.map((c) => c.text).join("");
    expect(joined).toBe(hindi);
    expect(joined).not.toContain("\uFFFD");
  });

  it("populates cleanBaselineTelemetry when perturbation is active", () => {
    const res = runFixtureInspect({
      text: golden.vectors[0].text,
      perturbation: "remove_spaces",
      seed: 42,
    });
    expect(res.cleanBaselineTelemetry).toBeDefined();
    expect(res.perturbationApplied).toBe("remove_spaces");
  });

  it("computes consistent FLOP savings ratios", () => {
    const t = computeTelemetry({
      totalBytes: 100,
      mainNetworkSteps: 20,
      bpeTokenCount: 25,
      bpeTokenizerName: "cl100k_base",
      inferenceLatencyMs: 5.5,
      outerFlopsPerByte: 2_000_000,
      mainFlopsPerStep: 30_000_000,
    });
    expect(t.encoderOnlyBytes).toBe(80);
    expect(t.mainBypassPercent).toBe(80);
    expect(t.bytesPerChunk).toBe(5);
    expect(t.compressionAdvantageRatio).toBe(1.25);
    expect(t.estimatedComputeSavingsPercent).toBeGreaterThan(70);
  });

  it("tokenizes multilingual scripts into exact contiguous byte spans", () => {
    for (const vec of golden.vectors) {
      const spans = tokenizeBpeWithByteSpans(vec.text);
      expect(spans[0].startByte).toBe(0);
      expect(spans[spans.length - 1].endByte).toBe(vec.utf8ByteLength);
      for (let i = 1; i < spans.length; i++) {
        expect(spans[i].startByte).toBe(spans[i - 1].endByte);
      }
    }
  });
});

describe("LLM Provider catalog", () => {
  it("includes Gemini, Claude, OpenAI, Groq, and OpenRouter with live free models", () => {
    const ids = LLM_PROVIDER_LIST.map((p) => p.id);
    expect(ids).toEqual(expect.arrayContaining(["gemini", "claude", "openai", "groq", "openrouter"]));

    const openrouterFree = LLM_PROVIDERS.openrouter.models.filter(
      (m) => m.isFree && (m.id === "openrouter/free" || m.id.endsWith(":free")),
    );
    expect(openrouterFree.length).toBeGreaterThanOrEqual(4);
    expect(LLM_PROVIDERS.openrouter.defaultModel).toBe("openrouter/free");
  });
});
