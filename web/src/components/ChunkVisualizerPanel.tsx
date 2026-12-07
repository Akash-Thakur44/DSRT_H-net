"use client";

import { useState } from "react";
import { ChevronDown, ChevronRight, Globe, Layers } from "lucide-react";

import type { HnetInspectResult } from "@/contracts/hnet";
import type { LlmInspectComparison } from "@/lib/llm-types";

const CHUNK_PALETTE = [
  "border-sky-400/40 bg-sky-500/15 text-sky-100",
  "border-emerald-400/40 bg-emerald-500/15 text-emerald-100",
  "border-violet-400/40 bg-violet-500/15 text-violet-100",
  "border-amber-400/40 bg-amber-500/15 text-amber-100",
  "border-cyan-400/40 bg-cyan-500/15 text-cyan-100",
];

interface ChunkVisualizerPanelProps {
  result: HnetInspectResult | null;
  baselineMode: "local_bpe" | "llm_api";
  llmInspect: LlmInspectComparison | null;
  isMeasuringLlm: boolean;
  llmError: string | null;
  onMeasureLlm: () => void;
}

export function ChunkVisualizerPanel({
  result,
  baselineMode,
  llmInspect,
  isMeasuringLlm,
  llmError,
  onMeasureLlm,
}: ChunkVisualizerPanelProps) {
  const [showByteGrid, setShowByteGrid] = useState(false);

  if (!result) {
    return (
      <section
        aria-labelledby="visualizer-heading"
        className="rounded-xl border border-slate-800 bg-[#121826] p-5"
      >
        <h2 id="visualizer-heading" className="text-base font-semibold text-white">
          Live Byte-to-Chunk Visualizer
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Enter text above or select a language sample and click <strong className="text-slate-200">Compress &amp; Compare</strong> to view live tokenization in real time.
        </p>
      </section>
    );
  }

  const refCount = llmInspect ? llmInspect.tokenCount : result.bpeTokens.length;
  const refLabel = llmInspect ? `${llmInspect.providerLabel} tokens` : "BPE tokens";
  const stepReductionPct =
    refCount > 0 ? Math.round(((refCount - result.hnetChunks.length) / refCount) * 100) : 0;

  return (
    <section
      aria-labelledby="visualizer-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 id="visualizer-heading" className="text-base font-semibold text-white">
              Live Byte-to-Chunk Visualizer
            </h2>
            {stepReductionPct > 0 ? (
              <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-xs font-medium text-emerald-200">
                {stepReductionPct}% fewer units than {refLabel} ({result.hnetChunks.length} vs {refCount})
              </span>
            ) : null}
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            DSRT-TC-01 groups raw UTF-8 bytes into compact semantic chunks; standard LLMs slice text into fixed tokens.
          </p>
        </div>

        <button
          type="button"
          aria-expanded={showByteGrid}
          onClick={() => setShowByteGrid((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-400"
        >
          {showByteGrid ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <Layers className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
          {showByteGrid ? "Hide Byte Grid" : "Inspect Bytes"}
        </button>
      </div>

      {result.perturbationApplied !== "none" ? (
        <div className="mt-3 rounded-lg border border-slate-700/80 bg-[#0b0f17] px-3 py-2 text-xs text-slate-300">
          <span className="font-semibold text-amber-300">Evaluated Input ({result.perturbationApplied}): </span>
          <code data-testid="evaluated-text-preview" className="font-mono break-all text-slate-200">
            {result.evaluatedText}
          </code>
        </div>
      ) : null}

      {/* Track A: DSRT-TC-01 Compressed Chunks */}
      <div className="mt-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-sky-300">
            DSRT-TC-01 Chunks — {result.hnetChunks.length} chunks • {result.telemetry.bytesPerChunk} bytes/chunk
          </span>
          <span className="text-slate-400">
            {result.telemetry.mainBypassPercent.toFixed(1)}% of bytes skip heavy model layers
          </span>
        </div>
        <div
          key={result.evaluatedText}
          data-testid="hnet-chunks-track"
          className="flex flex-wrap gap-1.5 rounded-lg border border-slate-800 bg-[#0b0f17] p-3"
        >
          {result.hnetChunks.map((chunk, idx) => (
            <span
              key={`${chunk.chunkIndex}-${chunk.startByte}`}
              data-testid="hnet-chunk-pill"
              data-chunk-text={chunk.text}
              title={`Chunk #${chunk.chunkIndex} | bytes [${chunk.startByte}, ${chunk.endByte}) | p=${chunk.boundaryProb.toFixed(2)}`}
              className={`inline-flex items-baseline gap-1 rounded border px-1.5 py-0.5 font-mono text-xs ${
                CHUNK_PALETTE[idx % CHUNK_PALETTE.length]
              }`}
            >
              <span className="whitespace-pre-wrap">
                {chunk.text || (
                  <span aria-hidden="true" className="opacity-45">
                    ·
                  </span>
                )}
              </span>
              <span className="text-[10px] opacity-65">{chunk.byteLength}B</span>
            </span>
          ))}
        </div>
      </div>

      {/* Expandable Byte-Grid Inspector */}
      {showByteGrid ? (
        <div
          data-testid="byte-grid-inspector"
          className="mt-3 rounded-lg border border-slate-800 bg-[#0b0f17] p-3"
        >
          <div className="mb-2 text-xs font-medium text-slate-300">
            Byte-Level Boundary Confidence (boundary triggered when p ≥ 0.50)
          </div>
          <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-8 md:grid-cols-12 lg:grid-cols-16">
            {result.bytes.map((b) => (
              <div
                key={b.index}
                className={`rounded border p-1.5 font-mono text-[11px] ${
                  b.isBoundary
                    ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-100"
                    : "border-slate-800 bg-slate-900/90 text-slate-300"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="truncate font-semibold">{b.display}</span>
                  <span className="text-[10px] text-slate-400">{b.byteHex}</span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full ${b.isBoundary ? "bg-emerald-400" : "bg-sky-400/70"}`}
                    style={{ width: `${Math.round(b.boundaryProb * 100)}%` }}
                  />
                </div>
                <div className="mt-0.5 flex items-center justify-between text-[9px] text-slate-400">
                  <span>p={b.boundaryProb.toFixed(2)}</span>
                  <span>{b.isBoundary ? "cut" : "skip"}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Track B: Live LLM API Baseline or Standard BPE */}
      <div className="mt-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          {baselineMode === "llm_api" && llmInspect ? (
            <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-300">
              <Globe className="h-3.5 w-3.5" aria-hidden="true" />
              Live {llmInspect.providerLabel} ({llmInspect.model}) — {llmInspect.tokenCount} API tokens •{" "}
              {llmInspect.bytesPerToken} B/token • {llmInspect.latencyMs} ms
            </span>
          ) : (
            <span className="font-semibold text-amber-300">
              Standard LLM BPE ({result.telemetry.bpeTokenizerName}) — {result.bpeTokens.length} tokens •{" "}
              {result.telemetry.bpeBytesPerToken} bytes/token
            </span>
          )}

          {baselineMode === "llm_api" ? (
            <button
              type="button"
              onClick={onMeasureLlm}
              disabled={isMeasuringLlm}
              className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
            >
              {isMeasuringLlm ? "Measuring via API…" : "Measure with LLM API"}
            </button>
          ) : (
            <span className="text-slate-400">Fixed vocabulary • 0% compute skipped</span>
          )}
        </div>

        {baselineMode === "llm_api" && llmError ? (
          <div className="mb-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {llmError}
          </div>
        ) : null}

        {baselineMode === "llm_api" && llmInspect ? (
          <div
            data-testid="llm-api-track-b"
            className="mb-2 grid grid-cols-2 gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 font-mono text-xs sm:grid-cols-4"
          >
            <div>
              <div className="font-sans text-[11px] text-slate-400">Provider &amp; Model</div>
              <div className="truncate font-semibold text-emerald-200">{llmInspect.model}</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">Real API Tokens</div>
              <div className="font-semibold text-white">{llmInspect.tokenCount} tokens</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">API Bytes / Token</div>
              <div className="font-semibold text-white">{llmInspect.bytesPerToken} B</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">API Round-Trip</div>
              <div className="font-semibold text-amber-200">
                {llmInspect.latencyMs} ms ({llmInspect.measurementKind === "count_tokens_api" ? "countTokens" : "prompt_tokens"})
              </div>
            </div>
          </div>
        ) : null}

        <div
          data-testid="bpe-tokens-track"
          className="flex flex-wrap gap-1.5 rounded-lg border border-slate-800 bg-[#0b0f17] p-3"
        >
          {result.bpeTokens.map((tok, idx) => (
            <span
              key={`${tok.tokenIndex}-${tok.startByte}`}
              data-testid="bpe-token-pill"
              title={`Token #${tok.tokenIndex} (id=${tok.tokenId}) | bytes [${tok.startByte}, ${tok.endByte})`}
              className={`inline-flex items-baseline gap-1 rounded border px-1.5 py-0.5 font-mono text-xs ${
                idx % 2 === 0
                  ? "border-slate-700 bg-slate-800/80 text-slate-200"
                  : "border-slate-700/80 bg-slate-900 text-slate-300"
              }`}
            >
              <span className="whitespace-pre-wrap">{tok.text || "·"}</span>
              <span className="text-[10px] text-slate-500">#{tok.tokenId}</span>
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}
