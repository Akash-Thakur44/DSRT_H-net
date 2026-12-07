"use client";

import { Activity, Trash2 } from "lucide-react";

import type { HnetTelemetry } from "@/contracts/hnet";
import type { LlmInspectComparison } from "@/lib/llm-types";

export interface LiveSessionRun {
  id: string;
  label: string;
  preview: string;
  totalBytes: number;
  dsrtChunks: number;
  baselineTokens: number;
  baselineLabel: string;
  compressionGain: number;
  bypassPercent: number;
  computeSavingsPercent: number;
  latencyMs: number;
}

interface TelemetryPanelProps {
  telemetry: HnetTelemetry | null;
  llmInspect: LlmInspectComparison | null;
  sessionRuns: LiveSessionRun[];
  onClearHistory: () => void;
}

export function TelemetryPanel({
  telemetry,
  llmInspect,
  sessionRuns,
  onClearHistory,
}: TelemetryPanelProps) {
  const mainPct =
    telemetry && telemetry.totalBytes > 0
      ? Number(((100 * telemetry.mainNetworkSteps) / telemetry.totalBytes).toFixed(1))
      : 0;
  const bypassPct = telemetry ? telemetry.mainBypassPercent : 0;

  const refTokenCount = llmInspect ? llmInspect.tokenCount : telemetry?.bpeTokenCount ?? 0;
  const refBytesPerToken = llmInspect ? llmInspect.bytesPerToken : telemetry?.bpeBytesPerToken ?? 0;
  const refLabel = llmInspect ? `${llmInspect.providerLabel} Tokens` : "BPE Tokens";
  const refRatio =
    telemetry && telemetry.mainNetworkSteps > 0
      ? refTokenCount / telemetry.mainNetworkSteps
      : 0;
  const densityDeltaPct =
    telemetry && refBytesPerToken > 0
      ? Math.round(((telemetry.bytesPerChunk - refBytesPerToken) / refBytesPerToken) * 100)
      : 0;

  return (
    <section
      aria-labelledby="telemetry-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="telemetry-heading" className="text-base font-semibold text-white">
            Compression Performance &amp; Savings
          </h2>
          <p className="text-xs text-slate-400">
            Live numbers computed directly from your active input—comparing DSRT-TC-01 chunks against standard tokenization.
          </p>
        </div>
        {telemetry ? (
          <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-300">
            <Activity className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            {telemetry.inferenceLatencyMs.toFixed(1)} ms real-time pass
          </span>
        ) : null}
      </div>

      {/* 4 clean executive KPI cards */}
      {telemetry ? (
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">DSRT-TC-01 vs. {refLabel}</div>
            <div data-testid="kpi-chunks-vs-bpe" className="mt-1 font-mono text-xl font-bold text-white">
              {telemetry.hnetChunkCount}{" "}
              <span className="text-sm font-normal text-slate-400">vs. {refTokenCount}</span>
            </div>
            <div className={`mt-1 text-xs ${refRatio >= 1 ? "text-emerald-300" : "text-slate-400"}`}>
              {refRatio >= 1
                ? `${refRatio.toFixed(2)}× fewer tokens needed`
                : `${bypassPct.toFixed(0)}% compute still skipped`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">Bytes Packed per Unit</div>
            <div className="mt-1 font-mono text-xl font-bold text-white">
              {telemetry.bytesPerChunk.toFixed(2)}B{" "}
              <span className="text-sm font-normal text-slate-400">vs. {refBytesPerToken.toFixed(2)}B</span>
            </div>
            <div className={`mt-1 text-xs ${densityDeltaPct >= 0 ? "text-sky-300" : "text-slate-400"}`}>
              {densityDeltaPct >= 0
                ? `+${densityDeltaPct}% more bytes per unit`
                : `${telemetry.totalBytes} total UTF-8 bytes`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">Heavy Compute Bypassed</div>
            <div data-testid="kpi-bypass-percent" className="mt-1 font-mono text-xl font-bold text-emerald-300">
              {bypassPct.toFixed(1)}%
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800" aria-hidden="true">
              <div className="flex h-full w-full">
                <div className="bg-emerald-400" style={{ width: `${bypassPct}%` }} />
                <div className="bg-sky-400" style={{ width: `${mainPct}%` }} />
              </div>
            </div>
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>{telemetry.encoderOnlyBytes} bytes skipped</span>
              <span>{telemetry.mainNetworkSteps} active steps</span>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">Estimated Compute Savings</div>
            <div data-testid="kpi-compute-savings" className="mt-1 font-mono text-xl font-bold text-sky-300">
              {telemetry.estimatedComputeSavingsPercent.toFixed(1)}%
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {llmInspect
                ? `API ${llmInspect.latencyMs} ms vs ${telemetry.inferenceLatencyMs.toFixed(1)} ms local`
                : `Measured in ${telemetry.inferenceLatencyMs.toFixed(1)} ms`}
            </div>
          </div>
        </div>
      ) : (
        <div className="mt-4 rounded-lg border border-slate-800 bg-[#0b0f17] p-4 text-xs text-slate-400">
          No active measurement yet. Enter text above and click <strong className="text-slate-200">Compress &amp; Compare</strong> to view live compression savings.
        </div>
      )}

      {/* Real-time Session Comparison Table (populated strictly from live runs) */}
      <div className="mt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wide text-slate-300 uppercase">
            Live Comparison Log ({sessionRuns.length})
          </h3>
          {sessionRuns.length > 0 ? (
            <button
              type="button"
              onClick={onClearHistory}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-rose-400 hover:text-rose-200"
            >
              <Trash2 className="h-3 w-3" aria-hidden="true" />
              Clear Log
            </button>
          ) : null}
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#0b0f17]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/80 text-slate-400">
              <tr>
                <th className="px-3 py-2 font-medium">Input</th>
                <th className="px-3 py-2 font-medium">Bytes</th>
                <th className="px-3 py-2 font-medium">DSRT-TC-01</th>
                <th className="px-3 py-2 font-medium">Baseline</th>
                <th className="px-3 py-2 font-medium">Compression</th>
                <th className="px-3 py-2 font-medium">Compute Saved</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 font-mono">
              {sessionRuns.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-3 py-4 text-center font-sans text-xs text-slate-500">
                    Each real-time analysis you run appears here automatically.
                  </td>
                </tr>
              ) : (
                sessionRuns.map((row) => (
                  <tr key={row.id} data-testid="live-comparison-row" className="text-slate-200">
                    <td className="max-w-[220px] truncate px-3 py-2 font-sans text-slate-100" title={row.preview}>
                      <span className="mr-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-sky-300">
                        {row.label}
                      </span>
                      {row.preview}
                    </td>
                    <td className="px-3 py-2">{row.totalBytes}</td>
                    <td className="px-3 py-2 text-sky-300">{row.dsrtChunks} chunks</td>
                    <td className="px-3 py-2 text-amber-300">
                      {row.baselineTokens} ({row.baselineLabel})
                    </td>
                    <td className={`px-3 py-2 ${row.compressionGain >= 1 ? "text-emerald-300" : "text-slate-400"}`}>
                      {row.compressionGain.toFixed(2)}×
                    </td>
                    <td className="px-3 py-2 text-emerald-300">
                      {row.computeSavingsPercent.toFixed(1)}%
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
