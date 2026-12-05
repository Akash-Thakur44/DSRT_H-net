"use client";

import { useState } from "react";
import { Activity, BarChart3, ChevronDown, ChevronRight, RefreshCw } from "lucide-react";

import type { HnetTelemetry, TrainingMetricPoint } from "@/contracts/hnet";
import type { LlmInspectComparison } from "@/lib/llm-types";
import { SHOWCASE_PRESETS } from "@/lib/presets";

interface TelemetryPanelProps {
  telemetry: HnetTelemetry | null;
  llmInspect: LlmInspectComparison | null;
  presetBenchmarks: Record<string, HnetTelemetry>;
  isBenchmarking: boolean;
  trainingMetrics: TrainingMetricPoint[];
  onBenchmarkAll: () => void;
}

export function TelemetryPanel({
  telemetry,
  llmInspect,
  presetBenchmarks,
  isBenchmarking,
  trainingMetrics,
  onBenchmarkAll,
}: TelemetryPanelProps) {
  const [showChart, setShowChart] = useState(false);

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

  // Build SVG coordinates for training convergence chart
  const chartWidth = 640;
  const chartHeight = 190;
  const padX = 44;
  const padY = 20;
  const plotW = chartWidth - padX * 2;
  const plotH = chartHeight - padY * 2;

  const pts =
    trainingMetrics.length > 0
      ? trainingMetrics
      : [{ step: 0, trainBytesSeen: 0, valBpb: 8.0, observedCompressionRatio: 0.2 }];
  const maxStep = Math.max(1, pts[pts.length - 1].step);
  const bpbValues = pts.map((p) => p.valBpb);
  const minBpb = Math.max(0, Math.floor(Math.min(...bpbValues) * 10) / 10 - 0.2);
  const maxBpb = Math.max(minBpb + 0.5, Math.ceil(Math.max(...bpbValues) * 10) / 10);

  const bpbPath = pts
    .map((p, idx) => {
      const x = padX + (p.step / maxStep) * plotW;
      const y = padY + ((maxBpb - p.valBpb) / Math.max(0.01, maxBpb - minBpb)) * plotH;
      return `${idx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(" ");

  const compPath = pts
    .map((p, idx) => {
      const x = padX + (p.step / maxStep) * plotW;
      const clampedComp = Math.min(1, Math.max(0, p.observedCompressionRatio));
      const y = padY + (1 - clampedComp) * plotH;
      return `${idx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <section
      aria-labelledby="telemetry-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="telemetry-heading" className="text-base font-semibold text-white">
            Adaptive Compute Telemetry &amp; Cross-Language Tax
          </h2>
          <p className="text-xs text-slate-400">
            Sequence compression, Transformer steps avoided, and multi-language token overhead compared against standard tokenization.
          </p>
        </div>
        {telemetry ? (
          <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-300">
            <Activity className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            {telemetry.inferenceLatencyMs.toFixed(1)} ms local pass
          </span>
        ) : null}
      </div>

      {/* 4 clean KPI cards */}
      {telemetry ? (
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">H-Net Chunks vs. {refLabel}</div>
            <div data-testid="kpi-chunks-vs-bpe" className="mt-1 font-mono text-xl font-bold text-white">
              {telemetry.hnetChunkCount}{" "}
              <span className="text-sm font-normal text-slate-400">vs. {refTokenCount}</span>
            </div>
            <div className={`mt-1 text-xs ${refRatio >= 1 ? "text-emerald-300" : "text-slate-400"}`}>
              {refRatio >= 1
                ? `${refRatio.toFixed(2)}× fewer Transformer steps`
                : `${bypassPct.toFixed(0)}% heavy compute bypassed`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0b0f17] p-3.5">
            <div className="text-xs text-slate-400">
              Density (Bytes / Step)
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-white">
              {telemetry.bytesPerChunk.toFixed(2)}B{" "}
              <span className="text-sm font-normal text-slate-400">vs. {refBytesPerToken.toFixed(2)}B</span>
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {telemetry.totalBytes} UTF-8 bytes evaluated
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
              <span>{telemetry.mainNetworkSteps} main steps</span>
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
      ) : null}

      {/* Cross-language & code comparison table */}
      <div className="mt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wide text-slate-300 uppercase">
            Cross-Language &amp; Format Compression Benchmark
          </h3>
          <button
            type="button"
            onClick={onBenchmarkAll}
            disabled={isBenchmarking}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-sky-400 disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${isBenchmarking ? "animate-spin" : ""}`} aria-hidden="true" />
            {isBenchmarking ? "Benchmarking…" : "Benchmark All Presets"}
          </button>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#0b0f17]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/80 text-slate-400">
              <tr>
                <th className="px-3 py-2 font-medium">Workload</th>
                <th className="px-3 py-2 font-medium">Bytes</th>
                <th className="px-3 py-2 font-medium">H-Net Chunks</th>
                <th className="px-3 py-2 font-medium">BPE Tokens</th>
                <th className="px-3 py-2 font-medium">Compression Gain</th>
                <th className="px-3 py-2 font-medium">Compute Bypassed</th>
                <th className="px-3 py-2 font-medium">Est. FLOP Savings</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 font-mono">
              {SHOWCASE_PRESETS.map((preset) => {
                const row = presetBenchmarks[preset.id];
                const gain =
                  row && row.hnetChunkCount > 0 ? row.bpeTokenCount / row.hnetChunkCount : 0;
                return (
                  <tr key={preset.id} className="text-slate-200">
                    <td className="px-3 py-2 font-sans font-medium text-slate-100">{preset.label}</td>
                    <td className="px-3 py-2">{row ? row.totalBytes : "—"}</td>
                    <td className="px-3 py-2 text-sky-300">{row ? row.hnetChunkCount : "—"}</td>
                    <td className="px-3 py-2 text-amber-300">{row ? row.bpeTokenCount : "—"}</td>
                    <td className={`px-3 py-2 ${gain >= 1 ? "text-emerald-300" : "text-slate-400"}`}>
                      {row ? `${gain.toFixed(2)}×` : "—"}
                    </td>
                    <td className="px-3 py-2 text-emerald-300">
                      {row ? `${row.mainBypassPercent.toFixed(1)}%` : "—"}
                    </td>
                    <td className="px-3 py-2">{row ? `${row.estimatedComputeSavingsPercent.toFixed(1)}%` : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Expandable Training Convergence Chart */}
      <div className="mt-4">
        <button
          type="button"
          aria-expanded={showChart}
          onClick={() => setShowChart((v) => !v)}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-slate-200"
        >
          {showChart ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <BarChart3 className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
          Training Convergence Curve ({pts[pts.length - 1].step} steps • valBpb {pts[pts.length - 1].valBpb.toFixed(2)})
        </button>

        {showChart ? (
          <div
            data-testid="training-convergence-chart"
            className="mt-2 rounded-lg border border-slate-800 bg-[#0b0f17] p-3"
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <span>
                <span className="mr-3 inline-flex items-center gap-1.5 text-sky-300">
                  <span className="h-2 w-2 rounded-full bg-sky-400" />
                  Validation BPB (left axis)
                </span>
                <span className="inline-flex items-center gap-1.5 text-emerald-300">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  Compression Ratio F (right axis)
                </span>
              </span>
              <span className="font-mono">
                {pts.length} checkpoints • step {pts[pts.length - 1].step}
              </span>
            </div>

            <svg
              viewBox={`0 0 ${chartWidth} ${chartHeight}`}
              className="h-44 w-full overflow-visible"
              role="img"
              aria-label="Training validation bits-per-byte and compression ratio convergence chart"
            >
              {[0, 0.5, 1].map((frac) => {
                const y = padY + frac * plotH;
                const bpbVal = (maxBpb - frac * (maxBpb - minBpb)).toFixed(1);
                const compVal = (1 - frac).toFixed(2);
                return (
                  <g key={frac}>
                    <line x1={padX} y1={y} x2={chartWidth - padX} y2={y} stroke="#1e293b" strokeWidth="1" />
                    <text x={padX - 6} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10">
                      {bpbVal}
                    </text>
                    <text x={chartWidth - padX + 6} y={y + 4} textAnchor="start" fill="#34d399" fontSize="10">
                      {compVal}
                    </text>
                  </g>
                );
              })}

              <path d={bpbPath} fill="none" stroke="#38bdf8" strokeWidth="2.5" strokeLinecap="round" />
              <path
                d={compPath}
                fill="none"
                stroke="#34d399"
                strokeWidth="2"
                strokeDasharray="5 4"
                strokeLinecap="round"
              />
            </svg>
          </div>
        ) : null}
      </div>
    </section>
  );
}
