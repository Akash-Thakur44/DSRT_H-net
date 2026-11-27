import { ShieldCheck } from "lucide-react";

import type { HnetInspectResult } from "@/contracts/hnet";
import type { LlmInspectComparison } from "@/lib/llm-types";

interface PerturbationDeltaCardProps {
  result: HnetInspectResult | null;
  llmInspect: LlmInspectComparison | null;
}

function formatDeltaPct(cleanVal: number, perturbedVal: number): string {
  if (cleanVal <= 0) return "+0.0%";
  const pct = ((perturbedVal - cleanVal) / cleanVal) * 100;
  const sign = pct >= 0 ? "+" : "";
  return `${sign}${pct.toFixed(1)}%`;
}

export function PerturbationDeltaCard({ result, llmInspect }: PerturbationDeltaCardProps) {
  if (!result || result.perturbationApplied === "none" || !result.cleanBaselineTelemetry) {
    return null;
  }

  const clean = result.cleanBaselineTelemetry;
  const perturbed = result.telemetry;
  const bpeDelta = formatDeltaPct(clean.bpeTokenCount, perturbed.bpeTokenCount);
  const hnetDelta = formatDeltaPct(clean.hnetChunkCount, perturbed.hnetChunkCount);

  const hasLlmDelta =
    llmInspect && typeof llmInspect.cleanTokenCount === "number" && llmInspect.cleanTokenCount > 0;
  const llmDelta = hasLlmDelta
    ? formatDeltaPct(llmInspect.cleanTokenCount!, llmInspect.tokenCount)
    : null;

  return (
    <section
      data-testid="perturbation-delta-card"
      aria-labelledby="delta-heading"
      className="rounded-xl border border-amber-500/40 bg-amber-500/5 p-4 shadow-sm sm:p-5"
    >
      <div className="flex items-start gap-2.5">
        <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-amber-300" aria-hidden="true" />
        <div className="flex-1">
          <h2 id="delta-heading" className="text-base font-semibold text-amber-100">
            3. Perturbation Resilience Delta ({result.perturbationApplied})
          </h2>
          <p className="mt-0.5 text-xs text-amber-200/80">
            Clean baseline vs. perturbed input evaluated side-by-side.
          </p>

          <div className={`mt-3 grid grid-cols-1 gap-3 ${hasLlmDelta ? "sm:grid-cols-3" : "sm:grid-cols-2"}`}>
            <div className="rounded-lg border border-slate-700 bg-[#0b0f17] p-3">
              <div className="text-xs font-medium text-slate-400">Standard BPE Token Inflation</div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="font-mono text-xl font-bold text-rose-300">{bpeDelta}</span>
                <span className="font-mono text-xs text-slate-300">
                  {clean.bpeTokenCount} → {perturbed.bpeTokenCount} tokens
                </span>
              </div>
            </div>

            {hasLlmDelta ? (
              <div className="rounded-lg border border-emerald-500/40 bg-[#0b0f17] p-3">
                <div className="text-xs font-medium text-emerald-300">
                  {llmInspect.providerLabel} API Token Inflation
                </div>
                <div className="mt-1 flex items-baseline justify-between">
                  <span className="font-mono text-xl font-bold text-rose-300">{llmDelta}</span>
                  <span className="font-mono text-xs text-slate-300">
                    {llmInspect.cleanTokenCount} → {llmInspect.tokenCount} tokens
                  </span>
                </div>
              </div>
            ) : null}

            <div className="rounded-lg border border-slate-700 bg-[#0b0f17] p-3">
              <div className="text-xs font-medium text-slate-400">H-Net Chunk Stability</div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="font-mono text-xl font-bold text-emerald-300">{hnetDelta}</span>
                <span className="font-mono text-xs text-slate-300">
                  {clean.hnetChunkCount} → {perturbed.hnetChunkCount} chunks
                </span>
              </div>
            </div>
          </div>

          <div className="mt-3">
            <div className="mb-1 text-xs font-medium text-slate-300">
              Surviving H-Net Semantic Chunks Under Perturbation:
            </div>
            <div className="flex flex-wrap gap-1.5">
              {result.hnetChunks.slice(0, 24).map((chunk) => (
                <span
                  key={chunk.chunkIndex}
                  className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-xs text-emerald-100"
                >
                  {chunk.text || "·"}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
