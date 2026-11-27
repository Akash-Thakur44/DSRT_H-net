"use client";

import { Cpu, Globe, Play, Square, Terminal } from "lucide-react";

import type { HnetGenerateByteEvent, HnetGenerateDone, HnetInspectResult } from "@/contracts/hnet";
import { LLM_PROVIDERS, type LlmProviderId } from "@/lib/llm-providers";
import type { LlmGenerateComparison } from "@/lib/llm-types";
import { GENERATION_PREFIX_PRESETS } from "@/lib/presets";

interface AutocompletionPanelProps {
  prefix: string;
  maxNewBytes: number;
  temperature: number;
  isGenerating: boolean;
  loadProgress: { file: string; progress: number } | null;
  streamEvents: HnetGenerateByteEvent[];
  doneSummary: HnetGenerateDone | null;
  selectedProvider: LlmProviderId;
  selectedModel: string;
  isGeneratingLlm: boolean;
  llmGenResult: LlmGenerateComparison | null;
  llmGenHnetAudit: HnetInspectResult | null;
  llmGenError: string | null;
  onPrefixChange: (next: string) => void;
  onMaxNewBytesChange: (next: number) => void;
  onTemperatureChange: (next: number) => void;
  onGenerate: () => void;
  onStop: () => void;
  onGenerateLlm: () => void;
}

export function AutocompletionPanel({
  prefix,
  maxNewBytes,
  temperature,
  isGenerating,
  loadProgress,
  streamEvents,
  doneSummary,
  selectedProvider,
  selectedModel,
  isGeneratingLlm,
  llmGenResult,
  llmGenHnetAudit,
  llmGenError,
  onPrefixChange,
  onMaxNewBytesChange,
  onTemperatureChange,
  onGenerate,
  onStop,
  onGenerateLlm,
}: AutocompletionPanelProps) {
  const providerLabel = LLM_PROVIDERS[selectedProvider].label;

  return (
    <section
      aria-labelledby="autocompletion-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="autocompletion-heading" className="text-base font-semibold text-white">
            5. Side-by-Side Execution: Local H-Net vs. External LLM API
          </h2>
          <p className="text-xs text-slate-400">
            Directly differentiates our local 17M byte-level H-Net (conditional compute skipping) from cloud BPE LLMs (0% dynamic layer bypass).
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 rounded border border-sky-400/40 bg-sky-500/15 px-2 py-0.5 text-sky-200">
            Main-Routed (b=1)
          </span>
          <span className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-slate-300">
            Outer-Only Bypass (b=0)
          </span>
        </div>
      </div>

      {/* Prefix presets */}
      <div className="mt-3 flex flex-wrap gap-2">
        {GENERATION_PREFIX_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => onPrefixChange(p.prefix)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-400"
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Prefix editor + sliders */}
      <div className="mt-3 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <label htmlFor="generate-prefix-input" className="mb-1 block text-xs font-medium text-slate-300">
            Shared Prompt / Prefix (max 512 bytes for local H-Net)
          </label>
          <textarea
            id="generate-prefix-input"
            rows={2}
            value={prefix}
            onChange={(e) => onPrefixChange(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#0b0f17] px-3 py-2 font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
          />
        </div>

        <div className="flex flex-col justify-between gap-2 rounded-lg border border-slate-800 bg-[#0b0f17] p-3">
          <div>
            <div className="flex justify-between text-xs text-slate-300">
              <label htmlFor="max-bytes-slider">Max Bytes</label>
              <span className="font-mono">{maxNewBytes}</span>
            </div>
            <input
              id="max-bytes-slider"
              type="range"
              min={32}
              max={150}
              value={maxNewBytes}
              onChange={(e) => onMaxNewBytesChange(Number(e.target.value))}
              className="mt-1 w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs text-slate-300">
              <label htmlFor="temp-slider">Temperature</label>
              <span className="font-mono">{temperature.toFixed(2)}</span>
            </div>
            <input
              id="temp-slider"
              type="range"
              min={0}
              max={1.2}
              step={0.05}
              value={temperature}
              onChange={(e) => onTemperatureChange(Number(e.target.value))}
              className="mt-1 w-full accent-sky-400"
            />
          </div>
        </div>
      </div>

      {/* Side-by-side execution cards */}
      <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* LEFT: Local H-Net Architecture Proof */}
        <div className="flex flex-col rounded-xl border border-sky-500/35 bg-[#0b0f17] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-sky-400" aria-hidden="true" />
              <div>
                <div className="text-xs font-semibold text-sky-200">
                  Local H-Net Prototype (DSRT-HNet-0.02B)
                </div>
                <div className="text-[11px] text-slate-400">
                  In-Browser INT8 ONNX • Conditional Main-Network Bypass
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onGenerate}
                disabled={isGenerating || prefix.length === 0}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                {isGenerating ? "Streaming…" : "Generate"}
              </button>

              <button
                type="button"
                onClick={onStop}
                disabled={!isGenerating}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Stop
              </button>
            </div>
          </div>

          {loadProgress && loadProgress.progress < 100 ? (
            <div
              data-testid="generate-load-progress"
              className="mt-2.5 flex items-center gap-2 text-xs text-slate-300"
            >
              <span className="truncate">Loading {loadProgress.file}…</span>
              <div className="h-2 w-32 overflow-hidden rounded-full bg-slate-800">
                <div className="h-full bg-sky-400 transition-all" style={{ width: `${loadProgress.progress}%` }} />
              </div>
            </div>
          ) : null}

          <div className="mt-3 flex-1 rounded-lg border border-slate-800 bg-[#121826] p-3">
            <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-slate-400">
              <Terminal className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              <span>Local Byte Stream ({streamEvents.length} bytes generated)</span>
            </div>

            <div
              data-testid="streamed-output-box"
              className="min-h-20 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-200"
            >
              <span className="text-slate-500">{prefix}</span>
              {streamEvents.map((ev) => (
                <span
                  key={ev.step}
                  data-testid={ev.routedToMain ? "stream-byte-routed" : "stream-byte-bypassed"}
                  title={`step ${ev.step} | byte 0x${ev.byteHex} | p=${ev.boundaryProb.toFixed(2)} | ${
                    ev.routedToMain ? "Main Network" : "Outer-Only Bypass"
                  } (${ev.stepLatencyMs.toFixed(1)} ms)`}
                  className={
                    ev.routedToMain
                      ? "mx-[0.5px] rounded bg-sky-500/25 px-0.5 text-sky-100 underline decoration-sky-400/70"
                      : "text-slate-200"
                  }
                >
                  {ev.textDelta || " "}
                </span>
              ))}
            </div>
          </div>

          {doneSummary ? (
            <div
              data-testid="generate-done-summary"
              className="mt-3 grid grid-cols-2 gap-2 rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 font-mono text-xs"
            >
              <div>
                <div className="font-sans text-[11px] text-slate-400">Generated Bytes</div>
                <div className="text-sm font-semibold text-white">
                  {doneSummary.totalBytesGenerated} {doneSummary.aborted ? "(stopped)" : ""}
                </div>
              </div>
              <div>
                <div className="font-sans text-[11px] text-slate-400">Main Calls / Total Bytes</div>
                <div className="text-sm font-semibold text-sky-300">
                  {doneSummary.mainNetworkInvocations} / {doneSummary.totalBytesProcessed}
                </div>
              </div>
              <div>
                <div className="font-sans text-[11px] text-slate-400">Avg Routed Latency</div>
                <div className="text-sm font-semibold text-amber-200">
                  {doneSummary.avgMainRoutedLatencyMs.toFixed(2)} ms
                </div>
              </div>
              <div>
                <div className="font-sans text-[11px] text-slate-400">Avg Bypassed Latency</div>
                <div className="text-sm font-semibold text-emerald-300">
                  {doneSummary.avgBypassedLatencyMs.toFixed(2)} ms
                </div>
              </div>
            </div>
          ) : null}
        </div>

        {/* RIGHT: Reference External LLM API (Clearly Differentiated) */}
        <div className="flex flex-col rounded-xl border border-emerald-500/35 bg-[#0b0f17] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              <div>
                <div className="text-xs font-semibold text-emerald-200">
                  Reference Cloud LLM ({providerLabel})
                </div>
                <div className="truncate font-mono text-[11px] text-slate-400">
                  {selectedModel} • Static BPE • 0% Layer Bypass
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={onGenerateLlm}
              disabled={isGeneratingLlm || prefix.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              {isGeneratingLlm ? "Calling API…" : `Run ${providerLabel} API`}
            </button>
          </div>

          {llmGenError ? (
            <div className="mt-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {llmGenError}
            </div>
          ) : null}

          <div className="mt-3 flex-1 rounded-lg border border-slate-800 bg-[#121826] p-3">
            <div className="mb-1.5 text-[11px] font-medium text-slate-400">
              Cloud BPE LLM Continuation (Coherent Production Baseline)
            </div>
            <div
              data-testid="llm-api-output-box"
              className="min-h-20 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-200"
            >
              {llmGenResult ? (
                <>
                  <span className="text-slate-500">{prefix}</span>
                  <span>{llmGenResult.outputText}</span>
                </>
              ) : (
                <span className="font-sans text-slate-500">
                  Click &ldquo;Run {providerLabel} API&rdquo; to compare coherent cloud BPE generation (full-stack Transformer per token) against local H-Net dynamic compute routing.
                </span>
              )}
            </div>
          </div>

          {llmGenResult ? (
            <div className="mt-3 space-y-2">
              <div className="grid grid-cols-3 gap-2 rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 font-mono text-xs">
                <div>
                  <div className="font-sans text-[11px] text-slate-400">API Tokens (In+Out)</div>
                  <div className="text-sm font-semibold text-white">
                    {llmGenResult.promptTokens} + {llmGenResult.completionTokens}
                  </div>
                </div>
                <div>
                  <div className="font-sans text-[11px] text-slate-400">API Latency</div>
                  <div className="text-sm font-semibold text-amber-200">{llmGenResult.latencyMs} ms</div>
                </div>
                <div>
                  <div className="font-sans text-[11px] text-slate-400">Dynamic Bypass</div>
                  <div className="text-sm font-semibold text-rose-300">0.0% (Static BPE)</div>
                </div>
              </div>

              {llmGenHnetAudit ? (
                <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs text-sky-100">
                  <strong>H-Net Audit on this LLM output:</strong> Running local{" "}
                  <code className="font-mono">hnet_inspect.int8.onnx</code> on these{" "}
                  {llmGenHnetAudit.telemetry.totalBytes} bytes groups them into{" "}
                  <strong>{llmGenHnetAudit.telemetry.hnetChunkCount} dynamic chunks</strong>, bypassing the Main Network on{" "}
                  <strong>{llmGenHnetAudit.telemetry.mainBypassPercent.toFixed(1)}%</strong> of bytes!
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
