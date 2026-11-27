import { Sparkles } from "lucide-react";

import type { PerturbationKind } from "@/contracts/hnet";
import { SHOWCASE_PRESETS } from "@/lib/presets";
import { MAX_INSPECT_BYTES } from "@/lib/telemetry";

const PERTURBATION_LABELS: Array<{ value: PerturbationKind; label: string }> = [
  { value: "none", label: "None" },
  { value: "remove_spaces", label: "Remove Spaces" },
  { value: "random_case", label: "Random Case" },
  { value: "uppercase", label: "Uppercase" },
  { value: "drop_chars", label: "Drop Chars" },
  { value: "repeat_chars", label: "Repeat Chars" },
];

interface ComposerPanelProps {
  text: string;
  byteLength: number;
  activePresetId: string | null;
  perturbation: PerturbationKind;
  isAnalyzing: boolean;
  onTextChange: (next: string) => void;
  onSelectPreset: (presetId: string) => void;
  onSelectPerturbation: (kind: PerturbationKind) => void;
  onAnalyze: () => void;
}

export function ComposerPanel({
  text,
  byteLength,
  activePresetId,
  perturbation,
  isAnalyzing,
  onTextChange,
  onSelectPreset,
  onSelectPerturbation,
  onAnalyze,
}: ComposerPanelProps) {
  const overLimit = byteLength > MAX_INSPECT_BYTES;

  return (
    <section
      aria-labelledby="composer-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="composer-heading" className="text-base font-semibold text-white">
            1. Input Composer, Presets &amp; Perturbation Bar
          </h2>
          <p className="text-xs text-slate-400">
            Raw UTF-8 bytes are passed directly to Outer Encoder E⁰ and Dynamic Router without BPE preprocessing.
          </p>
        </div>
        <span
          data-testid="byte-counter"
          className={`rounded-md border px-2.5 py-1 font-mono text-xs ${
            overLimit
              ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
              : "border-slate-700 bg-slate-900 text-slate-300"
          }`}
        >
          {Math.min(byteLength, MAX_INSPECT_BYTES)} / {MAX_INSPECT_BYTES} bytes
          {overLimit ? ` (truncated from ${byteLength})` : ""}
        </span>
      </div>

      {/* Presets */}
      <div className="mt-3 flex flex-wrap gap-2" role="group" aria-label="Language and code presets">
        {SHOWCASE_PRESETS.map((preset) => {
          const active = activePresetId === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onSelectPreset(preset.id)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                active
                  ? "border-sky-400 bg-sky-500/20 text-sky-100"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white"
              }`}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      {/* Textarea */}
      <div className="mt-3">
        <label htmlFor="hnet-input-textarea" className="sr-only">
          UTF-8 text input for dynamic chunk inspection
        </label>
        <textarea
          id="hnet-input-textarea"
          rows={3}
          value={text}
          onChange={(e) => onTextChange(e.target.value)}
          placeholder="Type English prose, Python/JSON code, or Hindi/Bengali/Chinese UTF-8 text..."
          className="w-full rounded-lg border border-slate-700 bg-[#0b0f17] px-3 py-2.5 font-mono text-sm text-slate-100 placeholder-slate-500 focus:border-sky-400 focus:outline-none"
        />
      </div>

      {/* Perturbation bar + Analyze CTA */}
      <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Perturbation toggles">
          <span className="mr-1 text-xs font-medium text-slate-400">Perturbation:</span>
          {PERTURBATION_LABELS.map((item) => {
            const active = perturbation === item.value;
            return (
              <button
                key={item.value}
                type="button"
                aria-pressed={active}
                onClick={() => onSelectPerturbation(item.value)}
                className={`rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? "border-amber-400 bg-amber-500/20 text-amber-100"
                    : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onAnalyze}
          disabled={isAnalyzing || text.trim().length === 0}
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
          {isAnalyzing ? "Analyzing…" : "Analyze Chunks"}
        </button>
      </div>
    </section>
  );
}
