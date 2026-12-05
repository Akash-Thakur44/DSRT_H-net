import { ArrowUpRight, Cpu } from "lucide-react";

import type { ModelManifest } from "@/contracts/hnet";
import type { RuntimeMode } from "@/lib/hnet-client";

interface HeaderBarProps {
  mode: RuntimeMode;
  manifest: ModelManifest;
  inspectReady: boolean;
}

export function HeaderBar({ mode, manifest, inspectReady }: HeaderBarProps) {
  const mainSiteUrl = process.env.NEXT_PUBLIC_MAIN_SITE_URL;
  const firstSha = Object.values(manifest.sha256)[0];
  const shortSha = firstSha ? firstSha.slice(0, 8) : "local";
  const paramsM = (manifest.parameterCount / 1_000_000).toFixed(1);
  const inspectSizeBytes = manifest.fileSizes["hnet_inspect.int8.onnx"] ?? manifest.totalOnnxBytes;
  const inspectSizeMb = (inspectSizeBytes / (1024 * 1024)).toFixed(1);

  return (
    <header className="border-b border-slate-800 bg-[#0f1522]">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-semibold tracking-tight text-white sm:text-xl">
              DSRT AI — Noitra V5 Dynamic Token Compression
            </h1>
            <span
              data-testid="runtime-mode-badge"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                mode === "onnx"
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
                  : "border-sky-400/40 bg-sky-500/15 text-sky-200"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  mode === "onnx"
                    ? inspectReady
                      ? "bg-emerald-400"
                      : "animate-pulse bg-amber-400"
                    : "bg-sky-400"
                }`}
              />
              {mode === "onnx"
                ? inspectReady
                  ? "In-Browser ONNX INT8 • Running Locally"
                  : "Loading ONNX Runtime…"
                : "Fixture Mode"}
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-slate-300 sm:text-sm">
            Tokenizer-free byte-level Dynamic Chunking engine running locally via WebAssembly. Compresses English, code, and multilingual text into fewer Transformer steps than fixed BPE tokenizers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            data-testid="model-metadata-pill"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs text-slate-200"
          >
            <Cpu className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            <span>{paramsM}M Params</span>
            <span className="text-slate-500">•</span>
            <span>{inspectSizeMb} MB INT8</span>
            <span className="text-slate-500">•</span>
            <code className="font-mono text-sky-300">{shortSha}</code>
          </div>

          {mainSiteUrl ? (
            <a
              href={mainSiteUrl}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-100 transition hover:border-sky-400 hover:text-white"
            >
              Back to Noitra V4
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          ) : null}
        </div>
      </div>
    </header>
  );
}
