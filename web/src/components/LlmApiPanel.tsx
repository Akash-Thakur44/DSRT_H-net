"use client";

import { useState } from "react";
import { CheckCircle2, KeyRound, Lock, RefreshCw, Trash2 } from "lucide-react";

import {
  LLM_PROVIDER_LIST,
  LLM_PROVIDERS,
  type LlmModelOption,
  type LlmProviderId,
} from "@/lib/llm-providers";
import type { VaultStatusMap } from "@/lib/llm-types";

interface LlmApiPanelProps {
  baselineMode: "local_bpe" | "llm_api";
  selectedProvider: LlmProviderId;
  selectedModel: string;
  availableModels: LlmModelOption[];
  modelSource: "live_api" | "fallback";
  isLoadingModels: boolean;
  vaultStatus: VaultStatusMap | null;
  apiKeyDraft: string;
  isSavingKey: boolean;
  keyMessage: string | null;
  onApiKeyDraftChange: (val: string) => void;
  onBaselineModeChange: (mode: "local_bpe" | "llm_api") => void;
  onProviderChange: (provider: LlmProviderId) => void;
  onModelChange: (model: string) => void;
  onRefreshModels: () => Promise<void>;
  onSaveKey: (provider: LlmProviderId, apiKey: string) => Promise<void>;
  onDeleteKey: (provider: LlmProviderId) => Promise<void>;
}

export function LlmApiPanel({
  baselineMode,
  selectedProvider,
  selectedModel,
  availableModels,
  modelSource,
  isLoadingModels,
  vaultStatus,
  apiKeyDraft,
  isSavingKey,
  keyMessage,
  onApiKeyDraftChange,
  onBaselineModeChange,
  onProviderChange,
  onModelChange,
  onRefreshModels,
  onSaveKey,
  onDeleteKey,
}: LlmApiPanelProps) {
  const [vaultOpen, setVaultOpen] = useState(false);
  const [useCustomModel, setUseCustomModel] = useState(false);

  const providerMeta = LLM_PROVIDERS[selectedProvider];
  const currentStatus = vaultStatus?.[selectedProvider];
  const models = availableModels.length > 0 ? availableModels : providerMeta.models;
  const isPresetModel = !useCustomModel && models.some((m) => m.id === selectedModel);

  const handleSave = async () => {
    if (!apiKeyDraft.trim()) return;
    await onSaveKey(selectedProvider, apiKeyDraft.trim());
    onApiKeyDraftChange("");
  };

  return (
    <section
      aria-labelledby="llm-api-heading"
      className="rounded-xl border border-slate-800 bg-[#121826] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="llm-api-heading" className="text-base font-semibold text-white">
            Baseline Comparison Engine (Offline BPE vs. Live LLM APIs)
          </h2>
          <p className="text-xs text-slate-400">
            Compare H-Net dynamically against real provider tokenizers &amp; models (OpenRouter Free, Gemini, Claude, ChatGPT, Groq). Keys stay server-side via{" "}
            <code className="font-mono text-sky-300">/api/llm/*</code>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-700 bg-[#0b0f17] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => onBaselineModeChange("local_bpe")}
              className={`rounded-md px-3 py-1 font-medium transition ${
                baselineMode === "local_bpe"
                  ? "bg-sky-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Offline cl100k_base
            </button>
            <button
              type="button"
              onClick={() => {
                onBaselineModeChange("llm_api");
                if (!currentStatus?.configured) {
                  setVaultOpen(true);
                }
              }}
              className={`rounded-md px-3 py-1 font-medium transition ${
                baselineMode === "llm_api"
                  ? "bg-emerald-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Live LLM API
            </button>
          </div>

          <button
            type="button"
            aria-expanded={vaultOpen}
            onClick={() => setVaultOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-400"
          >
            <KeyRound className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
            {vaultOpen ? "Hide API Key Vault" : "API Key Vault"}
          </button>
        </div>
      </div>

      {/* Provider & model picker */}
      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
        <div>
          <label htmlFor="llm-provider-select" className="mb-1 block text-xs font-medium text-slate-300">
            LLM Provider
          </label>
          <div id="llm-provider-select" className="flex flex-wrap gap-1.5" role="group" aria-label="LLM provider selection">
            {LLM_PROVIDER_LIST.map((p) => {
              const active = p.id === selectedProvider;
              const configured = vaultStatus?.[p.id]?.configured;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => {
                    setUseCustomModel(false);
                    onProviderChange(p.id);
                    onModelChange(p.defaultModel);
                    if (baselineMode === "llm_api" && !vaultStatus?.[p.id]?.configured) {
                      setVaultOpen(true);
                    }
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? "border-sky-400 bg-sky-500/20 text-sky-100"
                      : "border-slate-700 bg-[#0b0f17] text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <span>{p.label}</span>
                  {configured ? (
                    <CheckCircle2 className="h-3 w-3 text-emerald-400" aria-label="Key configured" />
                  ) : null}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between text-xs">
            <label htmlFor="llm-model-select" className="font-medium text-slate-300">
              Target Model ({providerMeta.label}){" "}
              <span className="text-[11px] text-slate-500">
                • {modelSource === "live_api" ? "Live API list" : "Preset list"}
              </span>
            </label>
            <button
              type="button"
              onClick={() => void onRefreshModels()}
              disabled={isLoadingModels}
              className="inline-flex items-center gap-1 text-[11px] text-sky-300 hover:text-sky-200 disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${isLoadingModels ? "animate-spin" : ""}`} aria-hidden="true" />
              {isLoadingModels ? "Refreshing…" : "Refresh Models"}
            </button>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <select
              id="llm-model-select"
              value={isPresetModel ? selectedModel : "__custom__"}
              onChange={(e) => {
                if (e.target.value === "__custom__") {
                  setUseCustomModel(true);
                } else {
                  setUseCustomModel(false);
                  onModelChange(e.target.value);
                }
              }}
              className="flex-1 rounded-lg border border-slate-700 bg-[#0b0f17] px-3 py-1.5 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
              <option value="__custom__">Custom model ID…</option>
            </select>

            {useCustomModel || !isPresetModel ? (
              <input
                type="text"
                aria-label="Custom model ID"
                value={selectedModel}
                onChange={(e) => onModelChange(e.target.value)}
                placeholder="e.g. openrouter/free or gemini-2.5-flash"
                className="flex-1 rounded-lg border border-slate-700 bg-[#0b0f17] px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            ) : null}
          </div>
        </div>
      </div>

      {/* Expandable server-side key vault */}
      {vaultOpen ? (
        <div
          data-testid="llm-api-vault"
          className="mt-4 rounded-lg border border-slate-700/80 bg-[#0b0f17] p-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <Lock className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
              Server-Side Key Vault — {providerMeta.label}
            </div>
            <span className="font-mono text-xs text-slate-400">
              {currentStatus?.configured
                ? `Saved (${currentStatus.source}): ${currentStatus.masked}`
                : "Not configured"}
            </span>
          </div>

          <p className="mt-1 text-[11px] text-slate-400">
            Keys are posted to <code className="font-mono">/api/llm/keys</code>, encrypted with AES-256-GCM into an{" "}
            <code className="font-mono">HttpOnly</code> server session cookie, and never stored in{" "}
            <code className="font-mono">localStorage</code> or returned to browser JavaScript.
          </p>

          <div className="mt-2.5 flex flex-col gap-2 sm:flex-row">
            <input
              type="password"
              aria-label={`${providerMeta.label} API Key`}
              value={apiKeyDraft}
              onChange={(e) => onApiKeyDraftChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && apiKeyDraft.trim().length >= 4) {
                  e.preventDefault();
                  void handleSave();
                }
              }}
              placeholder={`Enter ${providerMeta.label} API key (${providerMeta.keyPlaceholder})`}
              className="flex-1 rounded-lg border border-slate-700 bg-[#121826] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-sky-400 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handleSave()}
              disabled={isSavingKey || apiKeyDraft.trim().length < 4}
              className="rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
            >
              {isSavingKey ? "Saving…" : `Save ${providerMeta.label} Key`}
            </button>
            {currentStatus?.source === "session" ? (
              <button
                type="button"
                onClick={() => void onDeleteKey(selectedProvider)}
                disabled={isSavingKey}
                className="inline-flex items-center justify-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                Clear
              </button>
            ) : null}
          </div>

          {keyMessage ? (
            <div data-testid="llm-key-status-msg" className="mt-2 text-xs text-emerald-300">
              {keyMessage}
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
