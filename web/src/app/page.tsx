"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ChunkVisualizerPanel } from "@/components/ChunkVisualizerPanel";
import { ComposerPanel } from "@/components/ComposerPanel";
import { HeaderBar } from "@/components/HeaderBar";
import { LlmApiPanel } from "@/components/LlmApiPanel";
import { PerturbationDeltaCard } from "@/components/PerturbationDeltaCard";
import { TelemetryPanel, type LiveSessionRun } from "@/components/TelemetryPanel";
import type {
  HnetInspectResult,
  ModelManifest,
  PerturbationKind,
} from "@/contracts/hnet";
import { FIXTURE_MANIFEST } from "@/lib/fixture";
import { getRuntimeMode, HnetClient } from "@/lib/hnet-client";
import { LLM_PROVIDERS, type LlmModelOption, type LlmProviderId } from "@/lib/llm-providers";
import type { LlmInspectComparison, VaultStatusMap } from "@/lib/llm-types";
import { SHOWCASE_PRESETS } from "@/lib/presets";

const utf8Encoder = new TextEncoder();

export default function HomePage() {
  const mode = useMemo(() => getRuntimeMode(), []);
  const clientRef = useRef<HnetClient | null>(null);
  const inspectSeqRef = useRef(0);

  const [manifest, setManifest] = useState<ModelManifest>(FIXTURE_MANIFEST);
  const [inspectReady, setInspectReady] = useState(mode === "fixture");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Start clean with zero pre-filled text or pre-calculated results
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [text, setText] = useState<string>("");
  const [perturbation, setPerturbation] = useState<PerturbationKind>("none");
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [inspectResult, setInspectResult] = useState<HnetInspectResult | null>(null);
  const [sessionRuns, setSessionRuns] = useState<LiveSessionRun[]>([]);

  // LLM API baseline state (keys stored server-side via /api/llm/keys)
  const [baselineMode, setBaselineMode] = useState<"local_bpe" | "llm_api">("local_bpe");
  const [selectedProvider, setSelectedProvider] = useState<LlmProviderId>("openrouter");
  const [selectedModel, setSelectedModel] = useState<string>(LLM_PROVIDERS.openrouter.defaultModel);
  const [providerModels, setProviderModels] = useState<Partial<Record<LlmProviderId, LlmModelOption[]>>>({});
  const [modelSourceMap, setModelSourceMap] = useState<Partial<Record<LlmProviderId, "live_api" | "fallback">>>({});
  const [isLoadingModels, setIsLoadingModels] = useState(false);

  const [vaultStatus, setVaultStatus] = useState<VaultStatusMap | null>(null);
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [isSavingKey, setIsSavingKey] = useState(false);
  const [keyMessage, setKeyMessage] = useState<string | null>(null);
  const [llmInspect, setLlmInspect] = useState<LlmInspectComparison | null>(null);
  const [isMeasuringLlm, setIsMeasuringLlm] = useState(false);
  const [llmInspectError, setLlmInspectError] = useState<string | null>(null);

  const byteLength = useMemo(() => utf8Encoder.encode(text).length, [text]);

  const recordLiveRun = useCallback(
    (res: HnetInspectResult, presetId: string | null, llmData: LlmInspectComparison | null) => {
      const preset = presetId ? SHOWCASE_PRESETS.find((p) => p.id === presetId) : null;
      const label = preset ? preset.shortLabel : res.perturbationApplied !== "none" ? res.perturbationApplied : "Custom";
      const baselineTokens = llmData ? llmData.tokenCount : res.telemetry.bpeTokenCount;
      const baselineLabel = llmData ? llmData.providerLabel : "BPE";
      const gain =
        res.telemetry.hnetChunkCount > 0 ? baselineTokens / res.telemetry.hnetChunkCount : 0;

      const entry: LiveSessionRun = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        label,
        preview: res.evaluatedText,
        totalBytes: res.telemetry.totalBytes,
        dsrtChunks: res.telemetry.hnetChunkCount,
        baselineTokens,
        baselineLabel,
        compressionGain: gain,
        bypassPercent: res.telemetry.mainBypassPercent,
        computeSavingsPercent: res.telemetry.estimatedComputeSavingsPercent,
        latencyMs: res.telemetry.inferenceLatencyMs,
      };

      setSessionRuns((prev) => {
        const filtered = prev.filter(
          (item) => !(item.preview === entry.preview && item.baselineLabel === entry.baselineLabel),
        );
        return [entry, ...filtered].slice(0, 12);
      });
    },
    [],
  );

  const refreshVaultStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/llm/keys");
      if (res.ok) {
        const data = (await res.json()) as { providers: VaultStatusMap };
        setVaultStatus(data.providers);
      }
    } catch {
      // Static export or offline mode
    }
  }, []);

  const refreshModelsForProvider = useCallback(
    async (provider: LlmProviderId, keepCurrentModel = true) => {
      setIsLoadingModels(true);
      try {
        const res = await fetch(`/api/llm/models?provider=${encodeURIComponent(provider)}`);
        if (!res.ok) return;
        const data = (await res.json()) as {
          models: LlmModelOption[];
          source: "live_api" | "fallback";
        };
        if (Array.isArray(data.models) && data.models.length > 0) {
          setProviderModels((prev) => ({ ...prev, [provider]: data.models }));
          setModelSourceMap((prev) => ({ ...prev, [provider]: data.source }));
          if (!keepCurrentModel || !data.models.some((m) => m.id === selectedModel)) {
            setSelectedModel(data.models[0].id);
          }
        }
      } catch {
        // Offline or static mode
      } finally {
        setIsLoadingModels(false);
      }
    },
    [selectedModel],
  );

  const saveKeyInternal = useCallback(
    async (provider: LlmProviderId, apiKey: string): Promise<{ ok: boolean; modelToUse: string }> => {
      setIsSavingKey(true);
      setKeyMessage(null);
      try {
        const res = await fetch("/api/llm/keys", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider, apiKey }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || "Failed to save key");
        }
        setVaultStatus(data.providers as VaultStatusMap);
        let modelToUse = selectedModel;
        if (Array.isArray(data.models) && data.models.length > 0) {
          const models = data.models as LlmModelOption[];
          setProviderModels((prev) => ({ ...prev, [provider]: models }));
          setModelSourceMap((prev) => ({
            ...prev,
            [provider]: (data.modelSource as "live_api" | "fallback") || "live_api",
          }));
          if (!models.some((m) => m.id === selectedModel)) {
            modelToUse = models[0].id;
            setSelectedModel(modelToUse);
          }
        }
        setKeyMessage(
          `Saved ${LLM_PROVIDERS[provider].label} key into server HttpOnly vault${
            data.modelSource === "live_api" ? " & refreshed live models" : ""
          }.`,
        );
        setBaselineMode("llm_api");
        return { ok: true, modelToUse };
      } catch (err) {
        setKeyMessage(err instanceof Error ? err.message : String(err));
        return { ok: false, modelToUse: selectedModel };
      } finally {
        setIsSavingKey(false);
      }
    },
    [selectedModel],
  );

  const measureWithLlmApi = useCallback(
    async (
      targetText: string,
      targetPerturb: PerturbationKind,
      overrideModel?: string,
      overrideProvider?: LlmProviderId,
      presetIdForLog?: string | null,
      latestLocalResult?: HnetInspectResult | null,
    ): Promise<LlmInspectComparison | null> => {
      if (!targetText.trim()) return null;
      const activeProvider = overrideProvider ?? selectedProvider;
      let activeModel = overrideModel ?? selectedModel;

      if (apiKeyDraft.trim().length >= 4) {
        const saved = await saveKeyInternal(activeProvider, apiKeyDraft.trim());
        if (saved.ok) {
          setApiKeyDraft("");
          activeModel = saved.modelToUse;
        }
      }

      setIsMeasuringLlm(true);
      setLlmInspectError(null);
      try {
        const res = await fetch("/api/llm/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider: activeProvider,
            model: activeModel,
            text: targetText,
            perturbation: targetPerturb,
            seed: 42,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || "LLM inspect failed");
        }
        const parsed = data as LlmInspectComparison;
        setLlmInspect(parsed);
        const localRes = latestLocalResult ?? inspectResult;
        if (localRes) {
          recordLiveRun(localRes, presetIdForLog ?? activePresetId, parsed);
        }
        return parsed;
      } catch (err) {
        setLlmInspectError(err instanceof Error ? err.message : String(err));
        return null;
      } finally {
        setIsMeasuringLlm(false);
      }
    },
    [activePresetId, apiKeyDraft, inspectResult, recordLiveRun, saveKeyInternal, selectedModel, selectedProvider],
  );

  const runInspect = useCallback(
    async (
      targetText: string,
      targetPerturb: PerturbationKind,
      presetId: string | null,
    ): Promise<HnetInspectResult | null> => {
      const client = clientRef.current;
      if (!client || targetText.trim().length === 0) return null;
      const seq = ++inspectSeqRef.current;
      setIsAnalyzing(true);
      setErrorMsg(null);
      try {
        const res = await client.inspect({ text: targetText, perturbation: targetPerturb, seed: 42 });
        if (seq !== inspectSeqRef.current) return null;
        setInspectResult(res);
        setInspectReady(true);
        recordLiveRun(res, presetId, null);
        return res;
      } catch (err) {
        if (seq !== inspectSeqRef.current) return null;
        setErrorMsg(err instanceof Error ? err.message : String(err));
        return null;
      } finally {
        if (seq === inspectSeqRef.current) {
          setIsAnalyzing(false);
        }
      }
    },
    [recordLiveRun],
  );

  const handleSaveKey = useCallback(
    async (provider: LlmProviderId, apiKey: string) => {
      const saved = await saveKeyInternal(provider, apiKey);
      if (saved.ok && text.trim()) {
        await measureWithLlmApi(text, perturbation, saved.modelToUse, provider, activePresetId);
      }
    },
    [activePresetId, measureWithLlmApi, perturbation, saveKeyInternal, text],
  );

  const handleDeleteKey = useCallback(async (provider: LlmProviderId) => {
    setIsSavingKey(true);
    setKeyMessage(null);
    try {
      const res = await fetch(`/api/llm/keys?provider=${encodeURIComponent(provider)}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to clear key");
      }
      setVaultStatus(data.providers as VaultStatusMap);
      setKeyMessage(`Cleared ${LLM_PROVIDERS[provider].label} key from server session vault.`);
      setLlmInspect(null);
    } catch (err) {
      setKeyMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsSavingKey(false);
    }
  }, []);

  useEffect(() => {
    const client = new HnetClient(mode);
    clientRef.current = client;

    let cancelled = false;
    (async () => {
      try {
        void refreshVaultStatus();
        const info = await client.init();
        if (cancelled) return;
        setManifest(info.manifest);
        // Mark runtime ready without running any pre-calculated filler inputs
        setInspectReady(true);
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();

    return () => {
      cancelled = true;
      client.dispose();
      clientRef.current = null;
    };
  }, [mode, refreshVaultStatus]);

  const triggerCombinedAnalysis = async (
    targetText: string,
    targetPerturb: PerturbationKind,
    presetId: string | null,
  ) => {
    const localRes = await runInspect(targetText, targetPerturb, presetId);
    if (
      localRes &&
      baselineMode === "llm_api" &&
      (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4)
    ) {
      await measureWithLlmApi(targetText, targetPerturb, undefined, undefined, presetId, localRes);
    }
  };

  const handleSelectPreset = (presetId: string) => {
    const found = SHOWCASE_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setActivePresetId(found.id);
    setText(found.text);
    void triggerCombinedAnalysis(found.text, perturbation, found.id);
  };

  const handleSelectPerturbation = (kind: PerturbationKind) => {
    setPerturbation(kind);
    if (text.trim()) {
      void triggerCombinedAnalysis(text, kind, activePresetId);
    }
  };

  const handleAnalyzeClick = () => {
    void triggerCombinedAnalysis(text, perturbation, activePresetId);
  };

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100">
      <HeaderBar mode={mode} manifest={manifest} inspectReady={inspectReady} />

      <main className="mx-auto flex max-w-7xl flex-col gap-5 px-4 py-6 sm:px-6">
        {errorMsg ? (
          <div
            role="alert"
            className="rounded-lg border border-rose-500/50 bg-rose-500/15 px-4 py-3 text-sm text-rose-100"
          >
            <strong>Runtime notice:</strong> {errorMsg}
          </div>
        ) : null}

        <LlmApiPanel
          baselineMode={baselineMode}
          selectedProvider={selectedProvider}
          selectedModel={selectedModel}
          availableModels={providerModels[selectedProvider] ?? LLM_PROVIDERS[selectedProvider].models}
          modelSource={modelSourceMap[selectedProvider] ?? "fallback"}
          isLoadingModels={isLoadingModels}
          vaultStatus={vaultStatus}
          apiKeyDraft={apiKeyDraft}
          isSavingKey={isSavingKey}
          keyMessage={keyMessage}
          onApiKeyDraftChange={setApiKeyDraft}
          onBaselineModeChange={(nextMode) => {
            setBaselineMode(nextMode);
            if (nextMode === "local_bpe") {
              setLlmInspectError(null);
            } else {
              void refreshModelsForProvider(selectedProvider, true);
              if (text.trim() && (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4)) {
                void measureWithLlmApi(text, perturbation);
              }
            }
          }}
          onProviderChange={(p) => {
            setSelectedProvider(p);
            setLlmInspect(null);
            setLlmInspectError(null);
            if (baselineMode === "llm_api") {
              void refreshModelsForProvider(p, false);
            }
          }}
          onModelChange={(m) => {
            setSelectedModel(m);
            setLlmInspect(null);
            setLlmInspectError(null);
          }}
          onRefreshModels={() => refreshModelsForProvider(selectedProvider, true)}
          onSaveKey={handleSaveKey}
          onDeleteKey={handleDeleteKey}
        />

        <ComposerPanel
          text={text}
          byteLength={byteLength}
          activePresetId={activePresetId}
          perturbation={perturbation}
          isAnalyzing={isAnalyzing}
          onTextChange={(next) => {
            setActivePresetId(null);
            setText(next);
          }}
          onSelectPreset={handleSelectPreset}
          onSelectPerturbation={handleSelectPerturbation}
          onAnalyze={handleAnalyzeClick}
        />

        <ChunkVisualizerPanel
          result={inspectResult}
          baselineMode={baselineMode}
          llmInspect={baselineMode === "llm_api" ? llmInspect : null}
          isMeasuringLlm={isMeasuringLlm}
          llmError={llmInspectError}
          onMeasureLlm={() => void measureWithLlmApi(text, perturbation)}
        />

        <PerturbationDeltaCard
          result={inspectResult}
          llmInspect={baselineMode === "llm_api" ? llmInspect : null}
        />

        <TelemetryPanel
          telemetry={inspectResult?.telemetry ?? null}
          llmInspect={baselineMode === "llm_api" ? llmInspect : null}
          sessionRuns={sessionRuns}
          onClearHistory={() => setSessionRuns([])}
        />
      </main>
    </div>
  );
}
