"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { AutocompletionPanel } from "@/components/AutocompletionPanel";
import { ChunkVisualizerPanel } from "@/components/ChunkVisualizerPanel";
import { ComposerPanel } from "@/components/ComposerPanel";
import { HeaderBar } from "@/components/HeaderBar";
import { InvestorOverviewBar } from "@/components/InvestorOverviewBar";
import { LlmApiPanel } from "@/components/LlmApiPanel";
import { PerturbationDeltaCard } from "@/components/PerturbationDeltaCard";
import { TelemetryPanel } from "@/components/TelemetryPanel";
import type {
  HnetGenerateByteEvent,
  HnetGenerateDone,
  HnetInspectResult,
  HnetTelemetry,
  ModelManifest,
  PerturbationKind,
  TrainingMetricPoint,
} from "@/contracts/hnet";
import { FIXTURE_MANIFEST, FIXTURE_TRAINING_METRICS } from "@/lib/fixture";
import { getRuntimeMode, HnetClient } from "@/lib/hnet-client";
import { LLM_PROVIDERS, type LlmModelOption, type LlmProviderId } from "@/lib/llm-providers";
import type {
  LlmGenerateComparison,
  LlmInspectComparison,
  VaultStatusMap,
} from "@/lib/llm-types";
import { GENERATION_PREFIX_PRESETS, SHOWCASE_PRESETS } from "@/lib/presets";

const utf8Encoder = new TextEncoder();

export default function HomePage() {
  const mode = useMemo(() => getRuntimeMode(), []);
  const clientRef = useRef<HnetClient | null>(null);

  const [manifest, setManifest] = useState<ModelManifest>(FIXTURE_MANIFEST);
  const [trainingMetrics, setTrainingMetrics] = useState<TrainingMetricPoint[]>(FIXTURE_TRAINING_METRICS);
  const [inspectReady, setInspectReady] = useState(mode === "fixture");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activePresetId, setActivePresetId] = useState<string | null>(SHOWCASE_PRESETS[0].id);
  const [text, setText] = useState<string>(SHOWCASE_PRESETS[0].text);
  const [perturbation, setPerturbation] = useState<PerturbationKind>("none");
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [inspectResult, setInspectResult] = useState<HnetInspectResult | null>(null);
  const [presetBenchmarks, setPresetBenchmarks] = useState<Record<string, HnetTelemetry>>({});
  const [isBenchmarking, setIsBenchmarking] = useState(false);

  // LLM API baseline & side-by-side state (keys stored server-side via /api/llm/keys)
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

  // Generation state (Left: Local H-Net, Right: Reference LLM API)
  const [genPrefix, setGenPrefix] = useState(GENERATION_PREFIX_PRESETS[0].prefix);
  const [maxNewBytes, setMaxNewBytes] = useState(64);
  const [temperature, setTemperature] = useState(0.7);
  const [isGenerating, setIsGenerating] = useState(false);
  const [loadProgress, setLoadProgress] = useState<{ file: string; progress: number } | null>(null);
  const [streamEvents, setStreamEvents] = useState<HnetGenerateByteEvent[]>([]);
  const [doneSummary, setDoneSummary] = useState<HnetGenerateDone | null>(null);

  const [isGeneratingLlm, setIsGeneratingLlm] = useState(false);
  const [llmGenResult, setLlmGenResult] = useState<LlmGenerateComparison | null>(null);
  const [llmGenHnetAudit, setLlmGenHnetAudit] = useState<HnetInspectResult | null>(null);
  const [llmGenError, setLlmGenError] = useState<string | null>(null);

  const byteLength = useMemo(() => utf8Encoder.encode(text).length, [text]);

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
    ) => {
      if (!targetText.trim()) return;
      let activeProvider = overrideProvider ?? selectedProvider;
      let activeModel = overrideModel ?? selectedModel;

      // Auto-save unsaved draft key if the user pasted a key and clicked run directly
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
        setLlmInspect(data as LlmInspectComparison);
      } catch (err) {
        setLlmInspectError(err instanceof Error ? err.message : String(err));
      } finally {
        setIsMeasuringLlm(false);
      }
    },
    [apiKeyDraft, saveKeyInternal, selectedModel, selectedProvider],
  );

  const handleSaveKey = useCallback(
    async (provider: LlmProviderId, apiKey: string) => {
      const saved = await saveKeyInternal(provider, apiKey);
      if (saved.ok && text.trim()) {
        await measureWithLlmApi(text, perturbation, saved.modelToUse, provider);
      }
    },
    [measureWithLlmApi, perturbation, saveKeyInternal, text],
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

  const runInspect = useCallback(
    async (targetText: string, targetPerturb: PerturbationKind, presetId: string | null) => {
      const client = clientRef.current;
      if (!client || targetText.trim().length === 0) return;
      setIsAnalyzing(true);
      setErrorMsg(null);
      try {
        const res = await client.inspect({ text: targetText, perturbation: targetPerturb, seed: 42 });
        setInspectResult(res);
        setInspectReady(true);
        if (presetId && targetPerturb === "none") {
          setPresetBenchmarks((prev) => ({ ...prev, [presetId]: res.telemetry }));
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setIsAnalyzing(false);
      }
    },
    [],
  );

  const runBenchmarkAll = useCallback(async () => {
    const client = clientRef.current;
    if (!client) return;
    setIsBenchmarking(true);
    try {
      const updates: Record<string, HnetTelemetry> = {};
      for (const preset of SHOWCASE_PRESETS) {
        const res = await client.inspect({ text: preset.text, perturbation: "none", seed: 42 });
        updates[preset.id] = res.telemetry;
      }
      setPresetBenchmarks((prev) => ({ ...prev, ...updates }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsBenchmarking(false);
    }
  }, []);

  useEffect(() => {
    const client = new HnetClient(mode, (prog) => {
      if (prog.stage === "generate") {
        setLoadProgress({ file: prog.file, progress: prog.progress });
      }
    });
    clientRef.current = client;

    let cancelled = false;
    (async () => {
      try {
        void refreshVaultStatus();
        const info = await client.init();
        if (cancelled) return;
        setManifest(info.manifest);
        setTrainingMetrics(info.trainingMetrics);
        await runInspect(SHOWCASE_PRESETS[0].text, "none", SHOWCASE_PRESETS[0].id);
        if (!cancelled) {
          await runBenchmarkAll();
        }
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
  }, [mode, refreshVaultStatus, runBenchmarkAll, runInspect]);

  const handleSelectPreset = (presetId: string) => {
    const found = SHOWCASE_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setActivePresetId(found.id);
    setText(found.text);
    void runInspect(found.text, perturbation, found.id);
    if (baselineMode === "llm_api" && (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4)) {
      void measureWithLlmApi(found.text, perturbation);
    }
  };

  const handleSelectPerturbation = (kind: PerturbationKind) => {
    setPerturbation(kind);
    void runInspect(text, kind, activePresetId);
    if (baselineMode === "llm_api" && (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4)) {
      void measureWithLlmApi(text, kind);
    }
  };

  const handleAnalyzeClick = () => {
    void runInspect(text, perturbation, activePresetId);
    if (baselineMode === "llm_api" && (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4)) {
      void measureWithLlmApi(text, perturbation);
    }
  };

  const handleGenerate = async () => {
    const client = clientRef.current;
    if (!client || isGenerating) return;
    setIsGenerating(true);
    setStreamEvents([]);
    setDoneSummary(null);
    setErrorMsg(null);
    try {
      const summary = await client.generate({
        prefix: genPrefix,
        maxNewBytes,
        temperature,
        topK: 32,
        onByte: (ev) => {
          setStreamEvents((prev) => [...prev, ev]);
        },
      });
      setDoneSummary(summary);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGenerating(false);
    }
  };

  const handleGenerateLlm = async () => {
    if (isGeneratingLlm || !genPrefix.trim()) return;
    let activeModel = selectedModel;
    if (apiKeyDraft.trim().length >= 4) {
      const saved = await saveKeyInternal(selectedProvider, apiKeyDraft.trim());
      if (saved.ok) {
        setApiKeyDraft("");
        activeModel = saved.modelToUse;
      }
    }

    setIsGeneratingLlm(true);
    setLlmGenError(null);
    setLlmGenHnetAudit(null);
    try {
      const res = await fetch("/api/llm/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: selectedProvider,
          model: activeModel,
          prefix: genPrefix,
          maxTokens: Math.max(32, Math.min(256, maxNewBytes)),
          temperature,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "LLM API generation failed");
      }
      const genRes = data as LlmGenerateComparison;
      setLlmGenResult(genRes);

      if (genRes.outputText.trim() && clientRef.current) {
        const audit = await clientRef.current.inspect({
          text: genRes.outputText,
          perturbation: "none",
          seed: 42,
        });
        setLlmGenHnetAudit(audit);
      }
    } catch (err) {
      setLlmGenError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGeneratingLlm(false);
    }
  };

  const handleStop = () => {
    clientRef.current?.abortGenerate();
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

        <InvestorOverviewBar
          inspectResult={inspectResult}
          presetBenchmarks={presetBenchmarks}
        />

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
              if (vaultStatus?.[selectedProvider]?.configured || apiKeyDraft.trim().length >= 4) {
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
          presetBenchmarks={presetBenchmarks}
          isBenchmarking={isBenchmarking}
          trainingMetrics={trainingMetrics}
          onBenchmarkAll={() => void runBenchmarkAll()}
        />

        <AutocompletionPanel
          prefix={genPrefix}
          maxNewBytes={maxNewBytes}
          temperature={temperature}
          isGenerating={isGenerating}
          loadProgress={loadProgress}
          streamEvents={streamEvents}
          doneSummary={doneSummary}
          selectedProvider={selectedProvider}
          selectedModel={selectedModel}
          isGeneratingLlm={isGeneratingLlm}
          llmGenResult={llmGenResult}
          llmGenHnetAudit={llmGenHnetAudit}
          llmGenError={llmGenError}
          onPrefixChange={setGenPrefix}
          onMaxNewBytesChange={setMaxNewBytes}
          onTemperatureChange={setTemperature}
          onGenerate={() => void handleGenerate()}
          onStop={handleStop}
          onGenerateLlm={() => void handleGenerateLlm()}
        />
      </main>
    </div>
  );
}
