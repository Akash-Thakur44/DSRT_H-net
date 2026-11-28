import { LLM_PROVIDERS, type LlmModelOption, type LlmProviderId } from "@/lib/llm-providers";

export interface ProviderTokenCountResult {
  provider: LlmProviderId;
  model: string;
  tokenCount: number;
  latencyMs: number;
  measurementKind: "count_tokens_api" | "api_prompt_tokens";
}

export interface ProviderGenerateResult {
  provider: LlmProviderId;
  model: string;
  outputText: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  latencyMs: number;
}

function getOpenAiCompatEndpoint(provider: "openai" | "groq" | "openrouter"): string {
  if (provider === "openai") return "https://api.openai.com/v1/chat/completions";
  if (provider === "groq") return "https://api.groq.com/openai/v1/chat/completions";
  return "https://openrouter.ai/api/v1/chat/completions";
}

function buildOpenAiCompatHeaders(
  provider: "openai" | "groq" | "openrouter",
  apiKey: string,
): Record<string, string> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${apiKey}`,
    "Content-Type": "application/json",
  };
  if (provider === "openrouter") {
    headers["HTTP-Referer"] = "https://noitra-v5-hnet-preview.local";
    headers["X-Title"] = "DSRT AI Noitra V5 H-Net Preview";
  }
  return headers;
}

async function parseJsonOrThrow(res: Response, providerLabel: string): Promise<Record<string, unknown>> {
  const rawText = await res.text();
  let parsed: Record<string, unknown> = {};
  try {
    parsed = JSON.parse(rawText) as Record<string, unknown>;
  } catch {
    if (!res.ok) {
      throw new Error(`${providerLabel} API error (${res.status}): ${rawText.slice(0, 240)}`);
    }
    throw new Error(`${providerLabel} returned non-JSON response (${res.status})`);
  }

  if (!res.ok) {
    const errObj = parsed.error as Record<string, unknown> | string | undefined;
    const detail =
      typeof errObj === "string"
        ? errObj
        : typeof errObj?.message === "string"
          ? errObj.message
          : typeof parsed.message === "string"
            ? parsed.message
            : rawText.slice(0, 240);
    throw new Error(`${providerLabel} API (${res.status}): ${detail}`);
  }
  return parsed;
}

export async function fetchLiveProviderModels(params: {
  provider: LlmProviderId;
  apiKey: string | null;
}): Promise<{ models: LlmModelOption[]; source: "live_api" | "fallback" }> {
  const { provider, apiKey } = params;
  const fallback = LLM_PROVIDERS[provider].models;

  try {
    if (provider === "openrouter") {
      const headers: Record<string, string> = {};
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
      const res = await fetch("https://openrouter.ai/api/v1/models", { headers });
      if (!res.ok) return { models: fallback, source: "fallback" };
      const data = (await res.json()) as {
        data?: Array<{ id?: string; name?: string; pricing?: { prompt?: string } }>;
      };
      const items = data.data ?? [];
      const freeModels: LlmModelOption[] = [];
      const popularPaid: LlmModelOption[] = [];
      for (const m of items) {
        if (!m.id) continue;
        const isFree = m.id === "openrouter/free" || m.id.endsWith(":free");
        if (isFree) {
          freeModels.push({
            id: m.id,
            label: `${m.name || m.id} (Free)`,
            isFree: true,
            inputPer1MUsd: 0,
          });
        } else if (
          m.id === "openai/gpt-4o-mini" ||
          m.id === "google/gemini-2.5-flash" ||
          m.id === "anthropic/claude-haiku-4.5" ||
          m.id === "meta-llama/llama-3.3-70b-instruct"
        ) {
          const pricePerTok = Number(m.pricing?.prompt ?? 0);
          popularPaid.push({
            id: m.id,
            label: m.name || m.id,
            isFree: false,
            inputPer1MUsd: Number((pricePerTok * 1_000_000).toFixed(3)),
          });
        }
      }
      // Put openrouter/free at the top
      freeModels.sort((a, b) => (a.id === "openrouter/free" ? -1 : b.id === "openrouter/free" ? 1 : a.id.localeCompare(b.id)));
      const combined = [...freeModels, ...popularPaid];
      return combined.length > 0 ? { models: combined, source: "live_api" } : { models: fallback, source: "fallback" };
    }

    if (!apiKey) {
      return { models: fallback, source: "fallback" };
    }

    if (provider === "gemini") {
      const res = await fetch("https://generativelanguage.googleapis.com/v1beta/models?pageSize=100", {
        headers: { "x-goog-api-key": apiKey },
      });
      if (!res.ok) return { models: fallback, source: "fallback" };
      const data = (await res.json()) as {
        models?: Array<{ name?: string; displayName?: string; supportedGenerationMethods?: string[] }>;
      };
      const live = (data.models ?? [])
        .filter(
          (m) =>
            m.name?.startsWith("models/gemini") &&
            (m.supportedGenerationMethods?.includes("generateContent") ?? false),
        )
        .map((m) => ({
          id: m.name!.replace(/^models\//, ""),
          label: m.displayName || m.name!.replace(/^models\//, ""),
        }));
      return live.length > 0 ? { models: live, source: "live_api" } : { models: fallback, source: "fallback" };
    }

    if (provider === "claude") {
      const res = await fetch("https://api.anthropic.com/v1/models", {
        headers: {
          "x-api-key": apiKey,
          "anthropic-version": "2023-06-01",
        },
      });
      if (!res.ok) return { models: fallback, source: "fallback" };
      const data = (await res.json()) as {
        data?: Array<{ id?: string; display_name?: string }>;
      };
      const live = (data.data ?? [])
        .filter((m) => Boolean(m.id))
        .map((m) => ({
          id: m.id!,
          label: m.display_name || m.id!,
        }));
      return live.length > 0 ? { models: live, source: "live_api" } : { models: fallback, source: "fallback" };
    }

    if (provider === "openai" || provider === "groq") {
      const url =
        provider === "openai"
          ? "https://api.openai.com/v1/models"
          : "https://api.groq.com/openai/v1/models";
      const res = await fetch(url, {
        headers: { Authorization: `Bearer ${apiKey}` },
      });
      if (!res.ok) return { models: fallback, source: "fallback" };
      const data = (await res.json()) as { data?: Array<{ id?: string }> };
      const ids = (data.data ?? [])
        .map((m) => m.id || "")
        .filter((id) => {
          if (!id) return false;
          if (provider === "openai") {
            return (
              (id.startsWith("gpt-") || id.startsWith("o1") || id.startsWith("o3") || id.startsWith("o4")) &&
              !id.includes("audio") &&
              !id.includes("realtime") &&
              !id.includes("transcribe") &&
              !id.includes("tts") &&
              !id.includes("image")
            );
          }
          return !id.includes("whisper") && !id.includes("guard") && !id.includes("tts");
        })
        .sort();
      const live = ids.slice(0, 40).map((id) => ({ id, label: id }));
      return live.length > 0 ? { models: live, source: "live_api" } : { models: fallback, source: "fallback" };
    }
  } catch {
    return { models: fallback, source: "fallback" };
  }

  return { models: fallback, source: "fallback" };
}

export async function measureProviderTokens(params: {
  provider: LlmProviderId;
  model: string;
  apiKey: string;
  text: string;
}): Promise<ProviderTokenCountResult> {
  const { provider, model, apiKey, text } = params;
  const t0 = performance.now();

  if (provider === "gemini") {
    const cleanModel = model.replace(/^models\//, "");
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(cleanModel)}:countTokens`;
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text }] }],
      }),
    });
    const data = await parseJsonOrThrow(res, "Gemini");
    return {
      provider,
      model: cleanModel,
      tokenCount: Number(data.totalTokens ?? 0),
      latencyMs: Number((performance.now() - t0).toFixed(2)),
      measurementKind: "count_tokens_api",
    };
  }

  if (provider === "claude") {
    const res = await fetch("https://api.anthropic.com/v1/messages/count_tokens", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: text }],
      }),
    });
    const data = await parseJsonOrThrow(res, "Claude");
    return {
      provider,
      model,
      tokenCount: Number(data.input_tokens ?? 0),
      latencyMs: Number((performance.now() - t0).toFixed(2)),
      measurementKind: "count_tokens_api",
    };
  }

  // OpenAI / Groq / OpenRouter: use max_tokens >= 16 so reasoning/free models never reject max_tokens=1
  const endpoint = getOpenAiCompatEndpoint(provider);
  const res = await fetch(endpoint, {
    method: "POST",
    headers: buildOpenAiCompatHeaders(provider, apiKey),
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: "Reply with OK." },
        { role: "user", content: text },
      ],
      max_tokens: 16,
      temperature: 0,
    }),
  });
  const data = await parseJsonOrThrow(res, LLM_PROVIDERS[provider].label);
  const usage = (data.usage ?? {}) as Record<string, unknown>;
  return {
    provider,
    model: typeof data.model === "string" && data.model ? data.model : model,
    tokenCount: Number(usage.prompt_tokens ?? 0),
    latencyMs: Number((performance.now() - t0).toFixed(2)),
    measurementKind: "api_prompt_tokens",
  };
}

export async function generateWithProvider(params: {
  provider: LlmProviderId;
  model: string;
  apiKey: string;
  prefix: string;
  maxTokens: number;
  temperature: number;
}): Promise<ProviderGenerateResult> {
  const { provider, model, apiKey, prefix, maxTokens, temperature } = params;
  const t0 = performance.now();
  const prompt = `Continue the following text or code naturally without repeating the prefix:\n\n${prefix}`;

  if (provider === "gemini") {
    const cleanModel = model.replace(/^models\//, "");
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(cleanModel)}:generateContent`;
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: {
          maxOutputTokens: maxTokens,
          temperature,
        },
      }),
    });
    const data = await parseJsonOrThrow(res, "Gemini");
    const candidates = (data.candidates ?? []) as Array<{
      content?: { parts?: Array<{ text?: string }> };
    }>;
    const outputText =
      candidates[0]?.content?.parts?.map((p) => p.text ?? "").join("") ?? "";
    const usage = (data.usageMetadata ?? {}) as Record<string, unknown>;
    const promptTokens = Number(usage.promptTokenCount ?? 0);
    const completionTokens = Number(usage.candidatesTokenCount ?? 0);
    const totalTokens = Number(usage.totalTokenCount ?? promptTokens + completionTokens);
    return {
      provider,
      model: cleanModel,
      outputText,
      promptTokens,
      completionTokens,
      totalTokens,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  if (provider === "claude") {
    const res = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({
        model,
        max_tokens: maxTokens,
        temperature: Math.min(1, Math.max(0, temperature)),
        messages: [{ role: "user", content: prompt }],
      }),
    });
    const data = await parseJsonOrThrow(res, "Claude");
    const blocks = (data.content ?? []) as Array<{ type?: string; text?: string }>;
    const outputText = blocks
      .filter((b) => b.type === "text")
      .map((b) => b.text ?? "")
      .join("");
    const usage = (data.usage ?? {}) as Record<string, unknown>;
    const promptTokens = Number(usage.input_tokens ?? 0);
    const completionTokens = Number(usage.output_tokens ?? 0);
    return {
      provider,
      model: typeof data.model === "string" && data.model ? data.model : model,
      outputText,
      promptTokens,
      completionTokens,
      totalTokens: promptTokens + completionTokens,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const endpoint = getOpenAiCompatEndpoint(provider);
  const res = await fetch(endpoint, {
    method: "POST",
    headers: buildOpenAiCompatHeaders(provider, apiKey),
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      max_tokens: Math.max(32, maxTokens),
      temperature,
    }),
  });
  const data = await parseJsonOrThrow(res, LLM_PROVIDERS[provider].label);
  const choices = (data.choices ?? []) as Array<{
    message?: { content?: string | null; reasoning?: string | null };
  }>;
  const msg = choices[0]?.message;
  const outputText = (msg?.content ?? msg?.reasoning ?? "").toString();
  const usage = (data.usage ?? {}) as Record<string, unknown>;
  const promptTokens = Number(usage.prompt_tokens ?? 0);
  const completionTokens = Number(usage.completion_tokens ?? 0);
  const totalTokens = Number(usage.total_tokens ?? promptTokens + completionTokens);
  return {
    provider,
    model: typeof data.model === "string" && data.model ? data.model : model,
    outputText,
    promptTokens,
    completionTokens,
    totalTokens,
    latencyMs: Number((performance.now() - t0).toFixed(2)),
  };
}
