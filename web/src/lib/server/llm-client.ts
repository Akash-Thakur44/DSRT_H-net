import type { LlmProviderId } from "@/lib/llm-providers";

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
          : rawText.slice(0, 240);
    throw new Error(`${providerLabel} API (${res.status}): ${detail}`);
  }
  return parsed;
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
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:countTokens`;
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
      model,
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

  // OpenAI / Groq / OpenRouter: measure real server-side prompt_tokens via minimal completion
  const endpoint = getOpenAiCompatEndpoint(provider);
  const res = await fetch(endpoint, {
    method: "POST",
    headers: buildOpenAiCompatHeaders(provider, apiKey),
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: text }],
      max_tokens: 1,
      temperature: 0,
    }),
  });
  const data = await parseJsonOrThrow(res, provider);
  const usage = (data.usage ?? {}) as Record<string, unknown>;
  return {
    provider,
    model,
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
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`;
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
      model,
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
      model,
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
      max_tokens: maxTokens,
      temperature,
    }),
  });
  const data = await parseJsonOrThrow(res, provider);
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
    model,
    outputText,
    promptTokens,
    completionTokens,
    totalTokens,
    latencyMs: Number((performance.now() - t0).toFixed(2)),
  };
}
