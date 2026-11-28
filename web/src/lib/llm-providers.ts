export type LlmProviderId = "gemini" | "claude" | "openai" | "groq" | "openrouter";

export interface LlmModelOption {
  id: string;
  label: string;
  isFree?: boolean;
  inputPer1MUsd?: number;
}

export interface LlmProviderMeta {
  id: LlmProviderId;
  label: string;
  envVarName: string;
  keyPlaceholder: string;
  supportsFreeTokenCount: boolean;
  defaultModel: string;
  models: LlmModelOption[];
}

export const LLM_PROVIDERS: Record<LlmProviderId, LlmProviderMeta> = {
  openrouter: {
    id: "openrouter",
    label: "OpenRouter",
    envVarName: "OPENROUTER_API_KEY",
    keyPlaceholder: "sk-or-v1-...",
    supportsFreeTokenCount: false,
    defaultModel: "openrouter/free",
    models: [
      { id: "openrouter/free", label: "OpenRouter Free Auto-Router (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "google/gemma-4-31b-it:free", label: "Google Gemma 4 31B (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "google/gemma-4-26b-a4b-it:free", label: "Google Gemma 4 26B A4B (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "nvidia/nemotron-3.5-lightning:free", label: "NVIDIA Nemotron 3.5 Lightning (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "nvidia/nemotron-3.5-super-vl:free", label: "NVIDIA Nemotron 3.5 Super VL (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "liquid/lfm-3-1.7b:free", label: "LiquidAI LFM3 1.7B (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "openai/gpt-4o-mini", label: "OpenAI GPT-4o Mini (Paid via OR)", inputPer1MUsd: 0.15 },
    ],
  },
  gemini: {
    id: "gemini",
    label: "Gemini",
    envVarName: "GEMINI_API_KEY",
    keyPlaceholder: "AIzaSy...",
    supportsFreeTokenCount: true,
    defaultModel: "gemini-2.5-flash",
    models: [
      { id: "gemini-2.5-flash", label: "Gemini 2.5 Flash", inputPer1MUsd: 0.15 },
      { id: "gemini-2.5-pro", label: "Gemini 2.5 Pro", inputPer1MUsd: 1.25 },
      { id: "gemini-2.0-flash", label: "Gemini 2.0 Flash", inputPer1MUsd: 0.1 },
    ],
  },
  claude: {
    id: "claude",
    label: "Claude (Anthropic)",
    envVarName: "ANTHROPIC_API_KEY",
    keyPlaceholder: "sk-ant-api03-...",
    supportsFreeTokenCount: true,
    defaultModel: "claude-haiku-4-5",
    models: [
      { id: "claude-haiku-4-5", label: "Claude Haiku 4.5", inputPer1MUsd: 1.0 },
      { id: "claude-sonnet-4-5", label: "Claude Sonnet 4.5", inputPer1MUsd: 3.0 },
      { id: "claude-haiku-5-5", label: "Claude Haiku 5.5", inputPer1MUsd: 1.0 },
      { id: "claude-sonnet-5-5", label: "Claude Sonnet 5.5", inputPer1MUsd: 3.0 },
    ],
  },
  openai: {
    id: "openai",
    label: "ChatGPT (OpenAI)",
    envVarName: "OPENAI_API_KEY",
    keyPlaceholder: "sk-proj-...",
    supportsFreeTokenCount: false,
    defaultModel: "gpt-4o-mini",
    models: [
      { id: "gpt-4o-mini", label: "GPT-4o Mini", inputPer1MUsd: 0.15 },
      { id: "gpt-4.1-mini", label: "GPT-4.1 Mini", inputPer1MUsd: 0.4 },
      { id: "gpt-4.1-nano", label: "GPT-4.1 Nano", inputPer1MUsd: 0.1 },
      { id: "gpt-4o", label: "GPT-4o", inputPer1MUsd: 2.5 },
    ],
  },
  groq: {
    id: "groq",
    label: "Groq",
    envVarName: "GROQ_API_KEY",
    keyPlaceholder: "gsk_...",
    supportsFreeTokenCount: false,
    defaultModel: "llama-3.3-70b-versatile",
    models: [
      { id: "llama-3.3-70b-versatile", label: "Llama 3.3 70B Versatile", inputPer1MUsd: 0.59 },
      { id: "llama-3.1-8b-instant", label: "Llama 3.1 8B Instant", inputPer1MUsd: 0.05 },
      { id: "qwen/qwen3-32b", label: "Qwen3 32B", inputPer1MUsd: 0.29 },
    ],
  },
};

export const LLM_PROVIDER_LIST: LlmProviderMeta[] = [
  LLM_PROVIDERS.openrouter,
  LLM_PROVIDERS.gemini,
  LLM_PROVIDERS.claude,
  LLM_PROVIDERS.openai,
  LLM_PROVIDERS.groq,
];
