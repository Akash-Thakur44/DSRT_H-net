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
    defaultModel: "meta-llama/llama-3.3-70b-instruct:free",
    models: [
      { id: "meta-llama/llama-3.3-70b-instruct:free", label: "Llama 3.3 70B Instruct (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "google/gemma-3-27b-it:free", label: "Gemma 3 27B IT (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "deepseek/deepseek-r1-0528:free", label: "DeepSeek R1 0528 (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "qwen/qwen-2.5-72b-instruct:free", label: "Qwen 2.5 72B Instruct (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "mistralai/mistral-small-3.1-24b-instruct:free", label: "Mistral Small 3.1 24B (Free)", isFree: true, inputPer1MUsd: 0 },
      { id: "openai/gpt-4o-mini", label: "OpenAI GPT-4o Mini (via OR)", inputPer1MUsd: 0.15 },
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
    defaultModel: "claude-3-5-haiku-latest",
    models: [
      { id: "claude-3-5-haiku-latest", label: "Claude 3.5 Haiku", inputPer1MUsd: 0.8 },
      { id: "claude-sonnet-4-20250514", label: "Claude Sonnet 4", inputPer1MUsd: 3.0 },
      { id: "claude-3-7-sonnet-latest", label: "Claude 3.7 Sonnet", inputPer1MUsd: 3.0 },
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
      { id: "gpt-4o", label: "GPT-4o", inputPer1MUsd: 2.5 },
      { id: "gpt-4.1-mini", label: "GPT-4.1 Mini", inputPer1MUsd: 0.4 },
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
      { id: "qwen-qwq-32b", label: "Qwen QwQ 32B", inputPer1MUsd: 0.29 },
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
