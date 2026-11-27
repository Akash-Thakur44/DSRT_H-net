import type { LlmProviderId } from "@/lib/llm-providers";

export interface ProviderVaultStatus {
  configured: boolean;
  source: "session" | "env" | "none";
  masked: string | null;
}

export type VaultStatusMap = Record<LlmProviderId, ProviderVaultStatus>;

export interface LlmInspectComparison {
  provider: LlmProviderId;
  providerLabel: string;
  model: string;
  evaluatedBytes: number;
  tokenCount: number;
  bytesPerToken: number;
  latencyMs: number;
  measurementKind: "count_tokens_api" | "api_prompt_tokens";
  cleanTokenCount?: number;
  cleanBytesPerToken?: number;
}

export interface LlmGenerateComparison {
  provider: LlmProviderId;
  providerLabel: string;
  model: string;
  outputText: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  latencyMs: number;
}
