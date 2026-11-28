import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";

import type { LlmProviderId } from "@/lib/llm-providers";
import { fetchLiveProviderModels } from "@/lib/server/llm-client";
import {
  getVaultStatusSummary,
  persistSessionVault,
  readSessionVault,
} from "@/lib/server/llm-key-store";

const ProviderSchema = z.enum(["gemini", "claude", "openai", "groq", "openrouter"]);

const SaveKeySchema = z.object({
  provider: ProviderSchema,
  apiKey: z.string().trim().min(4, "API key is too short").max(512),
});

function isHttpsRequest(req: NextRequest): boolean {
  return (
    req.nextUrl.protocol === "https:" ||
    req.headers.get("x-forwarded-proto") === "https"
  );
}

export async function GET() {
  const providers = await getVaultStatusSummary();
  return NextResponse.json({ providers });
}

export async function POST(req: NextRequest) {
  try {
    const body = SaveKeySchema.parse(await req.json());
    const { sessionId, keys } = await readSessionVault();
    keys[body.provider] = body.apiKey;

    const providers = await getVaultStatusSummary();
    // Reflect the newly saved key immediately in the response summary
    providers[body.provider] = {
      configured: true,
      source: "session",
      masked:
        body.apiKey.length <= 8
          ? "••••••••"
          : `${body.apiKey.slice(0, 4)}…${body.apiKey.slice(-4)}`,
    };

    const liveModels = await fetchLiveProviderModels({
      provider: body.provider,
      apiKey: body.apiKey,
    });

    const res = NextResponse.json({
      ok: true,
      providers,
      models: liveModels.models,
      modelSource: liveModels.source,
    });
    persistSessionVault(res, sessionId, keys, isHttpsRequest(req));
    return res;
  } catch (err) {
    const message = err instanceof Error ? err.message : "Invalid API key payload";
    return NextResponse.json({ error: message }, { status: 400 });
  }
}

export async function DELETE(req: NextRequest) {
  const providerRaw = req.nextUrl.searchParams.get("provider");
  const parsed = ProviderSchema.safeParse(providerRaw);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid provider parameter" }, { status: 400 });
  }
  const provider: LlmProviderId = parsed.data;
  const { sessionId, keys } = await readSessionVault();
  delete keys[provider];

  const envKey =
    provider === "gemini"
      ? process.env.GEMINI_API_KEY
      : provider === "claude"
        ? process.env.ANTHROPIC_API_KEY
        : provider === "openai"
          ? process.env.OPENAI_API_KEY
          : provider === "groq"
            ? process.env.GROQ_API_KEY
            : process.env.OPENROUTER_API_KEY;

  const providers = await getVaultStatusSummary();
  providers[provider] = envKey?.trim()
    ? {
        configured: true,
        source: "env",
        masked: `${envKey.trim().slice(0, 4)}…${envKey.trim().slice(-4)}`,
      }
    : { configured: false, source: "none", masked: null };

  const res = NextResponse.json({ ok: true, providers });
  persistSessionVault(res, sessionId, keys, isHttpsRequest(req));
  return res;
}
