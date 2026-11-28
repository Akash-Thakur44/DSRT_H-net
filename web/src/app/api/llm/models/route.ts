import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";

import { fetchLiveProviderModels } from "@/lib/server/llm-client";
import { resolveProviderKey } from "@/lib/server/llm-key-store";

const ProviderSchema = z.enum(["gemini", "claude", "openai", "groq", "openrouter"]);

export async function GET(req: NextRequest) {
  const providerRaw = req.nextUrl.searchParams.get("provider") || "openrouter";
  const parsed = ProviderSchema.safeParse(providerRaw);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid provider parameter" }, { status: 400 });
  }
  const provider = parsed.data;
  const { apiKey } = await resolveProviderKey(provider);
  const result = await fetchLiveProviderModels({ provider, apiKey });
  return NextResponse.json({
    provider,
    models: result.models,
    source: result.source,
  });
}
