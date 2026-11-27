import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";

import { LLM_PROVIDERS } from "@/lib/llm-providers";
import { generateWithProvider } from "@/lib/server/llm-client";
import { resolveProviderKey } from "@/lib/server/llm-key-store";

const GenerateRequestSchema = z.object({
  provider: z.enum(["gemini", "claude", "openai", "groq", "openrouter"]),
  model: z.string().trim().min(1).max(160),
  prefix: z.string().min(1).max(2048),
  maxTokens: z.number().int().min(16).max(256).default(96),
  temperature: z.number().min(0).max(1.5).default(0.7),
});

export async function POST(req: NextRequest) {
  try {
    const body = GenerateRequestSchema.parse(await req.json());
    const { apiKey } = await resolveProviderKey(body.provider);
    if (!apiKey) {
      return NextResponse.json(
        {
          error: `No server-side API key saved for ${LLM_PROVIDERS[body.provider].label}. Enter your key in the LLM API Vault first.`,
        },
        { status: 400 },
      );
    }

    const result = await generateWithProvider({
      provider: body.provider,
      model: body.model,
      apiKey,
      prefix: body.prefix,
      maxTokens: body.maxTokens,
      temperature: body.temperature,
    });

    return NextResponse.json({
      ...result,
      providerLabel: LLM_PROVIDERS[body.provider].label,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to generate with LLM API";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
