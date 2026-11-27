import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";

import { PerturbationIntensitySchema, PerturbationKindSchema } from "@/contracts/hnet";
import { LLM_PROVIDERS } from "@/lib/llm-providers";
import { applyPerturbation } from "@/lib/perturb";
import { measureProviderTokens } from "@/lib/server/llm-client";
import { resolveProviderKey } from "@/lib/server/llm-key-store";
import { encodeUtf8Capped, MAX_INSPECT_BYTES } from "@/lib/telemetry";

const InspectRequestSchema = z.object({
  provider: z.enum(["gemini", "claude", "openai", "groq", "openrouter"]),
  model: z.string().trim().min(1).max(160),
  text: z.string().min(1).max(8192),
  perturbation: PerturbationKindSchema.default("none"),
  seed: z.number().int().default(42),
  intensity: PerturbationIntensitySchema.default("default"),
});

export async function POST(req: NextRequest) {
  try {
    const body = InspectRequestSchema.parse(await req.json());
    const { apiKey } = await resolveProviderKey(body.provider);
    if (!apiKey) {
      return NextResponse.json(
        {
          error: `No server-side API key saved for ${LLM_PROVIDERS[body.provider].label}. Enter your key in the LLM API Vault first.`,
        },
        { status: 400 },
      );
    }

    const { truncatedText: cleanText, bytes: cleanBytes } = encodeUtf8Capped(
      body.text,
      MAX_INSPECT_BYTES,
    );
    const perturbedRaw = applyPerturbation(cleanText, body.perturbation, body.seed, body.intensity);
    const { truncatedText: evaluatedText, bytes: evalBytes } = encodeUtf8Capped(
      perturbedRaw,
      MAX_INSPECT_BYTES,
    );

    const evalMeasurement = await measureProviderTokens({
      provider: body.provider,
      model: body.model,
      apiKey,
      text: evaluatedText,
    });

    let cleanTokenCount: number | undefined;
    let cleanBytesPerToken: number | undefined;
    if (body.perturbation !== "none") {
      const cleanMeasurement = await measureProviderTokens({
        provider: body.provider,
        model: body.model,
        apiKey,
        text: cleanText,
      });
      cleanTokenCount = cleanMeasurement.tokenCount;
      cleanBytesPerToken = Number(
        (cleanBytes.length / Math.max(1, cleanMeasurement.tokenCount)).toFixed(2),
      );
    }

    return NextResponse.json({
      provider: body.provider,
      providerLabel: LLM_PROVIDERS[body.provider].label,
      model: body.model,
      evaluatedBytes: evalBytes.length,
      tokenCount: evalMeasurement.tokenCount,
      bytesPerToken: Number((evalBytes.length / Math.max(1, evalMeasurement.tokenCount)).toFixed(2)),
      latencyMs: evalMeasurement.latencyMs,
      measurementKind: evalMeasurement.measurementKind,
      cleanTokenCount,
      cleanBytesPerToken,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to inspect with LLM API";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
