import { z } from "zod";

export const PERTURBATION_KINDS = [
  "none",
  "remove_spaces",
  "random_case",
  "uppercase",
  "drop_chars",
  "repeat_chars",
] as const;

export const PerturbationKindSchema = z.enum(PERTURBATION_KINDS);
export type PerturbationKind = z.infer<typeof PerturbationKindSchema>;

export const PerturbationIntensitySchema = z.enum(["default", "high"]);
export type PerturbationIntensity = z.infer<typeof PerturbationIntensitySchema>;

export const HnetByteBoundarySchema = z.object({
  index: z.number().int().nonnegative(),
  byteHex: z.string().regex(/^[0-9a-f]{2}$/),
  display: z.string(),
  boundaryProb: z.number().min(0).max(1),
  isBoundary: z.boolean(),
  chunkIndex: z.number().int().nonnegative(),
});
export type HnetByteBoundary = z.infer<typeof HnetByteBoundarySchema>;

export const HnetChunkSpanSchema = z.object({
  chunkIndex: z.number().int().nonnegative(),
  startByte: z.number().int().nonnegative(),
  endByte: z.number().int().positive(),
  text: z.string(),
  boundaryProb: z.number().min(0).max(1),
  byteLength: z.number().int().positive(),
});
export type HnetChunkSpan = z.infer<typeof HnetChunkSpanSchema>;

export const BpeTokenSpanSchema = z.object({
  tokenIndex: z.number().int().nonnegative(),
  tokenId: z.number().int().nonnegative(),
  startByte: z.number().int().nonnegative(),
  endByte: z.number().int().positive(),
  text: z.string(),
  byteLength: z.number().int().positive(),
});
export type BpeTokenSpan = z.infer<typeof BpeTokenSpanSchema>;

export const HnetTelemetrySchema = z.object({
  totalBytes: z.number().int().nonnegative(),
  hnetChunkCount: z.number().int().nonnegative(),
  encoderOnlyBytes: z.number().int().nonnegative(),
  mainNetworkSteps: z.number().int().nonnegative(),
  bytesPerChunk: z.number().nonnegative(),
  mainBypassPercent: z.number().min(0).max(100),
  estimatedComputeSavingsPercent: z.number().min(0).max(100),
  bpeTokenizerName: z.string(),
  bpeTokenCount: z.number().int().nonnegative(),
  bpeBytesPerToken: z.number().nonnegative(),
  compressionAdvantageRatio: z.number().nonnegative(),
  inferenceLatencyMs: z.number().nonnegative(),
});
export type HnetTelemetry = z.infer<typeof HnetTelemetrySchema>;

export const HnetInspectResultSchema = z.object({
  experimental: z.literal(true),
  mode: z.enum(["onnx", "fixture"]),
  modelId: z.string(),
  originalText: z.string(),
  evaluatedText: z.string(),
  perturbationApplied: PerturbationKindSchema,
  bytes: z.array(HnetByteBoundarySchema),
  hnetChunks: z.array(HnetChunkSpanSchema),
  bpeTokens: z.array(BpeTokenSpanSchema),
  telemetry: HnetTelemetrySchema,
  cleanBaselineTelemetry: HnetTelemetrySchema.optional(),
});
export type HnetInspectResult = z.infer<typeof HnetInspectResultSchema>;

export const HnetGenerateByteEventSchema = z.object({
  step: z.number().int().positive(),
  byteHex: z.string().regex(/^[0-9a-f]{2}$/),
  textDelta: z.string(),
  boundaryProb: z.number().min(0).max(1),
  routedToMain: z.boolean(),
  stepLatencyMs: z.number().nonnegative(),
});
export type HnetGenerateByteEvent = z.infer<typeof HnetGenerateByteEventSchema>;

export const HnetGenerateDoneSchema = z.object({
  totalBytesGenerated: z.number().int().nonnegative(),
  totalBytesProcessed: z.number().int().nonnegative(),
  mainNetworkInvocations: z.number().int().nonnegative(),
  bypassedBytes: z.number().int().nonnegative(),
  avgMainRoutedLatencyMs: z.number().nonnegative(),
  avgBypassedLatencyMs: z.number().nonnegative(),
  aborted: z.boolean(),
});
export type HnetGenerateDone = z.infer<typeof HnetGenerateDoneSchema>;

export const ModelManifestSchema = z.object({
  modelId: z.string(),
  parameterCount: z.number().int().positive(),
  quantization: z.string(),
  totalOnnxBytes: z.number().int().nonnegative(),
  fileSizes: z.record(z.string(), z.number().int().nonnegative()),
  sha256: z.record(z.string(), z.string()),
  targetCompressionN: z.number().positive(),
  finalValBpb: z.number().nonnegative(),
  observedBytesPerChunk: z.number().positive(),
  trainedBytes: z.number().int().nonnegative(),
  outerFlopsPerByte: z.number().positive(),
  mainFlopsPerStep: z.number().positive(),
  architecture: z
    .object({
      dOuter: z.number().int().positive(),
      dMain: z.number().int().positive(),
      outerLayers: z.number().int().positive(),
      convKernelSize: z.number().int().positive(),
      mainLayers: z.number().int().positive(),
      numHeads: z.number().int().positive(),
      headDim: z.number().int().positive(),
      maxMainSeqLen: z.number().int().positive(),
    })
    .optional(),
});
export type ModelManifest = z.infer<typeof ModelManifestSchema>;

export const TrainingMetricPointSchema = z.object({
  step: z.number().int().nonnegative(),
  trainBytesSeen: z.number().int().nonnegative(),
  valBpb: z.number().nonnegative(),
  observedCompressionRatio: z.number().positive(),
});
export type TrainingMetricPoint = z.infer<typeof TrainingMetricPointSchema>;

export type WorkerRequest =
  | { type: "INIT_INSPECT" }
  | {
      type: "INSPECT_REQUEST";
      requestId: string;
      text: string;
      perturbation: PerturbationKind;
      seed?: number;
      intensity?: PerturbationIntensity;
    }
  | {
      type: "GENERATE_REQUEST";
      requestId: string;
      prefix: string;
      maxNewBytes: number;
      temperature: number;
      topK: number;
    }
  | { type: "ABORT_GENERATE" };

export type WorkerResponse =
  | { type: "INSPECT_READY"; manifest: ModelManifest }
  | { type: "LOAD_PROGRESS"; stage: "inspect" | "generate"; file: string; progress: number }
  | { type: "INSPECT_RESULT"; requestId: string; result: HnetInspectResult }
  | { type: "BYTE_EVENT"; requestId: string; event: HnetGenerateByteEvent }
  | { type: "DONE_EVENT"; requestId: string; summary: HnetGenerateDone }
  | { type: "ERROR"; requestId?: string; message: string };
