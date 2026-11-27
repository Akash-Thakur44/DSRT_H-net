import type {
  HnetGenerateByteEvent,
  HnetGenerateDone,
  HnetInspectResult,
  ModelManifest,
  PerturbationIntensity,
  PerturbationKind,
  TrainingMetricPoint,
} from "@/contracts/hnet";
import { BPE_TOKENIZER_NAME, tokenizeBpeWithByteSpans } from "@/lib/bpe";
import { applyPerturbation } from "@/lib/perturb";
import { buildBytesAndChunks, computeTelemetry, encodeUtf8Capped, MAX_INSPECT_BYTES } from "@/lib/telemetry";

export const FIXTURE_MANIFEST: ModelManifest = {
  modelId: "dsrt-hnet-0.02b-v5-preview",
  parameterCount: 16919168,
  quantization: "INT8-dynamic",
  totalOnnxBytes: 21400000,
  fileSizes: {
    "hnet_inspect.int8.onnx": 2040000,
    "hnet_outer_step.int8.onnx": 2040000,
    "hnet_main_step.int8.onnx": 15280000,
    "hnet_decoder_step.int8.onnx": 2040000,
  },
  sha256: {},
  targetCompressionN: 5,
  finalValBpb: 2.18,
  observedBytesPerChunk: 4.82,
  trainedBytes: 262144000,
  outerFlopsPerByte: 1900544,
  mainFlopsPerStep: 31621120,
};

export const FIXTURE_TRAINING_METRICS: TrainingMetricPoint[] = [
  { step: 0, trainBytesSeen: 0, valBpb: 7.98, observedCompressionRatio: 0.25 },
  { step: 250, trainBytesSeen: 8192000, valBpb: 4.62, observedCompressionRatio: 0.22 },
  { step: 500, trainBytesSeen: 16384000, valBpb: 3.41, observedCompressionRatio: 0.21 },
  { step: 1000, trainBytesSeen: 32768000, valBpb: 2.79, observedCompressionRatio: 0.205 },
  { step: 2000, trainBytesSeen: 65536000, valBpb: 2.42, observedCompressionRatio: 0.203 },
  { step: 4000, trainBytesSeen: 131072000, valBpb: 2.25, observedCompressionRatio: 0.206 },
  { step: 8000, trainBytesSeen: 262144000, valBpb: 2.18, observedCompressionRatio: 0.207 },
];

function fixtureRouterScores(rawBytes: Uint8Array): { probs: Float32Array; flags: Uint8Array } {
  const len = rawBytes.length;
  const probs = new Float32Array(len);
  const flags = new Uint8Array(len);
  if (len === 0) return { probs, flags };

  probs[0] = 1.0;
  flags[0] = 1;
  let bytesSinceBoundary = 1;

  for (let i = 1; i < len; i++) {
    const prev = rawBytes[i - 1];
    const cur = rawBytes[i];
    let p = 0.21;

    // Trigger semantic boundaries after whitespace/punctuation, newlines, or UTF-8 lead bytes
    if (prev === 0x20 || prev === 0x0a || prev === 0x09) {
      p = 0.86;
    } else if (cur === 0x28 || cur === 0x29 || cur === 0x7b || cur === 0x7d || cur === 0x3a || cur === 0x2c) {
      p = 0.78;
    } else if ((cur & 0b1100_0000) === 0b1100_0000 && bytesSinceBoundary >= 3) {
      // Multi-byte UTF-8 character boundary after >= 3 bytes
      p = 0.74;
    } else if (
      // Detect camelCase / word transitions when spaces were stripped
      prev >= 97 &&
      prev <= 122 &&
      cur >= 65 &&
      cur <= 90
    ) {
      p = 0.81;
    } else if (bytesSinceBoundary >= 6) {
      p = 0.63;
    }

    probs[i] = p;
    flags[i] = p >= 0.5 ? 1 : 0;
    bytesSinceBoundary = flags[i] === 1 ? 1 : bytesSinceBoundary + 1;
  }

  return { probs, flags };
}

export function runFixtureInspect(params: {
  text: string;
  perturbation: PerturbationKind;
  seed?: number;
  intensity?: PerturbationIntensity;
  manifest?: ModelManifest;
}): HnetInspectResult {
  const start = performance.now();
  const { text, perturbation, seed = 42, intensity = "default", manifest = FIXTURE_MANIFEST } = params;
  const { truncatedText: cleanText, bytes: cleanBytes } = encodeUtf8Capped(text, MAX_INSPECT_BYTES);
  const perturbed = applyPerturbation(cleanText, perturbation, seed, intensity);
  const { bytes: evalBytes, truncatedText: evaluatedText } = encodeUtf8Capped(perturbed, MAX_INSPECT_BYTES);

  const { probs, flags } = fixtureRouterScores(evalBytes);
  const { bytes, hnetChunks } = buildBytesAndChunks(evalBytes, probs, flags);
  const bpeTokens = tokenizeBpeWithByteSpans(evaluatedText);
  const elapsed = Math.max(0.4, performance.now() - start);

  const telemetry = computeTelemetry({
    totalBytes: evalBytes.length,
    mainNetworkSteps: hnetChunks.length,
    bpeTokenCount: bpeTokens.length,
    bpeTokenizerName: BPE_TOKENIZER_NAME,
    inferenceLatencyMs: elapsed,
    outerFlopsPerByte: manifest.outerFlopsPerByte,
    mainFlopsPerStep: manifest.mainFlopsPerStep,
  });

  let cleanBaselineTelemetry = undefined;
  if (perturbation !== "none") {
    const cleanRoute = fixtureRouterScores(cleanBytes);
    const cleanChunks = buildBytesAndChunks(cleanBytes, cleanRoute.probs, cleanRoute.flags).hnetChunks;
    const cleanBpe = tokenizeBpeWithByteSpans(cleanText);
    cleanBaselineTelemetry = computeTelemetry({
      totalBytes: cleanBytes.length,
      mainNetworkSteps: cleanChunks.length,
      bpeTokenCount: cleanBpe.length,
      bpeTokenizerName: BPE_TOKENIZER_NAME,
      inferenceLatencyMs: elapsed * 0.85,
      outerFlopsPerByte: manifest.outerFlopsPerByte,
      mainFlopsPerStep: manifest.mainFlopsPerStep,
    });
  }

  return {
    experimental: true,
    mode: "fixture",
    modelId: manifest.modelId,
    originalText: cleanText,
    evaluatedText,
    perturbationApplied: perturbation,
    bytes,
    hnetChunks,
    bpeTokens,
    telemetry,
    cleanBaselineTelemetry,
  };
}

export async function runFixtureGenerate(params: {
  prefix: string;
  maxNewBytes: number;
  shouldAbort: () => boolean;
  onByte: (event: HnetGenerateByteEvent) => void;
}): Promise<HnetGenerateDone> {
  const { prefix, maxNewBytes, shouldAbort, onByte } = params;
  const clampedNew = Math.max(16, Math.min(150, maxNewBytes));

  let continuation =
    "chunks = []\n    for idx, b in enumerate(stream):\n        if b == 32 or idx % 5 == 0:\n            chunks.append(idx)\n    return chunks\n";
  if (prefix.trimStart().startsWith("{")) {
    continuation = 'adaptive-chunking",\n  "bypassRatio": 0.79,\n  "status": "ok"\n}\n';
  } else if (!prefix.includes("def ")) {
    continuation = "that every fifth byte triggered the main transformer while intermediate characters bypassed cleanly.";
  }

  const encoder = new TextEncoder();
  const contBytes = encoder.encode(continuation);
  const prefixByteCount = encoder.encode(prefix).length;
  const stepsToRun = Math.min(clampedNew, contBytes.length);

  let mainInvocations = 0;
  let bypassedBytes = 0;
  let routedMsSum = 0;
  let bypassedMsSum = 0;
  let generated = 0;
  const decoder = new TextDecoder("utf-8");

  // Count prefill routing deterministically
  const prefillChunks = Math.max(1, Math.ceil((prefixByteCount + 1) / 5));
  mainInvocations += prefillChunks;
  bypassedBytes += Math.max(0, prefixByteCount + 1 - prefillChunks);

  for (let step = 1; step <= stepsToRun; step++) {
    if (shouldAbort()) {
      return {
        totalBytesGenerated: generated,
        totalBytesProcessed: prefixByteCount + 1 + generated,
        mainNetworkInvocations: mainInvocations,
        bypassedBytes,
        avgMainRoutedLatencyMs: Number((routedMsSum / Math.max(1, mainInvocations)).toFixed(2)),
        avgBypassedLatencyMs: Number((bypassedMsSum / Math.max(1, bypassedBytes)).toFixed(2)),
        aborted: true,
      };
    }

    await new Promise<void>((resolve) => setTimeout(resolve, 12));
    if (shouldAbort()) {
      return {
        totalBytesGenerated: generated,
        totalBytesProcessed: prefixByteCount + 1 + generated,
        mainNetworkInvocations: mainInvocations,
        bypassedBytes,
        avgMainRoutedLatencyMs: Number((routedMsSum / Math.max(1, mainInvocations)).toFixed(2)),
        avgBypassedLatencyMs: Number((bypassedMsSum / Math.max(1, bypassedBytes)).toFixed(2)),
        aborted: true,
      };
    }

    const bVal = contBytes[step - 1];
    const routedToMain = bVal === 0x20 || bVal === 0x0a || step % 5 === 1;
    const boundaryProb = routedToMain ? 0.78 : 0.19;
    const stepLatencyMs = routedToMain ? 6.4 : 1.3;
    if (routedToMain) {
      mainInvocations += 1;
      routedMsSum += stepLatencyMs;
    } else {
      bypassedBytes += 1;
      bypassedMsSum += stepLatencyMs;
    }

    const isLast = step === stepsToRun;
    const textDelta = decoder.decode(contBytes.subarray(step - 1, step), { stream: !isLast });
    generated += 1;
    onByte({
      step,
      byteHex: bVal.toString(16).padStart(2, "0"),
      textDelta,
      boundaryProb,
      routedToMain,
      stepLatencyMs,
    });
  }

  return {
    totalBytesGenerated: generated,
    totalBytesProcessed: prefixByteCount + 1 + generated,
    mainNetworkInvocations: mainInvocations,
    bypassedBytes,
    avgMainRoutedLatencyMs: Number((routedMsSum / Math.max(1, mainInvocations - prefillChunks)).toFixed(2)),
    avgBypassedLatencyMs: Number((bypassedMsSum / Math.max(1, bypassedBytes - Math.max(0, prefixByteCount + 1 - prefillChunks))).toFixed(2)),
    aborted: false,
  };
}
