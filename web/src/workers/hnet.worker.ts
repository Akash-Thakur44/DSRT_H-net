/// <reference lib="webworker" />

import * as ort from "onnxruntime-web";

import {
  ModelManifestSchema,
  type HnetGenerateDone,
  type HnetInspectResult,
  type ModelManifest,
  type WorkerRequest,
  type WorkerResponse,
} from "@/contracts/hnet";
import { BPE_TOKENIZER_NAME, tokenizeBpeWithByteSpans } from "@/lib/bpe";
import { applyPerturbation } from "@/lib/perturb";
import {
  buildBytesAndChunks,
  computeTelemetry,
  encodeUtf8Capped,
  MAX_INSPECT_BYTES,
  MAX_PREFIX_BYTES,
} from "@/lib/telemetry";

const MODEL_CACHE_NAME = "dsrt-hnet-v5-models-v2";
const BOS_TOKEN_ID = 256;

interface RuntimeArch {
  dOuter: number;
  outerLayers: number;
  convCacheLen: number;
  mainLayers: number;
  numHeads: number;
  maxMainSeq: number;
  headDim: number;
}

function getArch(mf: ModelManifest): RuntimeArch {
  const a = mf.architecture;
  return {
    dOuter: a?.dOuter ?? 192,
    outerLayers: a?.outerLayers ?? 2,
    convCacheLen: (a?.convKernelSize ?? 4) - 1,
    mainLayers: a?.mainLayers ?? 5,
    numHeads: a?.numHeads ?? 8,
    maxMainSeq: a?.maxMainSeqLen ?? 512,
    headDim: a?.headDim ?? 64,
  };
}

let manifest: ModelManifest | null = null;
let inspectSession: ort.InferenceSession | null = null;
let outerStepSession: ort.InferenceSession | null = null;
let mainStepSession: ort.InferenceSession | null = null;
let decoderStepSession: ort.InferenceSession | null = null;
let abortFlag = false;
let initializedOrtEnv = false;

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

function configureOrt(): void {
  if (initializedOrtEnv) return;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = 1;
  initializedOrtEnv = true;
}

async function loadManifest(): Promise<ModelManifest> {
  if (manifest) return manifest;
  const resp = await fetch("/models/manifest.json");
  if (!resp.ok) {
    throw new Error(`Failed to fetch /models/manifest.json (${resp.status})`);
  }
  const raw = await resp.json();
  manifest = ModelManifestSchema.parse(raw);
  return manifest;
}

async function fetchModelBufferCached(filename: string, sha256: string | undefined): Promise<ArrayBuffer> {
  const url = `/models/${filename}`;
  const cacheKeyUrl = sha256 ? `${url}?sha256=${sha256}` : url;

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(cacheKeyUrl);
      if (cached) {
        return await cached.arrayBuffer();
      }
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch ${url} (${res.status})`);
      }
      await cache.put(cacheKeyUrl, res.clone());
      return await res.arrayBuffer();
    } catch {
      // Fallback to direct same-origin fetch if Cache API is unavailable
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url} (${res.status})`);
  }
  return await res.arrayBuffer();
}

async function ensureInspectSession(): Promise<{ session: ort.InferenceSession; mf: ModelManifest }> {
  configureOrt();
  const mf = await loadManifest();
  if (!inspectSession) {
    post({ type: "LOAD_PROGRESS", stage: "inspect", file: "hnet_inspect.int8.onnx", progress: 25 });
    const buf = await fetchModelBufferCached("hnet_inspect.int8.onnx", mf.sha256["hnet_inspect.int8.onnx"]);
    post({ type: "LOAD_PROGRESS", stage: "inspect", file: "hnet_inspect.int8.onnx", progress: 75 });
    inspectSession = await ort.InferenceSession.create(buf, {
      executionProviders: ["wasm"],
    });
    post({ type: "LOAD_PROGRESS", stage: "inspect", file: "hnet_inspect.int8.onnx", progress: 100 });
  }
  return { session: inspectSession, mf };
}

async function ensureGenerateSessions(): Promise<{
  outer: ort.InferenceSession;
  main: ort.InferenceSession;
  decoder: ort.InferenceSession;
  mf: ModelManifest;
}> {
  configureOrt();
  const mf = await loadManifest();
  if (!outerStepSession) {
    post({ type: "LOAD_PROGRESS", stage: "generate", file: "hnet_outer_step.int8.onnx", progress: 15 });
    const buf = await fetchModelBufferCached("hnet_outer_step.int8.onnx", mf.sha256["hnet_outer_step.int8.onnx"]);
    outerStepSession = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  }
  if (!mainStepSession) {
    post({ type: "LOAD_PROGRESS", stage: "generate", file: "hnet_main_step.int8.onnx", progress: 45 });
    const buf = await fetchModelBufferCached("hnet_main_step.int8.onnx", mf.sha256["hnet_main_step.int8.onnx"]);
    mainStepSession = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  }
  if (!decoderStepSession) {
    post({ type: "LOAD_PROGRESS", stage: "generate", file: "hnet_decoder_step.int8.onnx", progress: 85 });
    const buf = await fetchModelBufferCached("hnet_decoder_step.int8.onnx", mf.sha256["hnet_decoder_step.int8.onnx"]);
    decoderStepSession = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  }
  post({ type: "LOAD_PROGRESS", stage: "generate", file: "ready", progress: 100 });
  return {
    outer: outerStepSession,
    main: mainStepSession,
    decoder: decoderStepSession,
    mf,
  };
}

async function runInspectOnce(
  session: ort.InferenceSession,
  mf: ModelManifest,
  rawText: string,
): Promise<{
  bytes: ReturnType<typeof buildBytesAndChunks>["bytes"];
  hnetChunks: ReturnType<typeof buildBytesAndChunks>["hnetChunks"];
  bpeTokens: ReturnType<typeof tokenizeBpeWithByteSpans>;
  telemetry: HnetInspectResult["telemetry"];
  truncatedText: string;
}> {
  const t0 = performance.now();
  const { bytes: utf8Bytes, truncatedText } = encodeUtf8Capped(rawText, MAX_INSPECT_BYTES);
  const bpeTokens = tokenizeBpeWithByteSpans(truncatedText);

  if (utf8Bytes.length === 0) {
    const emptyTelemetry = computeTelemetry({
      totalBytes: 0,
      mainNetworkSteps: 0,
      bpeTokenCount: 0,
      bpeTokenizerName: BPE_TOKENIZER_NAME,
      inferenceLatencyMs: performance.now() - t0,
      outerFlopsPerByte: mf.outerFlopsPerByte,
      mainFlopsPerStep: mf.mainFlopsPerStep,
    });
    return { bytes: [], hnetChunks: [], bpeTokens: [], telemetry: emptyTelemetry, truncatedText: "" };
  }

  const inputIds = new BigInt64Array(utf8Bytes.length);
  for (let i = 0; i < utf8Bytes.length; i++) {
    inputIds[i] = BigInt(utf8Bytes[i]);
  }
  const inputTensor = new ort.Tensor("int64", inputIds, [1, utf8Bytes.length]);
  const outputs = await session.run({ input_bytes: inputTensor });
  const probsData = outputs.boundary_probs.data as Float32Array;
  const flagsData = outputs.boundary_flags.data as BigInt64Array;

  const { bytes, hnetChunks } = buildBytesAndChunks(utf8Bytes, probsData, flagsData);
  const latency = performance.now() - t0;

  const telemetry = computeTelemetry({
    totalBytes: utf8Bytes.length,
    mainNetworkSteps: hnetChunks.length,
    bpeTokenCount: bpeTokens.length,
    bpeTokenizerName: BPE_TOKENIZER_NAME,
    inferenceLatencyMs: latency,
    outerFlopsPerByte: mf.outerFlopsPerByte,
    mainFlopsPerStep: mf.mainFlopsPerStep,
  });

  return { bytes, hnetChunks, bpeTokens, telemetry, truncatedText };
}

function sampleByteFromLogits(logits: Float32Array, temperature: number, topK: number): number {
  // Sample strictly over valid byte IDs 0..255 (exclude BOS 256)
  const validCount = 256;
  if (temperature <= 0.01) {
    let bestIdx = 0;
    let bestVal = logits[0];
    for (let i = 1; i < validCount; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  const k = Math.max(1, Math.min(64, Math.floor(topK)));
  const candidates: Array<{ idx: number; val: number }> = new Array(validCount);
  for (let i = 0; i < validCount; i++) {
    candidates[i] = { idx: i, val: logits[i] / temperature };
  }
  candidates.sort((a, b) => b.val - a.val);
  const top = candidates.slice(0, k);
  const maxLogit = top[0].val;

  let sumExp = 0;
  const probs = new Float64Array(top.length);
  for (let i = 0; i < top.length; i++) {
    const e = Math.exp(top[i].val - maxLogit);
    probs[i] = e;
    sumExp += e;
  }

  let r = Math.random() * sumExp;
  for (let i = 0; i < top.length; i++) {
    r -= probs[i];
    if (r <= 0) {
      return top[i].idx;
    }
  }
  return top[top.length - 1].idx;
}

function copyKvSlice(
  dst: Float32Array,
  src: Float32Array,
  posIdx: number,
  arch: RuntimeArch,
): void {
  // src: [mainLayers, 1, numHeads, 1, headDim], dst: [mainLayers, 1, numHeads, maxMainSeq, headDim]
  for (let layer = 0; layer < arch.mainLayers; layer++) {
    for (let head = 0; head < arch.numHeads; head++) {
      const srcOffset = (layer * arch.numHeads + head) * arch.headDim;
      const dstOffset = ((layer * arch.numHeads + head) * arch.maxMainSeq + posIdx) * arch.headDim;
      for (let d = 0; d < arch.headDim; d++) {
        dst[dstOffset + d] = src[srcOffset + d];
      }
    }
  }
}

async function handleGenerate(req: Extract<WorkerRequest, { type: "GENERATE_REQUEST" }>): Promise<void> {
  abortFlag = false;
  const { outer, main, decoder, mf } = await ensureGenerateSessions();
  const arch = getArch(mf);

  const maxNewBytes = Math.max(16, Math.min(150, Math.floor(req.maxNewBytes)));
  const temperature = Math.max(0.0, Math.min(1.5, req.temperature));
  const topK = Math.max(1, Math.min(64, Math.floor(req.topK)));

  const { bytes: prefixBytes } = encodeUtf8Capped(req.prefix, MAX_PREFIX_BYTES);
  const prefillTokens: number[] = [BOS_TOKEN_ID, ...Array.from(prefixBytes)];

  let encConvBuf: Float32Array = new Float32Array(arch.outerLayers * 1 * arch.dOuter * arch.convCacheLen);
  let encGruH: Float32Array = new Float32Array(arch.outerLayers * 1 * arch.dOuter);
  let decConvBuf: Float32Array = new Float32Array(arch.outerLayers * 1 * arch.dOuter * arch.convCacheLen);
  let decGruH: Float32Array = new Float32Array(arch.outerLayers * 1 * arch.dOuter);
  let lastKey: Float32Array = new Float32Array(1 * arch.dOuter);
  const zSmooth = new Float32Array(1 * 1 * arch.dOuter);
  const kCache = new Float32Array(arch.mainLayers * 1 * arch.numHeads * arch.maxMainSeq * arch.headDim);
  const vCache = new Float32Array(arch.mainLayers * 1 * arch.numHeads * arch.maxMainSeq * arch.headDim);

  let mainStepIdx = 0;
  let mainInvocations = 0;
  let bypassedBytes = 0;
  let routedLatencySum = 0;
  let routedCount = 0;
  let bypassedLatencySum = 0;
  let bypassedCount = 0;
  let totalBytesProcessed = 0;
  let totalBytesGenerated = 0;
  let lastLogits: Float32Array = new Float32Array(257);

  const runSingleByteStep = async (tokenId: number, isFirst: boolean, isGenerationStep: boolean, genStepNum: number) => {
    const stepT0 = performance.now();
    const outerOut = await outer.run({
      byte_id: new ort.Tensor("int64", BigInt64Array.from([BigInt(tokenId)]), [1, 1]),
      enc_conv_buf: new ort.Tensor("float32", encConvBuf, [arch.outerLayers, 1, arch.dOuter, arch.convCacheLen]),
      enc_gru_h: new ort.Tensor("float32", encGruH, [arch.outerLayers, 1, arch.dOuter]),
      last_key: new ort.Tensor("float32", lastKey, [1, arch.dOuter]),
      is_first: new ort.Tensor("int64", BigInt64Array.from([isFirst ? 1n : 0n]), [1]),
    });

    const xHat = outerOut.x_hat.data as Float32Array;
    const pVal = Number((outerOut.p_t.data as Float32Array)[0]);
    const bVal = Number((outerOut.b_t.data as BigInt64Array)[0]);
    encConvBuf = new Float32Array(outerOut.next_enc_conv_buf.data as Float32Array);
    encGruH = new Float32Array(outerOut.next_enc_gru_h.data as Float32Array);
    lastKey = new Float32Array(outerOut.next_key.data as Float32Array);

    let routedToMain = false;
    if (bVal === 1 && mainStepIdx < arch.maxMainSeq) {
      routedToMain = true;
      const attnMask = new Float32Array(arch.maxMainSeq).fill(-1e4);
      for (let i = 0; i < mainStepIdx; i++) {
        attnMask[i] = 0.0;
      }
      const mainOut = await main.run({
        x_hat: new ort.Tensor("float32", xHat, [1, 1, arch.dOuter]),
        k_cache: new ort.Tensor("float32", kCache, [arch.mainLayers, 1, arch.numHeads, arch.maxMainSeq, arch.headDim]),
        v_cache: new ort.Tensor("float32", vCache, [arch.mainLayers, 1, arch.numHeads, arch.maxMainSeq, arch.headDim]),
        pos_id: new ort.Tensor("int64", BigInt64Array.from([BigInt(mainStepIdx)]), [1]),
        attn_mask: new ort.Tensor("float32", attnMask, [1, 1, 1, arch.maxMainSeq]),
      });

      const zHat = mainOut.z_hat.data as Float32Array;
      copyKvSlice(kCache, mainOut.k_cur.data as Float32Array, mainStepIdx, arch);
      copyKvSlice(vCache, mainOut.v_cur.data as Float32Array, mainStepIdx, arch);

      if (mainStepIdx === 0) {
        zSmooth.set(zHat);
      } else {
        for (let i = 0; i < arch.dOuter; i++) {
          zSmooth[i] = pVal * zHat[i] + (1.0 - pVal) * zSmooth[i];
        }
      }
      mainStepIdx += 1;
      mainInvocations += 1;
    } else {
      bypassedBytes += 1;
    }

    const decOut = await decoder.run({
      x_hat: new ort.Tensor("float32", xHat, [1, 1, arch.dOuter]),
      z_smooth: new ort.Tensor("float32", zSmooth, [1, 1, arch.dOuter]),
      dec_conv_buf: new ort.Tensor("float32", decConvBuf, [arch.outerLayers, 1, arch.dOuter, arch.convCacheLen]),
      dec_gru_h: new ort.Tensor("float32", decGruH, [arch.outerLayers, 1, arch.dOuter]),
    });

    lastLogits = decOut.logits.data as Float32Array;
    decConvBuf = new Float32Array(decOut.next_dec_conv_buf.data as Float32Array);
    decGruH = new Float32Array(decOut.next_dec_gru_h.data as Float32Array);
    totalBytesProcessed += 1;

    const stepLatencyMs = performance.now() - stepT0;
    if (routedToMain) {
      routedLatencySum += stepLatencyMs;
      routedCount += 1;
    } else {
      bypassedLatencySum += stepLatencyMs;
      bypassedCount += 1;
    }

    return { pVal, routedToMain, stepLatencyMs, genStepNum };
  };

  // 1. Prefill BOS + prefix bytes
  for (let i = 0; i < prefillTokens.length; i++) {
    if (abortFlag) {
      const abortedSummary: HnetGenerateDone = {
        totalBytesGenerated,
        totalBytesProcessed,
        mainNetworkInvocations: mainInvocations,
        bypassedBytes,
        avgMainRoutedLatencyMs: Number((routedLatencySum / Math.max(1, routedCount)).toFixed(2)),
        avgBypassedLatencyMs: Number((bypassedLatencySum / Math.max(1, bypassedCount)).toFixed(2)),
        aborted: true,
      };
      post({ type: "DONE_EVENT", requestId: req.requestId, summary: abortedSummary });
      return;
    }
    await runSingleByteStep(prefillTokens[i], i === 0, false, 0);
  }

  // 2. Autoregressive byte-by-byte generation
  const streamDecoder = new TextDecoder("utf-8");
  for (let step = 1; step <= maxNewBytes; step++) {
    if (abortFlag) {
      break;
    }
    const nextByte = sampleByteFromLogits(lastLogits, temperature, topK);
    const stepInfo = await runSingleByteStep(nextByte, false, true, step);
    const isLast = step === maxNewBytes || abortFlag;
    const textDelta =
      streamDecoder.decode(Uint8Array.of(nextByte), { stream: !isLast }) +
      (isLast ? streamDecoder.decode() : "");
    totalBytesGenerated += 1;

    post({
      type: "BYTE_EVENT",
      requestId: req.requestId,
      event: {
        step,
        byteHex: nextByte.toString(16).padStart(2, "0"),
        textDelta,
        boundaryProb: Number(stepInfo.pVal.toFixed(4)),
        routedToMain: stepInfo.routedToMain,
        stepLatencyMs: Number(stepInfo.stepLatencyMs.toFixed(2)),
      },
    });

    // Yield to macrotask queue so ABORT_GENERATE messages can preempt smoothly
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }

  const summary: HnetGenerateDone = {
    totalBytesGenerated,
    totalBytesProcessed,
    mainNetworkInvocations: mainInvocations,
    bypassedBytes,
    avgMainRoutedLatencyMs: Number((routedLatencySum / Math.max(1, routedCount)).toFixed(2)),
    avgBypassedLatencyMs: Number((bypassedLatencySum / Math.max(1, bypassedCount)).toFixed(2)),
    aborted: abortFlag,
  };
  post({ type: "DONE_EVENT", requestId: req.requestId, summary });
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === "ABORT_GENERATE") {
      abortFlag = true;
      return;
    }

    if (msg.type === "INIT_INSPECT") {
      const { mf } = await ensureInspectSession();
      post({ type: "INSPECT_READY", manifest: mf });
      return;
    }

    if (msg.type === "INSPECT_REQUEST") {
      const { session, mf } = await ensureInspectSession();
      const { truncatedText: cleanText } = encodeUtf8Capped(msg.text, MAX_INSPECT_BYTES);
      const perturbedText = applyPerturbation(cleanText, msg.perturbation, msg.seed ?? 42, msg.intensity ?? "default");
      const mainPass = await runInspectOnce(session, mf, perturbedText);

      let cleanBaselineTelemetry = undefined;
      if (msg.perturbation !== "none") {
        const cleanPass = await runInspectOnce(session, mf, cleanText);
        cleanBaselineTelemetry = cleanPass.telemetry;
      }

      const result: HnetInspectResult = {
        experimental: true,
        mode: "onnx",
        modelId: mf.modelId,
        originalText: cleanText,
        evaluatedText: mainPass.truncatedText,
        perturbationApplied: msg.perturbation,
        bytes: mainPass.bytes,
        hnetChunks: mainPass.hnetChunks,
        bpeTokens: mainPass.bpeTokens,
        telemetry: mainPass.telemetry,
        cleanBaselineTelemetry,
      };
      post({ type: "INSPECT_RESULT", requestId: msg.requestId, result });
      return;
    }

    if (msg.type === "GENERATE_REQUEST") {
      await handleGenerate(msg);
      return;
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({
      type: "ERROR",
      requestId: "requestId" in msg ? msg.requestId : undefined,
      message,
    });
  }
};
