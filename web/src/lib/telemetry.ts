import type { HnetByteBoundary, HnetChunkSpan, HnetTelemetry } from "@/contracts/hnet";

export const MAX_INSPECT_BYTES = 1024;
export const MAX_PREFIX_BYTES = 512;

const textEncoder = new TextEncoder();

export function encodeUtf8Capped(text: string, maxBytes = MAX_INSPECT_BYTES): {
  bytes: Uint8Array;
  truncatedText: string;
} {
  const raw = textEncoder.encode(text);
  if (raw.length <= maxBytes) {
    return { bytes: raw, truncatedText: text };
  }
  // Walk backwards at most 3 bytes so we never split a multi-byte UTF-8 codepoint
  let end = maxBytes;
  while (end > 0 && (raw[end] & 0b1100_0000) === 0b1000_0000) {
    end -= 1;
  }
  const sliced = raw.slice(0, end);
  const decoded = new TextDecoder("utf-8").decode(sliced);
  return { bytes: sliced, truncatedText: decoded };
}

export function formatByteDisplay(byteVal: number): string {
  if (byteVal === 0x20) return "␠";
  if (byteVal === 0x0a) return "↵";
  if (byteVal === 0x09) return "⇥";
  if (byteVal >= 0x21 && byteVal <= 0x7e) {
    return String.fromCharCode(byteVal);
  }
  return `0x${byteVal.toString(16).padStart(2, "0")}`;
}

export function buildBytesAndChunks(
  rawBytes: Uint8Array,
  boundaryProbs: ArrayLike<number>,
  boundaryFlags: ArrayLike<number | bigint>,
): { bytes: HnetByteBoundary[]; hnetChunks: HnetChunkSpan[] } {
  const len = rawBytes.length;
  if (len === 0) {
    return { bytes: [], hnetChunks: [] };
  }

  const normalizedFlags = new Array<boolean>(len);
  for (let i = 0; i < len; i++) {
    normalizedFlags[i] = i === 0 ? true : Number(boundaryFlags[i]) === 1;
  }

  const bytes: HnetByteBoundary[] = [];
  const chunkRanges: Array<{ start: number; end: number; prob: number; chunkIndex: number }> = [];

  let currentChunkIdx = -1;
  let chunkStart = 0;
  let chunkStartProb = 1.0;

  for (let i = 0; i < len; i++) {
    const isBoundary = normalizedFlags[i];
    const prob = i === 0 ? 1.0 : Math.min(1, Math.max(0, Number(boundaryProbs[i])));
    if (isBoundary) {
      if (currentChunkIdx >= 0) {
        chunkRanges.push({
          start: chunkStart,
          end: i,
          prob: chunkStartProb,
          chunkIndex: currentChunkIdx,
        });
      }
      currentChunkIdx += 1;
      chunkStart = i;
      chunkStartProb = prob;
    }
    const b = rawBytes[i];
    bytes.push({
      index: i,
      byteHex: b.toString(16).padStart(2, "0"),
      display: formatByteDisplay(b),
      boundaryProb: Number(prob.toFixed(4)),
      isBoundary,
      chunkIndex: currentChunkIdx,
    });
  }

  chunkRanges.push({
    start: chunkStart,
    end: len,
    prob: chunkStartProb,
    chunkIndex: currentChunkIdx,
  });

  // Decode sequentially with stream: true so multi-byte UTF-8 codepoints never corrupt across chunks
  const decoder = new TextDecoder("utf-8");
  const hnetChunks: HnetChunkSpan[] = chunkRanges.map((range, idx) => {
    const slice = rawBytes.subarray(range.start, range.end);
    const isLast = idx === chunkRanges.length - 1;
    const text = decoder.decode(slice, { stream: !isLast }) + (isLast ? decoder.decode() : "");
    return {
      chunkIndex: range.chunkIndex,
      startByte: range.start,
      endByte: range.end,
      text,
      boundaryProb: Number(range.prob.toFixed(4)),
      byteLength: range.end - range.start,
    };
  });

  return { bytes, hnetChunks };
}

export function computeTelemetry(params: {
  totalBytes: number;
  mainNetworkSteps: number;
  bpeTokenCount: number;
  bpeTokenizerName: string;
  inferenceLatencyMs: number;
  outerFlopsPerByte: number;
  mainFlopsPerStep: number;
}): HnetTelemetry {
  const {
    totalBytes,
    mainNetworkSteps,
    bpeTokenCount,
    bpeTokenizerName,
    inferenceLatencyMs,
    outerFlopsPerByte,
    mainFlopsPerStep,
  } = params;

  const encoderOnlyBytes = Math.max(0, totalBytes - mainNetworkSteps);
  const bytesPerChunk = totalBytes === 0 ? 0 : totalBytes / Math.max(mainNetworkSteps, 1);
  const mainBypassPercent =
    totalBytes === 0 ? 0 : (100 * encoderOnlyBytes) / Math.max(totalBytes, 1);

  const baselineFlops = totalBytes * (outerFlopsPerByte + mainFlopsPerStep);
  const adaptiveFlops = totalBytes * outerFlopsPerByte + mainNetworkSteps * mainFlopsPerStep;
  const estimatedComputeSavingsPercent =
    baselineFlops === 0 ? 0 : Math.max(0, Math.min(100, 100 * (1 - adaptiveFlops / baselineFlops)));

  const bpeBytesPerToken = totalBytes === 0 ? 0 : totalBytes / Math.max(bpeTokenCount, 1);
  const compressionAdvantageRatio =
    mainNetworkSteps === 0 ? 0 : bpeTokenCount / Math.max(mainNetworkSteps, 1);

  return {
    totalBytes,
    hnetChunkCount: mainNetworkSteps,
    encoderOnlyBytes,
    mainNetworkSteps,
    bytesPerChunk: Number(bytesPerChunk.toFixed(2)),
    mainBypassPercent: Number(mainBypassPercent.toFixed(1)),
    estimatedComputeSavingsPercent: Number(estimatedComputeSavingsPercent.toFixed(1)),
    bpeTokenizerName,
    bpeTokenCount,
    bpeBytesPerToken: Number(bpeBytesPerToken.toFixed(2)),
    compressionAdvantageRatio: Number(compressionAdvantageRatio.toFixed(2)),
    inferenceLatencyMs: Number(inferenceLatencyMs.toFixed(2)),
  };
}
