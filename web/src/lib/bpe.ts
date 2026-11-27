import { getEncoding, type Tiktoken } from "js-tiktoken";

import type { BpeTokenSpan } from "@/contracts/hnet";

let cachedEncoding: Tiktoken | null = null;

function getCl100k(): Tiktoken {
  if (!cachedEncoding) {
    cachedEncoding = getEncoding("cl100k_base");
  }
  return cachedEncoding;
}

export const BPE_TOKENIZER_NAME = "cl100k_base (js-tiktoken)";

/**
 * Tokenize evaluatedText using local cl100k_base BPE and compute exact UTF-8 byte
 * spans [startByte, endByte) per token while decoding sequentially with stream: true
 * so multi-byte Devanagari/Bengali/CJK codepoints never produce replacement chars.
 */
export function tokenizeBpeWithByteSpans(text: string): BpeTokenSpan[] {
  if (!text) {
    return [];
  }
  const enc = getCl100k();
  const tokenIds = enc.encode(text);
  const textMap = (enc as unknown as { textMap?: Map<number, Uint8Array> }).textMap;
  const fallbackEncoder = new TextEncoder();
  const streamDecoder = new TextDecoder("utf-8");

  const spans: BpeTokenSpan[] = [];
  let byteOffset = 0;

  for (let i = 0; i < tokenIds.length; i++) {
    const tokenId = tokenIds[i];
    const rawBytes = textMap?.get(tokenId) ?? fallbackEncoder.encode(enc.decode([tokenId]));
    const byteLength = rawBytes.length;
    const isLast = i === tokenIds.length - 1;
    const decodedPiece =
      streamDecoder.decode(rawBytes, { stream: !isLast }) + (isLast ? streamDecoder.decode() : "");

    spans.push({
      tokenIndex: i,
      tokenId,
      startByte: byteOffset,
      endByte: byteOffset + byteLength,
      text: decodedPiece,
      byteLength,
    });
    byteOffset += byteLength;
  }

  return spans;
}
