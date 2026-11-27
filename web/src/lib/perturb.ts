import type { PerturbationIntensity, PerturbationKind } from "@/contracts/hnet";

export function mulberry32(seed = 42): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function isAsciiAlpha(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isAsciiAlnum(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isWordChar(ch: string): boolean {
  return isAsciiAlnum(ch) || ch === "_";
}

function isAsciiNonSpace(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 0x21 && code <= 0x7e;
}

export function applyPerturbation(
  text: string,
  perturbation: PerturbationKind,
  seed = 42,
  intensity: PerturbationIntensity = "default",
): string {
  if (perturbation === "none" || text.length === 0) {
    return text;
  }

  if (perturbation === "uppercase") {
    let out = "";
    for (const ch of text) {
      const code = ch.charCodeAt(0);
      if (ch.length === 1 && code >= 97 && code <= 122) {
        out += String.fromCharCode(code - 32);
      } else {
        out += ch;
      }
    }
    return out;
  }

  const rand = mulberry32(seed);
  const chars = Array.from(text);

  if (perturbation === "remove_spaces") {
    const prob = intensity === "high" ? 1.0 : 0.65;
    const out: string[] = [];
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      if (
        ch === " " &&
        i > 0 &&
        i < chars.length - 1 &&
        isWordChar(chars[i - 1]) &&
        isWordChar(chars[i + 1])
      ) {
        if (rand() < prob) {
          continue;
        }
      }
      out.push(ch);
    }
    return out.join("");
  }

  if (perturbation === "random_case") {
    const out: string[] = [];
    for (const ch of chars) {
      if (ch.length === 1 && isAsciiAlpha(ch) && rand() < 0.5) {
        const code = ch.charCodeAt(0);
        out.push(String.fromCharCode(code <= 90 ? code + 32 : code - 32));
      } else {
        out.push(ch);
      }
    }
    return out.join("");
  }

  if (perturbation === "drop_chars") {
    const n = chars.length;
    const internalWordPos = new Array<boolean>(n).fill(false);
    let i = 0;
    while (i < n) {
      if (chars[i].length === 1 && isAsciiAlnum(chars[i])) {
        const start = i;
        while (i < n && chars[i].length === 1 && isAsciiAlnum(chars[i])) {
          i += 1;
        }
        const end = i;
        if (end - start >= 4) {
          for (let j = start + 1; j < end - 1; j++) {
            internalWordPos[j] = true;
          }
        }
      } else {
        i += 1;
      }
    }
    const out: string[] = [];
    for (let idx = 0; idx < n; idx++) {
      const ch = chars[idx];
      if (internalWordPos[idx] && ch.length === 1 && isAsciiNonSpace(ch) && rand() < 0.15) {
        continue;
      }
      out.push(ch);
    }
    return out.join("");
  }

  if (perturbation === "repeat_chars") {
    const out: string[] = [];
    for (const ch of chars) {
      out.push(ch);
      if (ch.length === 1 && isAsciiNonSpace(ch) && rand() < 0.15) {
        out.push(ch);
      }
    }
    return out.join("");
  }

  return text;
}
