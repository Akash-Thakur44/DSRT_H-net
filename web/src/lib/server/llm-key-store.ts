import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { cookies } from "next/headers";
import type { NextResponse } from "next/server";

import { LLM_PROVIDER_LIST, LLM_PROVIDERS, type LlmProviderId } from "@/lib/llm-providers";

const SESSION_COOKIE = "hnet_llm_sid";
const VAULT_COOKIE = "hnet_llm_vault";
const SECRET_FILE = path.join(os.tmpdir(), "noitra-v5-hnet-vault.secret");

type KeyMap = Partial<Record<LlmProviderId, string>>;

interface GlobalVaultState {
  __hnetVaultSecret?: Buffer;
  __hnetSessionKeys?: Map<string, KeyMap>;
}

const g = globalThis as unknown as GlobalVaultState;

function getSecretKey(): Buffer {
  if (g.__hnetVaultSecret) {
    return g.__hnetVaultSecret;
  }
  const envSecret = process.env.LLM_KEY_SECRET;
  if (envSecret) {
    g.__hnetVaultSecret = crypto.createHash("sha256").update(envSecret).digest();
    return g.__hnetVaultSecret;
  }
  // Persist local random 32-byte key in os.tmpdir() so Next.js dev/HMR/restarts never invalidate HttpOnly cookies
  try {
    if (fs.existsSync(SECRET_FILE)) {
      const hex = fs.readFileSync(SECRET_FILE, "utf8").trim();
      if (/^[a-f0-9]{64}$/.test(hex)) {
        g.__hnetVaultSecret = Buffer.from(hex, "hex");
        return g.__hnetVaultSecret;
      }
    }
    const fresh = crypto.randomBytes(32);
    fs.writeFileSync(SECRET_FILE, fresh.toString("hex"), { mode: 0o600 });
    g.__hnetVaultSecret = fresh;
    return fresh;
  } catch {
    g.__hnetVaultSecret = crypto.randomBytes(32);
    return g.__hnetVaultSecret;
  }
}

function getMemoryStore(): Map<string, KeyMap> {
  if (!g.__hnetSessionKeys) {
    g.__hnetSessionKeys = new Map<string, KeyMap>();
  }
  return g.__hnetSessionKeys;
}

function encryptVault(payload: KeyMap): string {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", getSecretKey(), iv);
  const json = JSON.stringify(payload);
  const encrypted = Buffer.concat([cipher.update(json, "utf8"), cipher.final()]);
  const tag = cipher.getAuthTag();
  return `${iv.toString("base64url")}.${tag.toString("base64url")}.${encrypted.toString("base64url")}`;
}

function decryptVault(token: string): KeyMap {
  try {
    const [ivB64, tagB64, dataB64] = token.split(".");
    if (!ivB64 || !tagB64 || !dataB64) return {};
    const decipher = crypto.createDecipheriv(
      "aes-256-gcm",
      getSecretKey(),
      Buffer.from(ivB64, "base64url"),
    );
    decipher.setAuthTag(Buffer.from(tagB64, "base64url"));
    const plain = Buffer.concat([
      decipher.update(Buffer.from(dataB64, "base64url")),
      decipher.final(),
    ]);
    const parsed = JSON.parse(plain.toString("utf8")) as Record<string, unknown>;
    const clean: KeyMap = {};
    for (const p of LLM_PROVIDER_LIST) {
      const val = parsed[p.id];
      if (typeof val === "string" && val.trim().length > 0) {
        clean[p.id] = val.trim();
      }
    }
    return clean;
  } catch {
    return {};
  }
}

export function maskApiKey(key: string): string {
  const trimmed = key.trim();
  if (trimmed.length <= 8) return "••••••••";
  return `${trimmed.slice(0, 4)}…${trimmed.slice(-4)}`;
}

export async function readSessionVault(): Promise<{ sessionId: string; keys: KeyMap }> {
  const jar = await cookies();
  const existingSid = jar.get(SESSION_COOKIE)?.value;
  const sessionId =
    existingSid && /^[a-f0-9]{32}$/.test(existingSid)
      ? existingSid
      : crypto.randomBytes(16).toString("hex");

  // Always prefer decrypting the HttpOnly cookie if memory store doesn't have this session yet
  const mem = getMemoryStore();
  let keys = mem.get(sessionId);
  if (!keys) {
    const vaultRaw = jar.get(VAULT_COOKIE)?.value;
    keys = vaultRaw ? decryptVault(vaultRaw) : {};
    mem.set(sessionId, keys);
  }
  return { sessionId, keys: { ...keys } };
}

export function persistSessionVault(
  res: NextResponse,
  sessionId: string,
  keys: KeyMap,
  isHttps = false,
): void {
  getMemoryStore().set(sessionId, { ...keys });
  res.cookies.set(SESSION_COOKIE, sessionId, {
    httpOnly: true,
    sameSite: "lax",
    secure: isHttps,
    path: "/",
    maxAge: 60 * 60 * 24 * 7,
  });
  res.cookies.set(VAULT_COOKIE, encryptVault(keys), {
    httpOnly: true,
    sameSite: "lax",
    secure: isHttps,
    path: "/",
    maxAge: 60 * 60 * 24 * 7,
  });
}

export async function resolveProviderKey(
  provider: LlmProviderId,
): Promise<{ apiKey: string | null; source: "session" | "env" | "none" }> {
  const { keys } = await readSessionVault();
  const sessionKey = keys[provider]?.trim();
  if (sessionKey) {
    return { apiKey: sessionKey, source: "session" };
  }
  const envName = LLM_PROVIDERS[provider].envVarName;
  const envKey = process.env[envName]?.trim();
  if (envKey) {
    return { apiKey: envKey, source: "env" };
  }
  return { apiKey: null, source: "none" };
}

export async function getVaultStatusSummary(): Promise<
  Record<LlmProviderId, { configured: boolean; source: "session" | "env" | "none"; masked: string | null }>
> {
  const { keys } = await readSessionVault();
  const summary = {} as Record<
    LlmProviderId,
    { configured: boolean; source: "session" | "env" | "none"; masked: string | null }
  >;

  for (const p of LLM_PROVIDER_LIST) {
    const sessionKey = keys[p.id]?.trim();
    if (sessionKey) {
      summary[p.id] = { configured: true, source: "session", masked: maskApiKey(sessionKey) };
      continue;
    }
    const envKey = process.env[p.envVarName]?.trim();
    if (envKey) {
      summary[p.id] = { configured: true, source: "env", masked: maskApiKey(envKey) };
      continue;
    }
    summary[p.id] = { configured: false, source: "none", masked: null };
  }
  return summary;
}
