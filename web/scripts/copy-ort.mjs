import fs from "node:fs";
import path from "node:path";

const rootDir = path.resolve(import.meta.dirname, "..");
const srcDir = path.join(rootDir, "node_modules", "onnxruntime-web", "dist");
const outDir = path.join(rootDir, "public", "ort");

if (!fs.existsSync(srcDir)) {
  console.log("[copy-ort] onnxruntime-web not installed yet; skipping copy.");
  process.exit(0);
}

fs.mkdirSync(outDir, { recursive: true });
const entries = fs.readdirSync(srcDir);
let copied = 0;

for (const name of entries) {
  if (name.endsWith(".wasm") || (name.startsWith("ort-wasm") && name.endsWith(".mjs"))) {
    fs.copyFileSync(path.join(srcDir, name), path.join(outDir, name));
    copied += 1;
  }
}

console.log(`[copy-ort] Copied ${copied} onnxruntime-web WASM/MJS assets to public/ort/.`);
