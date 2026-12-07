# DSRT AI — DSRT-TC-01 Token Compressor

Real-time byte-level token compression engine running locally in the browser via `onnxruntime-web` (INT8 ONNX + WebAssembly), with live comparison against standard BPE and cloud LLM tokenizers.

- **No GPU required to run the web app:** Pre-quantized `.int8.onnx` weights (`web/public/models/`) execute on CPU inside a dedicated browser Web Worker.
- **Zero external runtime egress by default:** Model weights, WASM binaries, and `js-tiktoken` run from the app's own origin unless you explicitly choose **Live LLM API** mode.

---

## Quick Start (After Cloning the Repo)

**Prerequisites:** [Node.js 22+](https://nodejs.org/) (includes `corepack`). Python is **not** needed to run the web app.

```bash
git clone <your-repo-url>
cd <repo-folder>/web

# 1. Install dependencies & copy local onnxruntime-web WASM assets into public/ort/
corepack pnpm install --frozen-lockfile

# 2. Build production bundle
corepack pnpm build

# 3. Start local server (http://localhost:3000)
corepack pnpm start
```

> **Development mode:** Run `corepack pnpm dev` instead of `build` + `start`.  
> **Port already in use (`EADDRINUSE :::3000`)?** Start on another port with `corepack pnpm start -- -p 3001`.

---

## Live LLM API Comparison (`/api/llm/*`)

You can compare `DSRT-TC-01` against offline `cl100k_base` BPE or live tokenizers from:
- **OpenRouter** (includes `openrouter/free` and live `:free` models)
- **Gemini** (`gemini-2.5-flash`, `gemini-2.5-pro`, etc.)
- **Claude (Anthropic)**
- **ChatGPT (OpenAI)**
- **Groq**

User-entered keys are sent to `POST /api/llm/keys`, encrypted with AES-256-GCM into an `HttpOnly` session cookie, and never stored in `localStorage`. You can also configure server-side keys in `web/.env.local` (`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`).

---

## Verification (`web/`)

```bash
cd web
corepack pnpm typecheck   # Strict TypeScript check
corepack pnpm test        # Vitest unit tests (UTF-8 reconstruction, perturbations, telemetry)
corepack pnpm build       # Copy WASM assets + production Next.js build
corepack pnpm test:e2e    # Playwright Chromium tests (desktop + mobile)
```

Set `NEXT_PUBLIC_HNET_MODE=fixture` to run E2E tests against deterministic mock responses without loading ONNX weights.

---

## Repository Structure

- `web/` — Next.js App Router application, Web Worker ONNX runtime (`src/workers/hnet.worker.ts`), `/api/llm/*` server routes, and committed INT8 weights (`public/models/`).
- `training/` — Optional offline PyTorch training (`src/model.py`, `src/train.py`), dataset builder (`src/prepare_data.py`), ONNX opset-17 + INT8 exporter (`src/export_onnx.py`), and parity tests (`tests/`).
- `fixtures/golden_vectors.json` — Canonical English, code, and multilingual vectors shared between Python and TypeScript tests.

---

## Optional: Re-Training & Re-Exporting Weights (`training/`)

Only needed if you want to train on your own NVIDIA GPU (tested on GTX 1650 4 GB VRAM) and regenerate `web/public/models/`:

```powershell
# Automated script with live VS Code terminal progress & Ctrl+C checkpoint resume
.\training\run_train_live.ps1 -MaxSteps 4000 -TargetMb 80
```

Or run manually:

```powershell
cd training
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python -m src.prepare_data --target-mb 80 --out-dir data_v2
python -m src.train --data-dir data_v2 --out-dir runs/hnet_v5_pro --seq-len 512 --micro-batch 4 --grad-accum 8 --max-steps 4000 --boundary-align-weight 0.30
python -m src.export_onnx --checkpoint-dir runs/hnet_v5_pro --web-models-dir ../web/public/models --golden-vectors ../fixtures/golden_vectors.json
```
