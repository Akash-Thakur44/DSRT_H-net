# DSRT-HNet-0.02B — Noitra V5 Dynamic Chunking Preview

Standalone offline-trained, browser-executed **1-stage byte-level H-Net** showcase (~16.9M parameters) powered by INT8-quantized ONNX graphs running inside a dedicated Web Worker via `onnxruntime-web` (WASM) with zero external runtime network egress.

> **Experimental Toy Preview:** Demonstrates V5 tokenizer-free Dynamic Chunking mechanics; not a general-purpose V4 chat assistant.

## Structure

- `training/` — Pure-PyTorch H-Net (`src/model.py`), UTF-8 corpus builder (`src/prepare_data.py`), GTX 1650-safe FP16 trainer (`src/train.py`), 4-graph ONNX opset-17 + INT8 dynamic exporter (`src/export_onnx.py`), and PyTorch/ONNX parity tests (`tests/`).
- `web/` — Next.js App Router showcase running 100% client-side in a Web Worker (`src/workers/hnet.worker.ts`) with bundled `js-tiktoken` BPE comparison (`src/lib/bpe.ts`), seeded perturbations (`src/lib/perturb.ts`), and local WASM/ONNX assets (`public/ort/`, `public/models/`).
- `fixtures/golden_vectors.json` — Shared canonical test vectors ensuring byte-identical perturbations across Python and TypeScript.

## Local Training & ONNX Export (`training/`)

To train on your NVIDIA GTX 1650 for longer hours with live progress in your VS Code terminal (and safe `Ctrl+C` checkpointing + automatic resume):

```powershell
.\training\run_train_live.ps1 -MaxSteps 8000 -TargetMb 80
```

Or run steps manually:

```powershell
cd training
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/
python -m src.prepare_data --target-mb 80 --out-dir data/
python -m src.train --data-dir data/ --out-dir runs/toy_v1 --seq-len 512 --micro-batch 4 --grad-accum 16 --max-steps 8000
python -m src.export_onnx --checkpoint-dir runs/toy_v1 --web-models-dir ../web/public/models --golden-vectors ../fixtures/golden_vectors.json
```

## Live LLM API Comparison (`/api/llm/*`)

The web showcase includes a server-side API Key Vault (`POST /api/llm/keys`) supporting **OpenRouter** (including `:free` models such as `meta-llama/llama-3.3-70b-instruct:free`, `google/gemma-3-27b-it:free`, `deepseek/deepseek-r1-0528:free`, `qwen/qwen-2.5-72b-instruct:free`), **Gemini**, **Claude (Anthropic)**, **ChatGPT (OpenAI)**, and **Groq**. User-entered keys are encrypted into an `HttpOnly` cookie on the Next.js server and never stored in `localStorage`.

## Web Showcase & Verification (`web/`)

Set `NEXT_PUBLIC_HNET_MODE=onnx` (default) for real Web Worker WASM inference or `NEXT_PUBLIC_HNET_MODE=fixture` for fast deterministic mock CI mode.

```powershell
cd web
pnpm install --frozen-lockfile
pnpm typecheck
pnpm test
pnpm build
pnpm test:e2e
```
