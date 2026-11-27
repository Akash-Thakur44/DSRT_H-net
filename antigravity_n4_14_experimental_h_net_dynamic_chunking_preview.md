# N4-14 Standalone H-Net Dynamic Chunking Preview (V5 Showcase)

**DSRT AI Noitra V5 Preview | Standalone Implementation Spec | Revision 2.0 | 25 November 2026**

This document specifies a standalone GitHub repository (`noitra-v5-hnet-preview`) that builds, trains, exports, and serves an interactive V5 architecture preview for DSRT AI Noitra. The repository is completely decoupled from the Noitra V4 monorepo, requires zero backend GPU or database infrastructure in production, trains once offline on a consumer PC (`Ryzen 5 5500`, `GTX 1650 4 GB VRAM`, `32 GB RAM`), exports INT8-quantized ONNX weights ($\le 25\text{ MB}$ total), and deploys 24/7 as a static/Next.js web application running real inference inside the visitor's browser via `onnxruntime-web`.

The deployed showcase delivers five concrete live capabilities plus real training convergence proof:
1. **Live Byte-to-Chunk Visualizer** (side-by-side H-Net dynamic boundaries vs. standard BPE tokens).
2. **Perturbation and Typo Stress Test** (live token inflation vs. chunk stability under noise).
3. **Adaptive Compute Telemetry** (live main-network bypass ratio and estimated FLOP savings).
4. **Code and Multilingual Tax Comparison** (English, Python/JSON, Hindi, Bengali, Chinese presets).
5. **Narrow-Domain Autocompletion Streamer** (live byte-by-byte autoregressive generation showing per-byte main-network routing).

## 1. Scope, isolation, and deployment contract

| Boundary | Hard requirement |
| :--- | :--- |
| **Standalone repository** | Separate GitHub repository with two top-level folders: `training/` (offline Python training + ONNX export) and `web/` (deployable Next.js static/App Router showcase). Zero dependency on Noitra V4 Auth, Supabase, Postgres, or V4 APIs. |
| **Production serving model** | 100% client-side inference inside a dedicated browser Web Worker using `onnxruntime-web` (WASM) and a bundled local BPE tokenizer (`js-tiktoken`). Deployable to Vercel, Cloudflare Pages, or Netlify at \$0 hosting cost with zero server cold starts. |
| **Zero runtime egress** | Model `.onnx` files, WASM runtime assets, BPE vocabularies, and `training_metrics.json` are served strictly from the app's own `public/` origin. No external AI API calls or CDN model fetches at runtime. |
| **Target training hardware** | Strictly bounded for **NVIDIA GTX 1650 (4 GB VRAM, Turing SM 7.5, no Tensor Cores, no BF16, no FlashAttention-2, no `mamba_ssm`)**. Pure PyTorch ONNX-exportable layers only. |
| **Execution modes** | Controlled by `NEXT_PUBLIC_HNET_MODE` $\in \{\texttt{onnx}, \texttt{fixture}\}$. `onnx` runs real quantized weights in the Web Worker; `fixture` runs deterministic mock responses for fast CI browser tests when ONNX artifacts are absent. |
| **Honest preview labeling** | Persistent top banner must display `DSRT-HNet-0.02B — Upcoming V5 Architecture Preview (Experimental Toy Model)` and state that it is an interactive tokenizer-free chunking preview, not a general-purpose V4 chat assistant. |

## 2. Repository layout and environment setup

Initialize a clean repository with Python 3.11+ for offline training/export and Node.js 22+ / `pnpm 10` for the web showcase.

```powershell
mkdir noitra-v5-hnet-preview
cd noitra-v5-hnet-preview
git init
```

| Location | Deliverable |
| :--- | :--- |
| `training/requirements.txt` | Pinned offline dependencies: `torch` (CUDA 12.1/12.4 wheel for GTX 1650), `numpy`, `safetensors`, `onnx`, `onnxruntime`, `tiktoken`, `datasets`, `pytest`. |
| `training/src/model.py` | Pure-PyTorch 1-stage byte-level H-Net (~17M parameters) with causal Conv1d+GRU outer layers, Dynamic Chunking router, EMA smoothing, STE upsampling, and causal RoPE Transformer main network. |
| `training/src/prepare_data.py` | Builds clean raw UTF-8 `train.bin` and `val.bin` streams (50–150 MB total) mixing English prose, Python/JSON code, and Hindi/Bengali/Chinese UTF-8 text. |
| `training/src/train.py` | GTX 1650-safe training loop (`FP16` autocast + `GradScaler`, `FP32` routing/EMA/loss guards, gradient accumulation) emitting `checkpoint.safetensors`, `config.json`, and `training_metrics.json`. |
| `training/src/export_onnx.py` | Exports 4 static/explicit-state ONNX graphs (opset 17), applies INT8 dynamic quantization, verifies numerical parity against PyTorch, and writes `manifest.json` + `.int8.onnx` artifacts directly into `web/public/models/`. |
| `training/tests/` | PyTorch causality, gradient-flow, perturbation determinism, and ONNX parity unit tests. |
| `web/public/models/` | Committed quantized artifacts ($\le 25\text{ MB}$ total): `hnet_inspect.int8.onnx`, `hnet_outer_step.int8.onnx`, `hnet_main_step.int8.onnx`, `hnet_decoder_step.int8.onnx`, `manifest.json`, `training_metrics.json`. |
| `web/src/contracts/hnet.ts` | Strict Zod schemas and TypeScript contracts shared across UI, Web Worker, and fixture mode. |
| `web/src/lib/perturb.ts` | Seeded deterministic perturbation engine (`none`, `remove_spaces`, `random_case`, `uppercase`, `drop_chars`, `repeat_chars`) producing byte-identical outputs to Python tests. |
| `web/src/lib/bpe.ts` | Client-side `js-tiktoken` (`cl100k_base`) wrapper returning exact UTF-8 byte spans `[startByte, endByte)` per token. |
| `web/src/workers/hnet.worker.ts` | Dedicated Web Worker loading `.int8.onnx` graphs via `onnxruntime-web`, caching weights in browser Cache API, executing inspect passes, and running the conditional autoregressive generation loop. |
| `web/src/app/` | Next.js App Router showcase page (`page.tsx`), modular panels for all five demos, training curve chart, and optional link back to the main DSRT website (`NEXT_PUBLIC_MAIN_SITE_URL`). |
| `fixtures/golden_vectors.json` | Canonical English, Code, and Multilingual inputs with expected perturbation outputs and UTF-8 reconstruction invariants for automated tests. |

## 3. GTX 1650-safe toy H-Net architecture and training pipeline

Size the 1-stage byte-level H-Net to **~17M total parameters** so FP16 mixed-precision training stays safely below **2.8 GB peak VRAM** on a 4 GB GTX 1650 and INT8-quantized ONNX weights stay under **22 MB** for fast browser loading.

### 3.1 Model specification (`training/src/model.py`)

| Component | Exact specification |
| :--- | :--- |
| **Input & output vocabulary** | Raw UTF-8 bytes `0..255` plus internal BOS token `256` (`vocab_size = 257`). Embedding table `257 x 192`. |
| **Outer Encoder ($\mathcal{E}^0$)** | Width $D^0 = 192$, $2$ stacked `CausalOuterBlock` layers. Each block uses a strictly causal depthwise `Conv1d(192, kernel_size=4, groups=192)` (left-padded by $3$ zeros) followed by a 1-layer `GRU(192, 192)` with residual connection and `RMSNorm(192)`. End $\mathcal{E}^0$ with `RMSNorm(192)`. |
| **Dimension expansion** | Expand $D^0 = 192 \to D^1 = 512$ before $\mathcal{M}$ by concatenating a shared trainable vector of size $D^1 - D^0 = 320$. Slice the first $192$ channels after $\mathcal{M}$ to return to $D^0$. |
| **Main Network ($\mathcal{M}$)** | Width $D^1 = 512$, $5$ pre-norm causal Transformer layers (`num_heads = 8`, `head_dim = 64`, RoPE, SwiGLU MLP with hidden size `1376`). Uses standard PyTorch scaled dot-product attention (`F.scaled_dot_product_attention` or explicit matmul/softmax for ONNX export—never `FlashAttention-2`). End with `RMSNorm(512)`. |
| **Outer Decoder ($\mathcal{D}^0$)** | Width $D^0 = 192$, $2$ `CausalOuterBlock` layers mirroring $\mathcal{E}^0$. End with `RMSNorm(192)` followed by linear LM head `192 -> 257`. |
| **Residual stream separation** | Merge dechunked representations with encoder outputs via $z^0 = \text{Dechunk}(\hat{z}^1, p^0) + \text{Linear}_{\text{res}}(\hat{x}^0)$, initializing $\text{Linear}_{\text{res}}$ weights with normal $\sigma = 10^{-3}$. |

### 3.2 Dynamic Chunking (DC) equations

Compute all routing, smoothing, and ratio-loss operations strictly in **`float32`** (even under `FP16` autocast) to prevent overflow or vanishing gradients on GTX 1650:

1. **Routing module:** Given $\hat{x}^0 \in \mathbb{R}^{L \times D^0}$, project $q_t = W_q \hat{x}_t$ and $k_t = W_k \hat{x}_t$ ($W_q, W_k \in \mathbb{R}^{192 \times 192}$). Compute boundary probabilities and flags causally for $t \in \{1, \dots, L\}$:
   $$p_1 = 1.0, \qquad p_t = \frac{1}{2}\left(1 - \frac{q_t^\top k_{t-1}}{\|q_t\|_2 \|k_{t-1}\|_2 + 10^{-6}}\right) \in [0, 1], \qquad b_t = \mathbb{1}_{\{p_t \ge 0.5\}}$$

2. **Downsampler:** Retain only positions where $b_t = 1$ to build compressed sequence $x^1 \in \mathbb{R}^{M \times D^0}$ and compressed scores $P^1 \in [0, 1]^M$, where $M = \sum_{t=1}^{L} b_t$. During batched training, right-pad sequences to $M_{\max}$ in the batch and pass explicit causal + padding masks to $\mathcal{M}$.

3. **Smoothing module (EMA):** Given sliced main-network output $\hat{z}^1 \in \mathbb{R}^{M \times D^0}$, compute causally for $m \in \{1, \dots, M\}$:
   $$\bar{z}_1 = \hat{z}_1, \qquad \bar{z}_m = P_m \hat{z}_m + (1 - P_m)\bar{z}_{m-1}$$

4. **Confidence-weighted STE upsampler:** For every byte index $t \in \{1, \dots, L\}$:
   $$c_t = \begin{cases} p_t & \text{if } b_t = 1 \\ 1 - p_t & \text{if } b_t = 0 \end{cases}, \qquad \text{STE}(c_t) = c_t + \text{stop\_gradient}(1 - c_t)$$
   $$\tilde{z}_t = \bar{z}_{\sum_{k=1}^{t} b_k}, \qquad \text{Dechunk}(\hat{z}^1, p^0)_t = \text{STE}(c_t) \cdot \tilde{z}_t$$

5. **Joint training loss:** Combine next-byte cross-entropy $\mathcal{L}_{\text{AR}}$ with target-ratio loss ($\alpha = 0.03$, target compression $N^0 = 5$):
   $$F = \frac{1}{L}\sum_{t=1}^{L} b_t, \qquad G = \frac{1}{L}\sum_{t=1}^{L} p_t, \qquad \mathcal{L}_{\text{ratio}} = \frac{N^0}{N^0 - 1}\big((N^0 - 1)FG + (1 - F)(1 - G)\big)$$
   $$\mathcal{L} = \mathcal{L}_{\text{AR}} + \alpha \mathcal{L}_{\text{ratio}}$$

### 3.3 Local training procedure (`prepare_data.py`, `train.py`)

* **Corpus composition (`prepare_data.py`):** Download or ingest locally 60–150 MB of clean UTF-8 data split `95% train / 5% val` into flat binary byte files (`train.bin`, `val.bin`):
  * 50% clean English prose (e.g., TinyStories + WikiText-103 slice).
  * 30% clean Python and JSON code snippets.
  * 20% multilingual UTF-8 text (Hindi, Bengali, and Chinese open text).
* **GTX 1650 training configuration (`train.py`):**
  * Precision: `torch.amp.autocast(device_type="cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`. Disable autocast inside routing cosine similarity, EMA loop, and loss computation.
  * Sequence length: `L = 512`.
  * Micro-batch size: `4` (with `gradient_accumulation_steps = 16` for effective batch size `32,768` bytes/step). Enable `torch.utils.checkpoint` on $\mathcal{M}$ layers if peak VRAM exceeds `3.0 GB`.
  * Optimizer: `AdamW` ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay `0.1`, gradient clip `1.0`).
  * Learning rate modulation: Base LR $5 \times 10^{-4}$ for $\mathcal{M}$ with 10% linear warmup + cosine decay; **$2.0\times$ multiplier** ($1 \times 10^{-3}$) on $\mathcal{E}^0$, $\mathcal{D}^0$, and routing projections ($W_q, W_k$).
  * Target duration: 8–24 hours on GTX 1650 (configurable `--max-steps` and automatic checkpoint resume every 500 steps so training survives restarts).
* **Metrics export:** Log step, `trainBytesSeen`, `valBpb` ($\mathcal{L}_{\text{AR}} / \ln 2$), and `observedCompressionRatio` ($F$) every 250 steps to `training_metrics.json` for live plotting in the web UI.

## 4. Multi-graph ONNX export and INT8 quantization (`export_onnx.py`)

To run true conditional compute skipping in `onnxruntime-web` with zero dynamic control-flow operators (`If` / `ScatterND` / zero-length tensor crashes), split the trained checkpoint into **four static-friendly ONNX graphs** (opset `17`) and apply `onnxruntime.quantization.quantize_dynamic` (`QUInt8` weights on linear/MatMul layers).

| Exported file | Inputs (name, dtype, shape) | Outputs (name, dtype, shape) | Role in browser |
| :--- | :--- | :--- | :--- |
| `hnet_inspect.int8.onnx` (~2 MB) | `input_bytes`: `int64 [1, L]` ($1 \le L \le 1024$) | `boundary_probs`: `float32 [1, L]`<br>`boundary_flags`: `int64 [1, L]` | Runs Demos 1–4 in a single fast pass through $\mathcal{E}^0$ + Router. |
| `hnet_outer_step.int8.onnx` (~2 MB) | `byte_id`: `int64 [1, 1]`<br>`enc_conv_buf`: `float32 [2, 1, 192, 3]`<br>`enc_gru_h`: `float32 [2, 1, 192]`<br>`last_key`: `float32 [1, 192]`<br>`is_first`: `int64 [1]` | `x_hat`: `float32 [1, 1, 192]`<br>`p_t`: `float32 [1]`<br>`b_t`: `int64 [1]`<br>`next_enc_conv_buf`: `float32 [2, 1, 192, 3]`<br>`next_enc_gru_h`: `float32 [2, 1, 192]`<br>`next_key`: `float32 [1, 192]` | Steps $\mathcal{E}^0$ + Router by 1 byte during autoregressive generation. |
| `hnet_main_step.int8.onnx` (~14–16 MB) | `x_hat`: `float32 [1, 1, 192]`<br>`k_cache`: `float32 [5, 1, 8, 512, 64]`<br>`v_cache`: `float32 [5, 1, 8, 512, 64]`<br>`pos_id`: `int64 [1]`<br>`attn_mask`: `float32 [1, 1, 1, 512]` | `z_hat`: `float32 [1, 1, 192]`<br>`k_cur`: `float32 [5, 1, 8, 1, 64]`<br>`v_cur`: `float32 [5, 1, 8, 1, 64]` | Invoked by the Web Worker **only when `b_t === 1`**. Computes RoPE at `pos_id`, attends over `[k_cache, k_cur]` using `[attn_mask, 0.0]`, and returns new KV slice for the worker to write into slot `pos_id`. |
| `hnet_decoder_step.int8.onnx` (~2 MB) | `x_hat`: `float32 [1, 1, 192]`<br>`z_smooth`: `float32 [1, 1, 192]`<br>`dec_conv_buf`: `float32 [2, 1, 192, 3]`<br>`dec_gru_h`: `float32 [2, 1, 192]` | `logits`: `float32 [1, 257]`<br>`next_dec_conv_buf`: `float32 [2, 1, 192, 3]`<br>`next_dec_gru_h`: `float32 [2, 1, 192]` | Applies residual linear merge + $\mathcal{D}^0$ + LM head to emit next-byte logits. |

* **Artifact manifest (`web/public/models/manifest.json`):** Record `modelId: "dsrt-hnet-0.02b-v5-preview"`, `parameterCount`, `quantization: "INT8-dynamic"`, `totalOnnxBytes`, per-file SHA-256 digests, `targetCompressionN`, `finalValBpb`, `observedBytesPerChunk`, `trainedBytes`, and architecture FLOP constants (`outerFlopsPerByte`, `mainFlopsPerStep`) for exact telemetry math.
* **Parity check (`export_onnx.py`):** Automatically compare PyTorch FP32 outputs vs. exported FP32 ONNX (max abs error $< 10^{-4}$) and INT8 ONNX (boundary agreement $\ge 98\%$ on `fixtures/golden_vectors.json`) before copying files to `web/public/models/`.

## 5. Client-side inference runtime and serving architecture (`web/`)

### 5.1 Static / Next.js hosting and WASM serving

* Configure Next.js (`next.config.ts`) to support standard Vercel or static export (`output: "export"` optional) and copy `onnxruntime-web` `.wasm` binaries into `web/public/ort/` during `postinstall`/`build` so WASM execution has zero third-party CDN dependencies.
* Configure `ort.env.wasm.wasmPaths = "/ort/"` and default to `numThreads = 1` (single-threaded SIMD WASM) so the site works universally across every host (Vercel, GitHub Pages, Cloudflare Pages, iframes) without requiring restrictive `Cross-Origin-Embedder-Policy` headers.
* Cache downloaded `.int8.onnx` buffers in the browser Cache API (`caches.open("dsrt-hnet-v5-models-v1")`) keyed by SHA-256 digest from `manifest.json` so returning visits load instantaneously.

### 5.2 Dedicated Web Worker (`web/src/workers/hnet.worker.ts`)

Run all ONNX sessions and tokenization inside a dedicated Web Worker so the React UI stays 60 FPS during inspection and streaming generation:

1. **Lazy two-stage model loading:** Load `hnet_inspect.int8.onnx` (~2 MB) immediately on page mount so Demos 1–4 become interactive within ~1 second. Lazy-load the generation trio (`outer_step`, `main_step`, `decoder_step`, ~18 MB) when the user opens or triggers Demo 5 (with a visible progress bar).
2. **Inspect workflow (`INSPECT_REQUEST`):**
   * Apply deterministic perturbation (`web/src/lib/perturb.ts`) if requested.
   * UTF-8 encode `evaluatedText` (enforce hard cap `maxInputBytes = 1024`).
   * Execute `hnet_inspect.int8.onnx` to obtain `boundary_probs` ($p_t$) and `boundary_flags` ($b_t$).
   * Group contiguous bytes into UTF-8 chunk spans `[startByte, endByte)` using `TextDecoder` with `stream: true` so multi-byte Hindi/Bengali/Chinese codepoints never corrupt across chunks.
   * Run local `js-tiktoken` (`cl100k_base`) on the exact same `evaluatedText` to produce aligned BPE token spans.
   * Compute adaptive compute telemetry using `manifest.json` FLOP constants:
     $$\text{mainNetworkSteps} = M = \sum_{t=1}^{L} b_t, \qquad \text{encoderOnlyBytes} = L - M, \qquad \text{bytesPerChunk} = \frac{L}{\max(M, 1)}$$
     $$\text{mainBypassPercent} = 100 \cdot \frac{L - M}{\max(L, 1)}, \qquad \text{estimatedComputeSavingsPercent} = 100 \cdot \left(1 - \frac{L \cdot C_{\text{outer}} + M \cdot C_{\text{main}}}{L \cdot (C_{\text{outer}} + C_{\text{main}})}\right)$$
     $$\text{compressionAdvantageRatio} = \frac{\text{bpeTokenCount}}{\max(M, 1)}$$
   * If `perturbation !== "none"`, automatically run a second fast inspect pass on the clean input to populate `cleanBaselineTelemetry` for Demo 2's inflation delta card.
3. **Conditional autoregressive generation (`GENERATE_REQUEST`):**
   * Enforce `prefixBytes <= 512`, `maxNewBytes` $\in [16, 150]$, `temperature` $\in [0.0, 1.5]$, `topK` $\in [1, 64]$.
   * Allocate zeroed `enc_conv_buf`, `enc_gru_h`, `dec_conv_buf`, `dec_gru_h`, `last_key`, `z_smooth`, and `k_cache`/`v_cache` (`5 x 8 x 512 x 64`). Track `main_step_idx = 0`.
   * **Prefill + Generate loop:** For every byte (BOS + prefix bytes, then generated bytes up to `maxNewBytes`, checking an `abortFlag` before each step):
     1. Run `hnet_outer_step.int8.onnx` $\to$ `x_hat`, `p_t`, `b_t`.
     2. **True conditional branching:** If `b_t === 1` and `main_step_idx < 512`:
        * Build `attn_mask` (`0.0` for indices `< main_step_idx`, `-1e4` otherwise).
        * Run `hnet_main_step.int8.onnx` $\to$ `z_hat`, `k_cur`, `v_cur`.
        * Copy `k_cur`, `v_cur` into slot `main_step_idx` of `k_cache`, `v_cache`, and increment `main_step_idx`.
        * Update EMA vector in TypeScript: $\bar{z} \leftarrow p_t \cdot \hat{z} + (1 - p_t) \cdot \bar{z}$ (or $\bar{z} \leftarrow \hat{z}$ on the first chunk).
     3. Else (`b_t === 0`): **skip `hnet_main_step.int8.onnx` entirely** and reuse existing `z_smooth`.
     4. Run `hnet_decoder_step.int8.onnx` $\to$ `logits`.
     5. During generation steps, apply `temperature` + `topK` sampling over valid byte IDs `0..255`, decode incrementally with `TextDecoder("utf-8", { stream: true })`, and `postMessage` a `BYTE_EVENT` containing `step`, `byteHex`, `textDelta`, `boundaryProb`, `routedToMain`, and `stepLatencyMs`.
   * Post terminal `DONE_EVENT` with cumulative generation compute telemetry (total bytes generated, main-network invocations, average latency for main-routed vs. bypassed bytes).

### 5.3 Deterministic perturbation engine (`web/src/lib/perturb.ts`)

Implement a seeded Mulberry32 PRNG (`seed` default `42`) supporting six perturbations applied identically before both H-Net and BPE tokenization:

| `perturbation` enum | Deterministic transformation |
| :--- | :--- |
| `none` | Unchanged UTF-8 string. |
| `remove_spaces` | Remove ASCII spaces (`0x20`) between word characters with probability $0.65$ (or $1.0$ in `high` mode). |
| `random_case` | Randomly toggle ASCII letter case with probability $0.5$. |
| `uppercase` | Convert all ASCII lowercase characters to uppercase. |
| `drop_chars` | Drop internal non-space ASCII characters inside words of length $\ge 4$ with probability $0.15$. |
| `repeat_chars` | Duplicate random non-space ASCII characters with probability $0.15$. |

### 5.4 TypeScript contracts (`web/src/contracts/hnet.ts`)

```ts
export type PerturbationKind =
  | "none"
  | "remove_spaces"
  | "random_case"
  | "uppercase"
  | "drop_chars"
  | "repeat_chars";

export type HnetByteBoundary = {
  index: number;
  byteHex: string;
  display: string;
  boundaryProb: number; // p_t in [0, 1]
  isBoundary: boolean;  // b_t === 1
  chunkIndex: number;
};

export type HnetChunkSpan = {
  chunkIndex: number;
  startByte: number;
  endByte: number; // half-open [startByte, endByte)
  text: string;
  boundaryProb: number;
  byteLength: number;
};

export type BpeTokenSpan = {
  tokenIndex: number;
  tokenId: number;
  startByte: number;
  endByte: number;
  text: string;
  byteLength: number;
};

export type HnetTelemetry = {
  totalBytes: number;
  hnetChunkCount: number;
  encoderOnlyBytes: number;
  mainNetworkSteps: number;
  bytesPerChunk: number;
  mainBypassPercent: number;
  estimatedComputeSavingsPercent: number;
  bpeTokenizerName: string;
  bpeTokenCount: number;
  bpeBytesPerToken: number;
  compressionAdvantageRatio: number;
  inferenceLatencyMs: number;
};

export type HnetInspectResult = {
  experimental: true;
  mode: "onnx" | "fixture";
  modelId: string;
  originalText: string;
  evaluatedText: string;
  perturbationApplied: PerturbationKind;
  bytes: HnetByteBoundary[];
  hnetChunks: HnetChunkSpan[];
  bpeTokens: BpeTokenSpan[];
  telemetry: HnetTelemetry;
  cleanBaselineTelemetry?: HnetTelemetry;
};

export type HnetGenerateByteEvent = {
  step: number;
  byteHex: string;
  textDelta: string;
  boundaryProb: number;
  routedToMain: boolean;
  stepLatencyMs: number;
};
```

## 6. Frontend showcase UI specification (`web/src/app/`)

Design a clean, investor-ready single-page interactive workbench (responsive `320px–1600px`, WCAG 2.2 AA contrast and keyboard navigation) with zero sign-in friction so investors can test it immediately from a shared URL or a link on the main DSRT website.

### 6.1 Header and roadmap context bar

* Top navigation bar displaying **DSRT AI — Noitra V5 Architecture Preview**, active status badge (`In-Browser ONNX INT8 • Running Locally` or `Fixture Mode`), model metadata pill (`~17M Params • Validation BPB • Short SHA`), and an optional **"Back to Noitra V4"** link (`NEXT_PUBLIC_MAIN_SITE_URL`).
* Explicit guardrail subtext: *"Live tokenizer-free Dynamic Chunking toy prototype running in your browser via WebAssembly. Demonstrates V5 architecture mechanics; not a general-purpose chat model."*

### 6.2 Required interactive panels

| Panel | Concrete UI elements and interactions |
| :--- | :--- |
| **1. Input Composer, Presets & Perturbation Bar** | UTF-8 text input (`N / 1024 bytes` counter). One-click preset buttons: `English Prose`, `Python Code`, `JSON Payload`, `Hindi (UTF-8)`, `Bengali (UTF-8)`, `Chinese (UTF-8)`. Perturbation toggle pills (`None`, `Remove Spaces`, `Random Case`, `Uppercase`, `Drop Chars`, `Repeat Chars`) with live re-analysis on toggle or `Analyze Chunks` click. |
| **2. Live Byte-to-Chunk Visualizer** | Dual-track aligned view: **Track A (H-Net Dynamic Chunks)** displays color-coded chunk pills with an expandable byte-grid inspector showing hex byte values, boundary markers ($b_t=1$), and a $p_t \in [0, 1]$ confidence bar per byte. **Track B (Standard BPE — `cl100k_base`)** shows the identical text segmented into static BPE tokens for immediate visual comparison. |
| **3. Perturbation Resilience Delta Card** | Auto-expands whenever `perturbation !== "none"`. Displays Clean vs. Perturbed **BPE Token Inflation (`+X%`)** side-by-side against **H-Net Chunk Stability (`+Y%`)** and highlights surviving semantic boundaries when spaces are stripped. |
| **4. Adaptive Compute Telemetry & Cross-Language Tax Table** | Four KPI cards: (a) `H-Net Chunks vs. BPE Tokens`, (b) `Bytes/Chunk vs. BPE Bytes/Token`, (c) `Main Network Bypassed (%)` (stacked horizontal bar showing Encoder/Decoder-only vs. Main-Network bytes), and (d) `Estimated Compute Savings (%)` plus live browser inference latency (`ms`). Below the KPIs, render a compact live comparison table caching results across presets (`English`, `Python`, `JSON`, `Hindi`, `Bengali`, `Chinese`) and an expandable **Training Convergence Chart** plotting `valBpb` and `observedCompressionRatio` directly from `training_metrics.json`. |
| **5. Narrow-Domain Autocompletion Streamer** | Dedicated lower panel or tab with domain-matched prefix buttons (Python function stub, JSON block, English story opener), `Max Bytes` slider (`32–150`), `Temperature` slider (`0.0–1.2`), `Generate` and `Stop` buttons, and lazy ONNX weight load progress indicator. Streams each generated character live with a subtle visual badge distinguishing Main-Network-routed bytes (`routedToMain: true`) from outer-layer-only bytes (`routedToMain: false`), ending with a real measured latency breakdown (`avg ms` for routed vs. bypassed steps). |

## 7. Build sequence, commands, and passing criteria

### 7.1 Execution workflow on local PC (`GTX 1650`) and deployment

```powershell
# 1. Offline Python environment, data prep, unit tests, and GTX 1650 training
cd training
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/
python src/prepare_data.py --target-mb 80 --out-dir data/
python src/train.py --data-dir data/ --out-dir runs/toy_v1 --seq-len 512 --micro-batch 4 --grad-accum 16 --max-steps 8000
python src/export_onnx.py --checkpoint-dir runs/toy_v1 --web-models-dir ../web/public/models

# 2. Standalone Web app verification and build
cd ..\web
pnpm install --frozen-lockfile
pnpm typecheck
pnpm test
pnpm build
pnpm test:e2e
```

Root `package.json` convenience scripts in `web/`:
* `pnpm dev` — start local Next.js preview server (`http://localhost:3000`).
* `pnpm typecheck` — strict TypeScript check (`tsc --noEmit`).
* `pnpm test` — Vitest unit tests for Zod schemas, perturbations, UTF-8 chunk alignment, and telemetry math.
* `pnpm build` — copy `onnxruntime-web` WASM files into `public/ort/` and compile production Next.js bundle.
* `pnpm test:e2e` — run Playwright Chromium verification across all five demo panels.

Push the repository (including `web/public/models/*.int8.onnx`, `manifest.json`, and `training_metrics.json`) to GitHub and connect `web/` as the root directory in Vercel or Cloudflare Pages for automatic 24/7 live deployment.

### 7.2 Passing criteria

| ID | Check | Pass condition and required evidence |
| :--- | :--- | :--- |
| `H01` | Causality & gradient flow | Perturbing byte $t+1$ produces zero difference in encoder outputs, boundary scores $p_{\le t}$, smoothed vectors, and logits at positions $\le t$. Nonzero gradients propagate to $W_q$, $W_k$, $\mathcal{E}^0$, $\mathcal{M}$, and $\mathcal{D}^0$. |
| `H02` | GTX 1650 training safety & convergence | `train.py` completes without OOM or `NaN` loss on 4 GB VRAM (`peak VRAM < 3.4 GB`), reduces validation BPB monotonically, stabilizes empirical compression ratio within $\pm 20\%$ of $1/N^0$, and writes valid `training_metrics.json`. |
| `H03` | Multi-graph ONNX export & parity | All 4 `.int8.onnx` files export cleanly with combined size $\le 25\text{ MB}$. FP32 ONNX matches PyTorch within $10^{-4}$ max abs error; INT8 ONNX maintains $\ge 98\%$ boundary agreement on `fixtures/golden_vectors.json`. |
| `H04` | Conditional compute skipping proof | During Web Worker generation, `hnet_main_step.int8.onnx` invocation count equals exact count of `b_t === 1` steps, strictly less than total processed bytes when compression $> 1.0$. |
| `H05` | Byte-to-Chunk & BPE reconstruction | Concatenating `hnetChunks[].text` and `bpeTokens[].text` both reconstruct `evaluatedText` byte-for-byte across ASCII, Python/JSON, Hindi, Bengali, and Chinese inputs with zero broken UTF-8 sequences. |
| `H06` | Perturbation determinism | Identical `(text, perturbation, seed)` tuples produce byte-identical `evaluatedText` across Python (`training/tests/`) and TypeScript (`web/src/lib/perturb.ts`). |
| `H07` | Telemetry invariants | Every inspect response satisfies `encoderOnlyBytes + mainNetworkSteps === totalBytes`, `mainNetworkSteps === hnetChunks.length`, and `0 <= mainBypassPercent <= 100`. |
| `H08` | Streaming generation & abort safety | Generation streams live `BYTE_EVENT` updates, respects `maxNewBytes <= 150`, stops cleanly when the user clicks `Stop`, and leaves the Web Worker reusable for subsequent runs. |
| `H09` | Zero runtime network egress | Blocking all non-origin network requests in Playwright succeeds with zero errors—confirming ONNX models, WASM files, and `js-tiktoken` BPE run 100% from the app's own origin. |
| `H10` | Standalone production build & UI | `pnpm build` and Playwright E2E pass across desktop and mobile viewports (`320px–1600px`), displaying all five interactive panels, the training convergence chart, and explicit experimental V5 preview labeling. |