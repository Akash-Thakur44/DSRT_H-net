"""GTX 1650-safe FP16 training loop with per-sequence ratio loss, phrase-merged English boundary distillation, and metric logging."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from typing import Optional

import numpy as np
from safetensors.torch import load_file, save_file
import tiktoken
import torch

from .model import HNetConfig, HNetModel


_CL100K = tiktoken.get_encoding("cl100k_base")
_SHORT_MERGE_WORDS = {
    b" a",
    b" an",
    b" the",
    b" of",
    b" to",
    b" in",
    b" is",
    b" as",
    b" at",
    b" by",
    b" on",
    b" or",
    b" and",
    b" for",
    b" with",
    b" from",
    b" that",
    b" this",
    b" into",
}


def compute_phrase_merged_boundaries(
    byte_seq: np.ndarray,
    max_chunk_bytes: int = 12,
) -> tuple[np.ndarray, float]:
    """Compute target English/Code chunk boundaries from cl100k_base with short-token merging.

    Merging short function tokens (< 4 bytes or common function words) teaches H-Net to match
    or beat standard BPE compression on clean English prose while remaining 100% byte-level.
    Returns (boundary_flags [L] float32, mask_weight 1.0 if ASCII-dominant else 0.0).
    """
    seq_len = len(byte_seq)
    flags = np.zeros(seq_len, dtype=np.float32)
    flags[0] = 1.0

    # Only supervise boundaries on ASCII-dominant sequences; let non-ASCII learn pure unsupervised compression
    ascii_ratio = float(np.mean(byte_seq < 128))
    if ascii_ratio < 0.94:
        return flags, 0.0

    raw_bytes = byte_seq.tobytes()
    text = raw_bytes.decode("utf-8", errors="ignore")
    if not text:
        return flags, 0.0

    token_ids = _CL100K.encode_ordinary(text)
    spans: list[tuple[int, int, bytes]] = []
    offset = 0
    for tid in token_ids:
        tok_bytes = _CL100K.decode_single_token_bytes(tid)
        blen = len(tok_bytes)
        if offset >= seq_len:
            break
        end = min(seq_len, offset + blen)
        spans.append((offset, end, tok_bytes))
        offset = end

    if not spans:
        return flags, 0.0

    merged: list[tuple[int, int]] = []
    for start, end, tok_bytes in spans:
        if not merged:
            merged.append((start, end))
            continue
        prev_start, prev_end = merged[-1]
        prev_len = prev_end - prev_start
        cur_len = end - start
        should_merge = (
            b"\n" not in tok_bytes
            and prev_len + cur_len <= max_chunk_bytes
            and (
                cur_len <= 3
                or tok_bytes.lower() in _SHORT_MERGE_WORDS
                or prev_len <= 3
            )
        )
        if should_merge:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    for start, _ in merged:
        if 0 <= start < seq_len:
            flags[start] = 1.0
    return flags, 1.0


class ByteStreamDataset:
    """Memory-mapped flat UTF-8 byte stream sampler with optional phrase-merged boundary supervision."""

    def __init__(self, bin_path: Path, seq_len: int, bos_token_id: int = 256) -> None:
        if not bin_path.exists():
            raise FileNotFoundError(f"Missing binary corpus file: {bin_path}")
        self.data = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.seq_len = seq_len
        self.bos_token_id = bos_token_id
        if len(self.data) <= seq_len + 2:
            raise ValueError(f"Corpus {bin_path} ({len(self.data)} bytes) is too small for seq_len={seq_len}")

    def sample_batch(
        self,
        batch_size: int,
        generator: Optional[torch.Generator] = None,
        with_boundary_targets: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        max_start = len(self.data) - (self.seq_len + 1)
        starts = torch.randint(0, max_start, (batch_size,), generator=generator).tolist()
        inputs = torch.empty((batch_size, self.seq_len), dtype=torch.long)
        targets = torch.empty((batch_size, self.seq_len), dtype=torch.long)

        b_targets = torch.zeros((batch_size, self.seq_len), dtype=torch.float32) if with_boundary_targets else None
        b_masks = torch.zeros((batch_size, self.seq_len), dtype=torch.float32) if with_boundary_targets else None

        for i, s in enumerate(starts):
            window = np.asarray(self.data[s : s + self.seq_len + 1], dtype=np.int64)
            # 10% online case-perturbation augmentation on ASCII windows so boundary detection stays case-invariant
            if with_boundary_targets and i % 10 == 9 and float(np.mean(window < 128)) >= 0.94:
                clean_for_boundaries = window[: self.seq_len].astype(np.uint8)
                b_flags_aug, m_w_aug = compute_phrase_merged_boundaries(clean_for_boundaries)
                # Randomly toggle ASCII letters in window without changing byte offsets
                aug_window = window.copy()
                alpha_mask = ((aug_window >= 65) & (aug_window <= 90)) | ((aug_window >= 97) & (aug_window <= 122))
                flip = torch.rand(len(aug_window), generator=generator).numpy() < 0.35
                aug_window[alpha_mask & flip] ^= 32
                inputs[i] = torch.from_numpy(aug_window[: self.seq_len])
                targets[i] = torch.from_numpy(aug_window[1 : self.seq_len + 1])
                if b_targets is not None and b_masks is not None:
                    b_targets[i] = torch.from_numpy(b_flags_aug)
                    b_masks[i, :] = m_w_aug
                continue

            # Half the windows start with BOS so the model learns both BOS-prefill and raw-byte inspect
            if i % 2 == 0:
                in_np = np.empty(self.seq_len, dtype=np.int64)
                in_np[0] = self.bos_token_id
                in_np[1:] = window[: self.seq_len - 1]
                inputs[i] = torch.from_numpy(in_np)
                targets[i] = torch.from_numpy(window[: self.seq_len])
                if with_boundary_targets and b_targets is not None and b_masks is not None:
                    # Supervise bytes 1..L-1 (excluding BOS at index 0)
                    b_flags, m_w = compute_phrase_merged_boundaries(window[: self.seq_len - 1].astype(np.uint8))
                    b_targets[i, 1:] = torch.from_numpy(b_flags)
                    b_targets[i, 0] = 1.0
                    b_masks[i, :] = m_w
            else:
                in_bytes = window[: self.seq_len]
                inputs[i] = torch.from_numpy(in_bytes)
                targets[i] = torch.from_numpy(window[1 : self.seq_len + 1])
                if with_boundary_targets and b_targets is not None and b_masks is not None:
                    b_flags, m_w = compute_phrase_merged_boundaries(in_bytes.astype(np.uint8))
                    b_targets[i] = torch.from_numpy(b_flags)
                    b_masks[i, :] = m_w

        return inputs, targets, b_targets, b_masks


def build_optimizer(model: HNetModel, base_lr: float = 5e-4, weight_decay: float = 0.1) -> torch.optim.AdamW:
    """Apply 2.0x LR multiplier to outer encoder, outer decoder, and router W_q/W_k."""
    fast_params = []
    base_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            name.startswith("embedding.")
            or name.startswith("outer_encoder.")
            or name.startswith("outer_decoder.")
            or name.startswith("router.")
        ):
            fast_params.append(param)
        else:
            base_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": base_params, "lr": base_lr, "lr_mult": 1.0},
            {"params": fast_params, "lr": base_lr * 2.0, "lr_mult": 2.0},
        ],
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )


def get_lr_scale(step: int, max_steps: int) -> float:
    warmup_steps = max(1, int(0.10 * max_steps))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_validation(
    model: HNetModel,
    val_ds: ByteStreamDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    gen = torch.Generator().manual_seed(1337)
    total_ar = 0.0
    total_f = 0.0
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp and device.type == "cuda"
        else nullcontext()
    )
    for _ in range(eval_batches):
        x, y, _, _ = val_ds.sample_batch(batch_size, generator=gen, with_boundary_targets=False)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx:
            out = model(x, targets=y)
        total_ar += float(out["loss_ar"].item())
        total_f += float(out["compression_f"].item())

    model.train()
    mean_ar = total_ar / max(eval_batches, 1)
    val_bpb = mean_ar / math.log(2.0)
    obs_comp = total_f / max(eval_batches, 1)
    return val_bpb, obs_comp


def save_checkpoint(
    out_dir: Path,
    model: HNetModel,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    train_bytes_seen: int,
    metrics: list[dict],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(out_dir / "checkpoint.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(model.config.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    trainer_state = {
        "step": step,
        "trainBytesSeen": train_bytes_seen,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(trainer_state, out_dir / "trainer_state.pt")


def train(
    data_dir: Path,
    out_dir: Path,
    seq_len: int = 512,
    micro_batch: int = 4,
    grad_accum: int = 8,
    max_steps: int = 4000,
    base_lr: float = 5e-4,
    eval_every: int = 100,
    save_every: int = 200,
    eval_batches: int = 8,
    boundary_align_weight: float = 0.30,
    grad_checkpoint: bool = False,
    device_str: Optional[str] = None,
    seed: int = 42,
) -> list[dict]:
    torch.manual_seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"

    config = HNetConfig(gradient_checkpointing=grad_checkpoint)
    model = HNetModel(config).to(device)
    optimizer = build_optimizer(model, base_lr=base_lr)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_ds = ByteStreamDataset(data_dir / "train.bin", seq_len=seq_len, bos_token_id=config.bos_token_id)
    val_ds = ByteStreamDataset(data_dir / "val.bin", seq_len=seq_len, bos_token_id=config.bos_token_id)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: list[dict] = []
    start_step = 0
    train_bytes_seen = 0

    ckpt_path = out_dir / "checkpoint.safetensors"
    state_path = out_dir / "trainer_state.pt"
    metrics_path = out_dir / "training_metrics.json"
    if ckpt_path.exists() and state_path.exists():
        model.load_state_dict(load_file(str(ckpt_path), device=str(device)))
        state = torch.load(state_path, map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"])
        train_bytes_seen = int(state["trainBytesSeen"])
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"Resumed training from step {start_step} ({train_bytes_seen:,} bytes seen).", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng_gen = torch.Generator().manual_seed(seed + start_step)
    bytes_per_step = micro_batch * grad_accum * seq_len

    # Initial step-0 baseline evaluation if starting fresh
    if start_step == 0 and not metrics:
        val_bpb, obs_comp = evaluate_validation(model, val_ds, micro_batch, eval_batches, device, use_amp)
        metrics.append(
            {
                "step": 0,
                "trainBytesSeen": 0,
                "valBpb": round(val_bpb, 4),
                "observedCompressionRatio": round(obs_comp, 4),
            }
        )
        save_checkpoint(out_dir, model, optimizer, scaler, 0, 0, metrics)

    model.train()
    t0 = time.perf_counter()
    last_log_time = t0
    last_log_bytes = train_bytes_seen
    interrupted = False

    try:
        for step in range(start_step + 1, max_steps + 1):
            lr_scale = get_lr_scale(step - 1, max_steps)
            for group in optimizer.param_groups:
                group["lr"] = base_lr * group["lr_mult"] * lr_scale

            # Gently anneal boundary alignment from boundary_align_weight -> 0.2 * boundary_align_weight
            progress = float(step) / float(max(1, max_steps))
            align_w = boundary_align_weight * (1.0 - 0.8 * progress)

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            last_comp_f = 0.0
            for _ in range(grad_accum):
                x, y, bt, bm = train_ds.sample_batch(
                    micro_batch,
                    generator=rng_gen,
                    with_boundary_targets=(boundary_align_weight > 0.0),
                )
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                bt_dev = bt.to(device, non_blocking=True) if bt is not None else None
                bm_dev = bm.to(device, non_blocking=True) if bm is not None else None
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    out = model(
                        x,
                        targets=y,
                        boundary_targets=bt_dev,
                        boundary_mask=bm_dev,
                        boundary_align_weight=align_w,
                    )
                    loss = out["loss"] / grad_accum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss encountered at step {step}: {loss.item()}")
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.item())
                last_comp_f = float(out["compression_f"].item())

            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            train_bytes_seen += bytes_per_step

            # Automatic VRAM safety check on GTX 1650
            if device.type == "cuda" and not model.config.gradient_checkpointing:
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                if peak_gb > 3.0:
                    model.config.gradient_checkpointing = True
                    print(
                        f"[VRAM Guard] Peak VRAM {peak_gb:.2f} GB > 3.0 GB; enabled gradient checkpointing.",
                        flush=True,
                    )

            if step % 10 == 0 or step == start_step + 1 or step == max_steps:
                now = time.perf_counter()
                dt = max(now - last_log_time, 1e-6)
                kbps = ((train_bytes_seen - last_log_bytes) / 1024.0) / dt
                steps_done = step - start_step
                secs_per_step = (now - t0) / max(steps_done, 1)
                eta_min = ((max_steps - step) * secs_per_step) / 60.0
                vram_mb = (
                    f"{torch.cuda.max_memory_allocated(device) / (1024**2):.0f}MB"
                    if device.type == "cuda"
                    else "CPU"
                )
                print(
                    f"[train] step {step:>5}/{max_steps} | loss={step_loss:.4f} | "
                    f"compF={last_comp_f:.3f} (~{1.0 / max(last_comp_f, 1e-4):.2f}B/chunk) | "
                    f"lr={base_lr * lr_scale:.2e} | {kbps:.1f} KB/s | VRAM={vram_mb} | ETA={eta_min:.1f}m",
                    flush=True,
                )
                last_log_time = now
                last_log_bytes = train_bytes_seen

            if step % eval_every == 0 or step == max_steps:
                val_bpb, obs_comp = evaluate_validation(model, val_ds, micro_batch, eval_batches, device, use_amp)
                entry = {
                    "step": step,
                    "trainBytesSeen": train_bytes_seen,
                    "valBpb": round(val_bpb, 4),
                    "observedCompressionRatio": round(obs_comp, 4),
                }
                metrics.append(entry)
                elapsed = time.perf_counter() - t0
                print(
                    f"  [eval] step={step}/{max_steps} | valBpb={val_bpb:.4f} | "
                    f"compF={obs_comp:.4f} (~{1.0 / max(obs_comp, 1e-4):.2f}B/chunk) | "
                    f"elapsed={elapsed / 60.0:.1f}m",
                    flush=True,
                )

            if step % save_every == 0 or step == max_steps:
                save_checkpoint(out_dir, model, optimizer, scaler, step, train_bytes_seen, metrics)
                print(f"  [ckpt] Saved checkpoint at step {step} -> {out_dir}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[train] Ctrl+C detected — saving latest checkpoint before exit...", flush=True)
        current_step = locals().get("step", start_step)
        val_bpb, obs_comp = evaluate_validation(model, val_ds, micro_batch, eval_batches, device, use_amp)
        if not metrics or metrics[-1]["step"] != current_step:
            metrics.append(
                {
                    "step": current_step,
                    "trainBytesSeen": train_bytes_seen,
                    "valBpb": round(val_bpb, 4),
                    "observedCompressionRatio": round(obs_comp, 4),
                }
            )
        save_checkpoint(out_dir, model, optimizer, scaler, current_step, train_bytes_seen, metrics)
        print(f"[train] Safely saved checkpoint at step {current_step}. Run again to resume.", flush=True)

    if interrupted:
        return metrics

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train upgraded byte-level H-Net on GTX 1650.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_v2"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/hnet_v5_pro"))
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--boundary-align-weight", type=float, default=0.30)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        base_lr=args.lr,
        eval_every=args.eval_every,
        save_every=args.save_every,
        eval_batches=args.eval_batches,
        boundary_align_weight=args.boundary_align_weight,
        grad_checkpoint=args.grad_checkpoint,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
