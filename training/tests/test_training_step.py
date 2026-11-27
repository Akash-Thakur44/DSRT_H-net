"""H02: Smoke test GTX 1650 FP16 training safety, VRAM bound, and training_metrics.json emission."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.prepare_data import build_corpus
from src.train import train


def test_training_smoke_and_vram_safety(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"
    # Build small ~0.2 MB local corpus for fast test
    build_corpus(out_dir=data_dir, target_mb=0.2, seed=42, use_hf=False)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if device_str == "cuda":
        torch.cuda.reset_peak_memory_stats()

    metrics = train(
        data_dir=data_dir,
        out_dir=out_dir,
        seq_len=128,
        micro_batch=4,
        grad_accum=2,
        max_steps=4,
        eval_every=2,
        save_every=4,
        eval_batches=2,
        device_str=device_str,
    )

    if device_str == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_gb < 3.4, f"Peak VRAM {peak_gb:.2f} GB exceeded 3.4 GB limit"

    assert (out_dir / "checkpoint.safetensors").exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "training_metrics.json").exists()
    loaded = json.loads((out_dir / "training_metrics.json").read_text(encoding="utf-8"))
    assert len(loaded) >= 2
    assert loaded[0]["step"] == 0
    assert loaded[-1]["step"] == 4
    for row in loaded:
        assert row["valBpb"] > 0
        assert 0.0 < row["observedCompressionRatio"] <= 1.0
