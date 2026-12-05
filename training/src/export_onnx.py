"""Export 4 ONNX graphs (opset 17), apply INT8 dynamic quantization, verify parity, and write manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
import torch

from .model import (
    HNetConfig,
    HNetDecoderStepGraph,
    HNetInspectGraph,
    HNetMainStepGraph,
    HNetModel,
    HNetOuterStepGraph,
)


def compute_architecture_flops(cfg: HNetConfig) -> tuple[int, int]:
    """Compute exact MAC-equivalent FLOPs per byte (outer) and per step (main) for telemetry."""
    d0 = cfg.d_outer
    d1 = cfg.d_main
    # Outer encoder + decoder: 2 blocks each (conv + GRU) + router + residual_proj + lm_head
    conv_flops = 2 * cfg.outer_layers * (2 * d0 * cfg.conv_kernel_size)
    gru_flops = 2 * cfg.outer_layers * (2 * 6 * d0 * d0)
    router_flops = 2 * 2 * d0 * d0
    res_flops = 2 * d0 * d0
    lm_flops = 2 * d0 * cfg.vocab_size
    outer_flops_per_byte = conv_flops + gru_flops + router_flops + res_flops + lm_flops

    # Main network per chunk step: 5 Transformer layers (4 attn linears + 3 SwiGLU linears)
    attn_proj = 4 * 2 * d1 * d1
    swiglu = 3 * 2 * d1 * cfg.mlp_hidden
    main_flops_per_step = cfg.main_layers * (attn_proj + swiglu)
    return int(outer_flops_per_byte), int(main_flops_per_step)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _export_single_graph(
    module: torch.nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    fp32_path: Path,
    int8_path: Path,
) -> None:
    module.eval()
    # Export using TorchScript ONNX exporter (opset 17, dynamo=False) for full opset-17 + ORT Web compatibility
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(module, sample_inputs, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, sample_inputs, str(fp32_path), **export_kwargs)

    model_proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(model_proto)

    # Dynamic INT8 quantization on MatMul/Gemm weights (keeps Conv/GRU/Norms clean in ORT Web WASM)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )


def _verify_fp32_and_int8_parity(
    model: HNetModel,
    fp32_dir: Path,
    int8_dir: Path,
    golden_vectors_path: Path,
) -> dict[str, float]:
    cfg = model.config
    model.eval()
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3

    # 1. Inspect graph parity (PyTorch vs FP32 ONNX)
    inspect_pt = HNetInspectGraph(model).eval()
    inspect_fp32 = ort.InferenceSession(str(fp32_dir / "hnet_inspect.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    inspect_int8 = ort.InferenceSession(str(int8_dir / "hnet_inspect.int8.onnx"), sess_opts, providers=["CPUExecutionProvider"])

    sample_bytes = torch.tensor([[68, 83, 82, 84, 32, 72, 45, 78, 101, 116, 32, 86, 53]], dtype=torch.long)
    with torch.no_grad():
        pt_probs, pt_flags = inspect_pt(sample_bytes)
    ort_probs, ort_flags = inspect_fp32.run(None, {"input_bytes": sample_bytes.numpy()})
    max_err_inspect = float(np.max(np.abs(pt_probs.numpy() - ort_probs)))
    if max_err_inspect >= 1e-4:
        raise AssertionError(f"Inspect FP32 ONNX parity failed: max_abs_err={max_err_inspect}")

    # 2. Step-by-step parity (outer_step + conditional main_step + decoder_step vs full PyTorch forward)
    outer_fp32 = ort.InferenceSession(str(fp32_dir / "hnet_outer_step.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    main_fp32 = ort.InferenceSession(str(fp32_dir / "hnet_main_step.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    dec_fp32 = ort.InferenceSession(str(fp32_dir / "hnet_decoder_step.onnx"), sess_opts, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        full_out = model(sample_bytes)
    pt_logits = full_out["logits"].numpy()  # [1, L, 257]

    enc_conv = np.zeros((cfg.outer_layers, 1, cfg.d_outer, cfg.conv_kernel_size - 1), dtype=np.float32)
    enc_gru = np.zeros((cfg.outer_layers, 1, cfg.d_outer), dtype=np.float32)
    dec_conv = np.zeros((cfg.outer_layers, 1, cfg.d_outer, cfg.conv_kernel_size - 1), dtype=np.float32)
    dec_gru = np.zeros((cfg.outer_layers, 1, cfg.d_outer), dtype=np.float32)
    last_key = np.zeros((1, cfg.d_outer), dtype=np.float32)
    k_cache = np.zeros((cfg.main_layers, 1, cfg.num_heads, cfg.max_main_seq_len, cfg.head_dim), dtype=np.float32)
    v_cache = np.zeros((cfg.main_layers, 1, cfg.num_heads, cfg.max_main_seq_len, cfg.head_dim), dtype=np.float32)
    z_smooth = np.zeros((1, 1, cfg.d_outer), dtype=np.float32)
    main_step_idx = 0

    max_err_step = 0.0
    seq_len = sample_bytes.shape[1]
    for t in range(seq_len):
        b_id = np.array([[int(sample_bytes[0, t].item())]], dtype=np.int64)
        is_first = np.array([1 if t == 0 else 0], dtype=np.int64)
        x_hat, p_t, b_t, enc_conv, enc_gru, last_key = outer_fp32.run(
            None,
            {
                "byte_id": b_id,
                "enc_conv_buf": enc_conv,
                "enc_gru_h": enc_gru,
                "last_key": last_key,
                "is_first": is_first,
            },
        )
        if int(b_t[0]) == 1:
            attn_mask = np.full((1, 1, 1, cfg.max_main_seq_len), -1e4, dtype=np.float32)
            if main_step_idx > 0:
                attn_mask[0, 0, 0, :main_step_idx] = 0.0
            z_hat, k_cur, v_cur = main_fp32.run(
                None,
                {
                    "x_hat": x_hat,
                    "k_cache": k_cache,
                    "v_cache": v_cache,
                    "pos_id": np.array([main_step_idx], dtype=np.int64),
                    "attn_mask": attn_mask,
                },
            )
            k_cache[:, :, :, main_step_idx : main_step_idx + 1, :] = k_cur
            v_cache[:, :, :, main_step_idx : main_step_idx + 1, :] = v_cur
            if main_step_idx == 0:
                z_smooth = z_hat
            else:
                p_val = float(p_t[0])
                z_smooth = p_val * z_hat + (1.0 - p_val) * z_smooth
            main_step_idx += 1

        logits_t, dec_conv, dec_gru = dec_fp32.run(
            None,
            {
                "x_hat": x_hat,
                "z_smooth": z_smooth,
                "dec_conv_buf": dec_conv,
                "dec_gru_h": dec_gru,
            },
        )
        step_err = float(np.max(np.abs(logits_t[0] - pt_logits[0, t])))
        max_err_step = max(max_err_step, step_err)

    if max_err_step >= 1e-4:
        raise AssertionError(f"Step-by-step FP32 ONNX parity failed: max_abs_err={max_err_step}")

    # 3. INT8 boundary agreement on fixtures/golden_vectors.json
    total_bytes = 0
    matched_flags = 0
    if golden_vectors_path.exists():
        golden = json.loads(golden_vectors_path.read_text(encoding="utf-8"))
        vectors = golden.get("vectors", [])
    else:
        vectors = [{"text": "DSRT AI Noitra V5 dynamic chunking preview."}]

    for vec in vectors:
        raw = vec["text"].encode("utf-8")[: cfg.max_inspect_len]
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)[None, :]
        with torch.no_grad():
            _, pt_f = inspect_pt(torch.from_numpy(arr))
        _, int8_f = inspect_int8.run(None, {"input_bytes": arr})
        total_bytes += arr.shape[1]
        matched_flags += int(np.sum(pt_f.numpy() == int8_f))

    agreement = matched_flags / max(total_bytes, 1)
    if agreement < 0.98:
        raise AssertionError(f"INT8 boundary agreement {agreement:.4f} < 0.98")

    return {
        "fp32InspectMaxAbsErr": max_err_inspect,
        "fp32StepMaxAbsErr": max_err_step,
        "int8BoundaryAgreement": agreement,
    }


def export_all(
    checkpoint_dir: Path | None,
    web_models_dir: Path,
    golden_vectors_path: Path,
    allow_untrained: bool = False,
) -> dict[str, Any]:
    if checkpoint_dir is not None and (checkpoint_dir / "config.json").exists():
        cfg = HNetConfig.from_dict(json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8")))
    else:
        cfg = HNetConfig()

    model = HNetModel(cfg).cpu().eval()
    ckpt_file = (checkpoint_dir / "checkpoint.safetensors") if checkpoint_dir is not None else None
    if ckpt_file is not None and ckpt_file.exists():
        model.load_state_dict(load_file(str(ckpt_file), device="cpu"))
    elif not allow_untrained:
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_file}. Pass --allow-untrained to export initialized weights.")

    metrics_src = (checkpoint_dir / "training_metrics.json") if checkpoint_dir is not None else None
    if metrics_src is not None and metrics_src.exists():
        training_metrics = json.loads(metrics_src.read_text(encoding="utf-8"))
    else:
        training_metrics = [
            {"step": 0, "trainBytesSeen": 0, "valBpb": 8.0, "observedCompressionRatio": 0.2}
        ]

    web_models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. hnet_inspect
        _export_single_graph(
            HNetInspectGraph(model),
            (torch.randint(0, 256, (1, 16), dtype=torch.long),),
            input_names=["input_bytes"],
            output_names=["boundary_probs", "boundary_flags"],
            dynamic_axes={
                "input_bytes": {1: "seq_len"},
                "boundary_probs": {1: "seq_len"},
                "boundary_flags": {1: "seq_len"},
            },
            fp32_path=tmp_dir / "hnet_inspect.onnx",
            int8_path=tmp_dir / "hnet_inspect.int8.onnx",
        )

        # 2. hnet_outer_step
        _export_single_graph(
            HNetOuterStepGraph(model),
            (
                torch.tensor([[65]], dtype=torch.long),
                torch.zeros((cfg.outer_layers, 1, cfg.d_outer, cfg.conv_kernel_size - 1), dtype=torch.float32),
                torch.zeros((cfg.outer_layers, 1, cfg.d_outer), dtype=torch.float32),
                torch.zeros((1, cfg.d_outer), dtype=torch.float32),
                torch.tensor([1], dtype=torch.long),
            ),
            input_names=["byte_id", "enc_conv_buf", "enc_gru_h", "last_key", "is_first"],
            output_names=["x_hat", "p_t", "b_t", "next_enc_conv_buf", "next_enc_gru_h", "next_key"],
            dynamic_axes={},
            fp32_path=tmp_dir / "hnet_outer_step.onnx",
            int8_path=tmp_dir / "hnet_outer_step.int8.onnx",
        )

        # 3. hnet_main_step
        _export_single_graph(
            HNetMainStepGraph(model),
            (
                torch.zeros((1, 1, cfg.d_outer), dtype=torch.float32),
                torch.zeros((cfg.main_layers, 1, cfg.num_heads, cfg.max_main_seq_len, cfg.head_dim), dtype=torch.float32),
                torch.zeros((cfg.main_layers, 1, cfg.num_heads, cfg.max_main_seq_len, cfg.head_dim), dtype=torch.float32),
                torch.tensor([0], dtype=torch.long),
                torch.full((1, 1, 1, cfg.max_main_seq_len), -1e4, dtype=torch.float32),
            ),
            input_names=["x_hat", "k_cache", "v_cache", "pos_id", "attn_mask"],
            output_names=["z_hat", "k_cur", "v_cur"],
            dynamic_axes={},
            fp32_path=tmp_dir / "hnet_main_step.onnx",
            int8_path=tmp_dir / "hnet_main_step.int8.onnx",
        )

        # 4. hnet_decoder_step
        _export_single_graph(
            HNetDecoderStepGraph(model),
            (
                torch.zeros((1, 1, cfg.d_outer), dtype=torch.float32),
                torch.zeros((1, 1, cfg.d_outer), dtype=torch.float32),
                torch.zeros((cfg.outer_layers, 1, cfg.d_outer, cfg.conv_kernel_size - 1), dtype=torch.float32),
                torch.zeros((cfg.outer_layers, 1, cfg.d_outer), dtype=torch.float32),
            ),
            input_names=["x_hat", "z_smooth", "dec_conv_buf", "dec_gru_h"],
            output_names=["logits", "next_dec_conv_buf", "next_dec_gru_h"],
            dynamic_axes={},
            fp32_path=tmp_dir / "hnet_decoder_step.onnx",
            int8_path=tmp_dir / "hnet_decoder_step.int8.onnx",
        )

        parity = _verify_fp32_and_int8_parity(model, tmp_dir, tmp_dir, golden_vectors_path)

        file_names = [
            "hnet_inspect.int8.onnx",
            "hnet_outer_step.int8.onnx",
            "hnet_main_step.int8.onnx",
            "hnet_decoder_step.int8.onnx",
        ]
        digests: dict[str, str] = {}
        file_sizes: dict[str, int] = {}
        total_onnx_bytes = 0
        for fname in file_names:
            src = tmp_dir / fname
            dst = web_models_dir / fname
            shutil.copy2(src, dst)
            size = dst.stat().st_size
            total_onnx_bytes += size
            file_sizes[fname] = size
            digests[fname] = _sha256_file(dst)

    outer_flops, main_flops = compute_architecture_flops(cfg)
    last_metric = training_metrics[-1] if training_metrics else {}
    obs_ratio = float(last_metric.get("observedCompressionRatio", 0.2) or 0.2)
    observed_bytes_per_chunk = round(1.0 / max(obs_ratio, 1e-6), 3)

    manifest = {
        "modelId": "dsrt-hnet-0.025b-v5",
        "parameterCount": model.count_parameters(),
        "quantization": "INT8-dynamic",
        "totalOnnxBytes": total_onnx_bytes,
        "fileSizes": file_sizes,
        "sha256": digests,
        "targetCompressionN": cfg.target_compression_n,
        "finalValBpb": float(last_metric.get("valBpb", 8.0)),
        "observedBytesPerChunk": observed_bytes_per_chunk,
        "trainedBytes": int(last_metric.get("trainBytesSeen", 0)),
        "outerFlopsPerByte": outer_flops,
        "mainFlopsPerStep": main_flops,
        "architecture": {
            "dOuter": cfg.d_outer,
            "dMain": cfg.d_main,
            "outerLayers": cfg.outer_layers,
            "convKernelSize": cfg.conv_kernel_size,
            "mainLayers": cfg.main_layers,
            "numHeads": cfg.num_heads,
            "headDim": cfg.head_dim,
            "maxMainSeqLen": cfg.max_main_seq_len,
        },
        "parity": parity,
    }

    (web_models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (web_models_dir / "training_metrics.json").write_text(json.dumps(training_metrics, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 4 quantized INT8 ONNX graphs for browser inference.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs/toy_v1"))
    parser.add_argument("--web-models-dir", type=Path, default=Path("../web/public/models"))
    parser.add_argument("--golden-vectors", type=Path, default=Path("../fixtures/golden_vectors.json"))
    parser.add_argument("--allow-untrained", action="store_true")
    args = parser.parse_args()

    manifest = export_all(
        checkpoint_dir=args.checkpoint_dir,
        web_models_dir=args.web_models_dir,
        golden_vectors_path=args.golden_vectors,
        allow_untrained=args.allow_untrained,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
