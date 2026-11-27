"""H03: Verify 4-graph ONNX export, INT8 size <= 25 MB, FP32 parity, and INT8 agreement."""

from __future__ import annotations

import json
from pathlib import Path

from src.export_onnx import export_all

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "golden_vectors.json"


def test_onnx_export_and_parity(tmp_path: Path) -> None:
    web_models_dir = tmp_path / "models"
    manifest = export_all(
        checkpoint_dir=None,
        web_models_dir=web_models_dir,
        golden_vectors_path=GOLDEN_PATH,
        allow_untrained=True,
    )

    assert manifest["quantization"] == "INT8-dynamic"
    assert manifest["totalOnnxBytes"] <= 25 * 1024 * 1024, (
        f"Total ONNX bytes {manifest['totalOnnxBytes']} > 25 MB"
    )
    assert manifest["parity"]["fp32InspectMaxAbsErr"] < 1e-4
    assert manifest["parity"]["fp32StepMaxAbsErr"] < 1e-4
    assert manifest["parity"]["int8BoundaryAgreement"] >= 0.98

    for fname in (
        "hnet_inspect.int8.onnx",
        "hnet_outer_step.int8.onnx",
        "hnet_main_step.int8.onnx",
        "hnet_decoder_step.int8.onnx",
        "manifest.json",
        "training_metrics.json",
    ):
        assert (web_models_dir / fname).exists()

    parsed_manifest = json.loads((web_models_dir / "manifest.json").read_text(encoding="utf-8"))
    assert parsed_manifest["modelId"] == "dsrt-hnet-0.02b-v5-preview"

    # Also verify L=1 and L=64 dynamic sequence lengths work cleanly in INT8 inspect session
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(web_models_dir / "hnet_inspect.int8.onnx"), providers=["CPUExecutionProvider"])
    for seq_len in (1, 64):
        probs, flags = sess.run(None, {"input_bytes": np.full((1, seq_len), 65, dtype=np.int64)})
        assert probs.shape == (1, seq_len)
        assert flags.shape == (1, seq_len)
        assert abs(float(probs[0, 0]) - 1.0) < 1e-5
        assert int(flags[0, 0]) == 1
