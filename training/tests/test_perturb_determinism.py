"""H06: Verify perturbation engine determinism and golden vector consistency."""

from __future__ import annotations

import json
from pathlib import Path

from src.perturb import PERTURBATION_KINDS, apply_perturbation

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "golden_vectors.json"


def test_golden_vectors_match_perturbations() -> None:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    seed = int(data["seed"])
    vectors = data["vectors"]
    assert len(vectors) >= 5

    for vec in vectors:
        text = vec["text"]
        # Validate UTF-8 clean round-trip
        assert text.encode("utf-8").decode("utf-8") == text
        for kind in PERTURBATION_KINDS:
            expected = vec["perturbations"][kind]
            actual = apply_perturbation(text, kind, seed=seed)
            assert actual == expected, f"Mismatch for {vec['id']} ({kind}): {actual!r} != {expected!r}"
