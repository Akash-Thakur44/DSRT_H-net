"""H01: Verify strict causality and nonzero gradient flow through routing, outer, and main networks."""

from __future__ import annotations

import torch

from src.model import HNetConfig, HNetModel


def test_strict_causality() -> None:
    torch.manual_seed(7)
    cfg = HNetConfig()
    model = HNetModel(cfg).eval()

    seq = torch.randint(0, 256, (1, 32), dtype=torch.long)
    cutoff = 18
    perturbed = seq.clone()
    perturbed[0, cutoff:] = (perturbed[0, cutoff:] + 73) % 256

    with torch.no_grad():
        out_a = model(seq)
        out_b = model(perturbed)

    # Encoder outputs, boundary scores, and logits at positions < cutoff must be identical
    assert torch.allclose(out_a["x_hat"][:, :cutoff], out_b["x_hat"][:, :cutoff], atol=1e-6)
    assert torch.allclose(out_a["boundary_probs"][:, :cutoff], out_b["boundary_probs"][:, :cutoff], atol=1e-6)
    assert torch.equal(out_a["boundary_flags"][:, :cutoff], out_b["boundary_flags"][:, :cutoff])
    assert torch.allclose(out_a["logits"][:, :cutoff], out_b["logits"][:, :cutoff], atol=1e-5)

    # Confirm positions >= cutoff actually changed so the test is non-vacuous
    assert not torch.allclose(out_a["logits"][:, cutoff:], out_b["logits"][:, cutoff:], atol=1e-5)


def test_gradient_flow_to_all_submodules() -> None:
    torch.manual_seed(11)
    cfg = HNetConfig()
    model = HNetModel(cfg).train()

    x = torch.randint(0, 256, (2, 48), dtype=torch.long)
    y = torch.randint(0, 256, (2, 48), dtype=torch.long)
    out = model(x, targets=y)
    out["loss"].backward()

    assert model.embedding.weight.grad is not None and model.embedding.weight.grad.abs().sum() > 0
    assert model.router.w_q.weight.grad is not None and model.router.w_q.weight.grad.abs().sum() > 0
    assert model.router.w_k.weight.grad is not None and model.router.w_k.weight.grad.abs().sum() > 0
    assert model.outer_encoder.blocks[0].gru.weight_ih_l0.grad.abs().sum() > 0
    assert model.main_blocks[0].q_proj.weight.grad.abs().sum() > 0
    assert model.outer_decoder.blocks[0].conv.weight.grad.abs().sum() > 0
    assert model.lm_head.weight.grad.abs().sum() > 0


def test_parameter_count_within_browser_budget() -> None:
    model = HNetModel(HNetConfig())
    n_params = model.count_parameters()
    assert 16_000_000 <= n_params <= 28_000_000, f"Expected 16M–28M params, got {n_params:,}"
