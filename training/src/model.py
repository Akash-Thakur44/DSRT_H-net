"""Pure-PyTorch 1-stage byte-level H-Net (~17M parameters) for GTX 1650 + ONNX export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class HNetConfig:
    vocab_size: int = 257  # 0..255 raw UTF-8 bytes + 256 BOS
    bos_token_id: int = 256
    d_outer: int = 256
    d_main: int = 512
    outer_layers: int = 3
    conv_kernel_size: int = 6
    main_layers: int = 6
    num_heads: int = 8
    head_dim: int = 64
    mlp_hidden: int = 1536
    max_main_seq_len: int = 512
    max_inspect_len: int = 1024
    target_compression_n: float = 6.5
    ratio_loss_alpha: float = 0.08
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "HNetConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    """RMSNorm computed in float32 for numerical stability under FP16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rms * self.weight.float()
        return out.to(orig_dtype)


class CausalOuterBlock(nn.Module):
    """Causal depthwise Conv1d (kernel=4, left-pad=3) + 1-layer GRU with residual + RMSNorm."""

    def __init__(self, d_outer: int = 192, kernel_size: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_outer = d_outer
        self.kernel_size = kernel_size
        self.norm = RMSNorm(d_outer, eps=eps)
        self.conv = nn.Conv1d(
            in_channels=d_outer,
            out_channels=d_outer,
            kernel_size=kernel_size,
            groups=d_outer,
            padding=0,
            bias=True,
        )
        self.gru = nn.GRU(
            input_size=d_outer,
            hidden_size=d_outer,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D0]
        h = self.norm(x)
        h_conv = F.pad(h.transpose(1, 2), (self.kernel_size - 1, 0))
        c = self.conv(h_conv).transpose(1, 2)
        g, _ = self.gru(c)
        return x + g

    def step(
        self,
        x_step: torch.Tensor,
        conv_buf: torch.Tensor,
        gru_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-byte causal step matching forward() bit-for-bit.

        x_step: [B, 1, D0]
        conv_buf: [B, D0, K-1]
        gru_h: [B, D0]
        """
        h = self.norm(x_step)  # [B, 1, D0]
        h_col = h.transpose(1, 2)  # [B, D0, 1]
        window = torch.cat([conv_buf, h_col], dim=2)  # [B, D0, K]
        c = self.conv(window).transpose(1, 2)  # [B, 1, D0]
        next_conv_buf = window[:, :, 1:]  # [B, D0, K-1]
        g, next_gru_h = self.gru(c, gru_h.unsqueeze(0))
        return x_step + g, next_conv_buf, next_gru_h.squeeze(0)


class OuterStack(nn.Module):
    """Stack of CausalOuterBlocks ending with RMSNorm."""

    def __init__(
        self,
        num_layers: int = 2,
        d_outer: int = 192,
        kernel_size: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [CausalOuterBlock(d_outer=d_outer, kernel_size=kernel_size, eps=eps) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_outer, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)

    def step(
        self,
        x_step: torch.Tensor,
        conv_buf: torch.Tensor,
        gru_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step through all stacked blocks.

        conv_buf: [num_layers, B, D0, K-1]
        gru_h: [num_layers, B, D0]
        """
        next_conv_list = []
        next_gru_list = []
        h = x_step
        for idx, block in enumerate(self.blocks):
            h, n_cb, n_gh = block.step(h, conv_buf[idx], gru_h[idx])
            next_conv_list.append(n_cb)
            next_gru_list.append(n_gh)
        return (
            self.final_norm(h),
            torch.stack(next_conv_list, dim=0),
            torch.stack(next_gru_list, dim=0),
        )


def _build_rope_tables(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(0, max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings.

    x: [B, H, T, D]
    cos, sin: [1, 1, T, D/2] or broadcastable
    """
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    cos_f = cos.float()
    sin_f = sin.float()
    out1 = x1 * cos_f - x2 * sin_f
    out2 = x2 * cos_f + x1 * sin_f
    return torch.cat([out1, out2], dim=-1).to(orig_dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MainTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with RoPE and SwiGLU (ONNX opset-17 clean)."""

    def __init__(self, d_main: int = 512, num_heads: int = 8, head_dim: int = 64, mlp_hidden: int = 1376, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_main = d_main
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

        self.attn_norm = RMSNorm(d_main, eps=eps)
        self.q_proj = nn.Linear(d_main, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_main, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_main, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, d_main, bias=False)

        self.mlp_norm = RMSNorm(d_main, eps=eps)
        self.mlp = SwiGLU(d_main, mlp_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, T, D1], attn_bias: [B or 1, 1, T, T]
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias.to(q.dtype)
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.d_main)
        x = x + self.o_proj(ctx)
        x = x + self.mlp(self.mlp_norm(x))
        return x

    def step(
        self,
        x_step: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cos_step: torch.Tensor,
        sin_step: torch.Tensor,
        attn_mask_full: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single chunk step over [k_cache, k_cur] with explicit mask [attn_mask, 0.0].

        x_step: [1, 1, D1]
        k_cache, v_cache: [1, H, MAX_T, D_head]
        cos_step, sin_step: [1, 1, 1, D_head/2]
        attn_mask_full: [1, 1, 1, MAX_T + 1]
        """
        b = x_step.shape[0]
        h = self.attn_norm(x_step)
        q = self.q_proj(h).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k_cur = self.k_proj(h).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v_cur = self.v_proj(h).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos_step, sin_step)
        k_cur = _apply_rope(k_cur, cos_step, sin_step)

        k_all = torch.cat([k_cache, k_cur], dim=2)
        v_all = torch.cat([v_cache, v_cur], dim=2)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale + attn_mask_full.to(q.dtype)
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(b, 1, self.d_main)
        x_out = x_step + self.o_proj(ctx)
        x_out = x_out + self.mlp(self.mlp_norm(x_out))
        return x_out, k_cur, v_cur


class DynamicChunkRouter(nn.Module):
    """Causal cosine-similarity boundary router computed strictly in float32."""

    def __init__(self, d_outer: int = 192) -> None:
        super().__init__()
        self.w_q = nn.Linear(d_outer, d_outer, bias=False)
        self.w_k = nn.Linear(d_outer, d_outer, bias=False)

    def forward(self, x_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute p_t in [0, 1], binary flags b_t, and keys k_t in float32.

        x_hat: [B, L, D0]
        Returns: (boundary_probs [B, L] fp32, boundary_flags [B, L] int64, keys [B, L, D0] fp32)
        """
        with torch.amp.autocast(device_type=x_hat.device.type, enabled=False):
            xf = x_hat.float()
            q = F.linear(xf, self.w_q.weight.float())
            k = F.linear(xf, self.w_k.weight.float())

            b = xf.shape[0]
            first_prob = torch.ones((b, 1), device=xf.device, dtype=torch.float32)
            q_tail = q[:, 1:, :]
            k_prev = k[:, :-1, :]
            dot = (q_tail * k_prev).sum(dim=-1)
            denom = q_tail.norm(dim=-1) * k_prev.norm(dim=-1) + 1e-6
            cos_sim = torch.clamp(dot / denom, -1.0, 1.0)
            tail_probs = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)
            probs = torch.cat([first_prob, tail_probs], dim=1)

            flags = (probs >= 0.5).to(torch.int64)
            return probs, flags, k

    def step(
        self,
        x_hat: torch.Tensor,
        last_key: torch.Tensor,
        is_first: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-byte causal router step.

        x_hat: [1, 1, D0]
        last_key: [1, D0]
        is_first: [1] int64 (1 on very first byte, 0 otherwise)
        """
        with torch.amp.autocast(device_type=x_hat.device.type, enabled=False):
            xf = x_hat.squeeze(1).float()  # [1, D0]
            q_t = F.linear(xf, self.w_q.weight.float())
            k_t = F.linear(xf, self.w_k.weight.float())
            dot = (q_t * last_key.float()).sum(dim=-1)
            denom = q_t.norm(dim=-1) * last_key.float().norm(dim=-1) + 1e-6
            cos_sim = torch.clamp(dot / denom, -1.0, 1.0)
            p_other = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)
            is_first_mask = is_first.to(torch.float32)
            p_t = is_first_mask * 1.0 + (1.0 - is_first_mask) * p_other
            b_t = (p_t >= 0.5).to(torch.int64)
            return p_t, b_t, k_t


class HNetModel(nn.Module):
    """1-stage byte-level H-Net (~17M parameters) for GTX 1650 training and ONNX export."""

    def __init__(self, config: Optional[HNetConfig] = None) -> None:
        super().__init__()
        self.config = config or HNetConfig()
        c = self.config

        self.embedding = nn.Embedding(c.vocab_size, c.d_outer)
        self.outer_encoder = OuterStack(
            num_layers=c.outer_layers,
            d_outer=c.d_outer,
            kernel_size=c.conv_kernel_size,
            eps=c.rms_norm_eps,
        )
        self.router = DynamicChunkRouter(d_outer=c.d_outer)

        # Concatenate shared trainable vector of size D1 - D0 = 320 before Main Network
        self.expand_vec = nn.Parameter(torch.zeros(c.d_main - c.d_outer))
        nn.init.normal_(self.expand_vec, mean=0.0, std=0.02)

        self.main_blocks = nn.ModuleList(
            [
                MainTransformerBlock(
                    d_main=c.d_main,
                    num_heads=c.num_heads,
                    head_dim=c.head_dim,
                    mlp_hidden=c.mlp_hidden,
                    eps=c.rms_norm_eps,
                )
                for _ in range(c.main_layers)
            ]
        )
        self.main_final_norm = RMSNorm(c.d_main, eps=c.rms_norm_eps)

        cos_tbl, sin_tbl = _build_rope_tables(c.max_main_seq_len, c.head_dim, theta=c.rope_theta)
        self.register_buffer("rope_cos", cos_tbl, persistent=False)
        self.register_buffer("rope_sin", sin_tbl, persistent=False)

        self.residual_proj = nn.Linear(c.d_outer, c.d_outer)
        nn.init.normal_(self.residual_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.residual_proj.bias)

        self.outer_decoder = OuterStack(
            num_layers=c.outer_layers,
            d_outer=c.d_outer,
            kernel_size=c.conv_kernel_size,
            eps=c.rms_norm_eps,
        )
        self.lm_head = nn.Linear(c.d_outer, c.vocab_size, bias=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_and_route(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_emb = self.embedding(input_ids)
        x_hat = self.outer_encoder(x_emb)
        probs, flags, _ = self.router(x_hat)
        return x_hat, probs, flags

    def _run_main_network(self, x_main: torch.Tensor, chunk_valid_mask: torch.Tensor) -> torch.Tensor:
        """Run 5-layer RoPE Transformer on packed chunks [B, M_max, D1]."""
        b, m_max, _ = x_main.shape
        device = x_main.device

        # Build RoPE slices for 0..M_max-1
        cos = self.rope_cos[:m_max].view(1, 1, m_max, -1)
        sin = self.rope_sin[:m_max].view(1, 1, m_max, -1)

        # Causal mask [1, 1, M_max, M_max] combined with key padding mask [B, 1, 1, M_max]
        causal = torch.triu(torch.ones((m_max, m_max), device=device, dtype=torch.bool), diagonal=1)
        key_invalid = ~chunk_valid_mask  # [B, M_max]
        combined_invalid = causal.view(1, 1, m_max, m_max) | key_invalid.view(b, 1, 1, m_max)
        # Ensure diagonal is never masked out so softmax never receives all -inf on padded queries
        diag = torch.eye(m_max, device=device, dtype=torch.bool).view(1, 1, m_max, m_max)
        combined_invalid = combined_invalid & ~diag
        attn_bias = torch.zeros((b, 1, m_max, m_max), device=device, dtype=torch.float32)
        attn_bias = attn_bias.masked_fill(combined_invalid, -1e4)

        h = x_main
        for block in self.main_blocks:
            if self.config.gradient_checkpointing and self.training:
                h = checkpoint(block, h, cos, sin, attn_bias, use_reentrant=False)
            else:
                h = block(h, cos, sin, attn_bias)

        h = self.main_final_norm(h)
        return h[:, :, : self.config.d_outer]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        boundary_targets: Optional[torch.Tensor] = None,
        boundary_mask: Optional[torch.Tensor] = None,
        boundary_align_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Full causal forward pass returning logits, routing tensors, and optional loss breakdown."""
        b, seq_len = input_ids.shape
        device = input_ids.device

        x_hat, probs, flags = self.encode_and_route(input_ids)  # probs/flags are float32/int64

        # Guarantee b_{i,0} = 1
        counts = flags.sum(dim=1)  # [B]
        m_max = int(counts.max().item())
        m_max = max(m_max, 1)
        if m_max > self.config.max_main_seq_len:
            raise ValueError(f"Chunk sequence length {m_max} exceeds max_main_seq_len={self.config.max_main_seq_len}")

        # Downsample into packed tensor [B, M_max, D0] (preserving autograd to x_hat & probs)
        x_packed = x_hat.new_zeros((b, m_max, self.config.d_outer))
        p_packed = torch.zeros((b, m_max), device=device, dtype=torch.float32)
        chunk_valid = torch.zeros((b, m_max), device=device, dtype=torch.bool)

        for i in range(b):
            idx = torch.nonzero(flags[i] == 1, as_tuple=False).squeeze(-1)
            m_i = idx.numel()
            x_packed[i, :m_i] = x_hat[i, idx]
            p_packed[i, :m_i] = probs[i, idx]
            chunk_valid[i, :m_i] = True

        # Dimension expansion D0=192 -> D1=512
        expand = self.expand_vec.to(x_packed.dtype).view(1, 1, -1).expand(b, m_max, -1)
        x_main = torch.cat([x_packed, expand], dim=-1)

        # Main Network M
        z_hat_packed = self._run_main_network(x_main, chunk_valid)  # [B, M_max, D0]

        # EMA smoothing and STE upsampling strictly in float32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            z_hat_f = z_hat_packed.float()
            p_pack_f = p_packed.float()
            z_bars: list[torch.Tensor] = [z_hat_f[:, 0, :]]
            for m in range(1, m_max):
                pm = p_pack_f[:, m : m + 1]
                z_bars.append(pm * z_hat_f[:, m, :] + (1.0 - pm) * z_bars[-1])
            z_bar = torch.stack(z_bars, dim=1)  # [B, M_max, D0]

            # Gather smoothed vector corresponding to each byte position t
            chunk_idx = torch.cumsum(flags, dim=1) - 1  # [B, L] in [0, M_i - 1]
            batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, seq_len)
            z_tilde = z_bar[batch_idx, chunk_idx]  # [B, L, D0]

            flags_f = flags.float()
            c_t = flags_f * probs + (1.0 - flags_f) * (1.0 - probs)
            ste_c = c_t + (1.0 - c_t).detach()
            dechunk = ste_c.unsqueeze(-1) * z_tilde  # [B, L, D0] float32

        # Residual stream separation
        res_out = self.residual_proj(x_hat)
        z0 = dechunk.to(res_out.dtype) + res_out

        # Outer Decoder D0 + LM head
        dec_out = self.outer_decoder(z0)
        logits = self.lm_head(dec_out)

        result: dict[str, torch.Tensor] = {
            "logits": logits,
            "x_hat": x_hat,
            "boundary_probs": probs,
            "boundary_flags": flags,
            "z_bar": z_bar,
            "dechunk": dechunk,
        }

        if targets is not None:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                loss_ar = F.cross_entropy(
                    logits.float().view(-1, self.config.vocab_size),
                    targets.view(-1),
                )
                # Per-sequence ratio loss prevents easy/repetitive sequences from subsidizing English
                f_seq = flags_f.mean(dim=1)
                g_seq = probs.mean(dim=1)
                n0 = self.config.target_compression_n
                loss_ratio_seq = (n0 / (n0 - 1.0)) * (
                    (n0 - 1.0) * f_seq * g_seq + (1.0 - f_seq) * (1.0 - g_seq)
                )
                loss_ratio = loss_ratio_seq.mean()
                f_ratio = f_seq.mean()
                g_ratio = g_seq.mean()

                loss_align = logits.new_zeros((), dtype=torch.float32)
                if boundary_targets is not None and boundary_align_weight > 0.0:
                    # Exclude position 0 (always p_0 = 1.0) from BCE alignment
                    p_tail = probs[:, 1:].clamp(1e-5, 1.0 - 1e-5)
                    t_tail = boundary_targets[:, 1:].float()
                    bce = -(t_tail * torch.log(p_tail) + (1.0 - t_tail) * torch.log(1.0 - p_tail))
                    if boundary_mask is not None:
                        m_tail = boundary_mask[:, 1:].float()
                        denom = m_tail.sum().clamp_min(1.0)
                        loss_align = (bce * m_tail).sum() / denom
                    else:
                        loss_align = bce.mean()

                loss_total = (
                    loss_ar
                    + self.config.ratio_loss_alpha * loss_ratio
                    + boundary_align_weight * loss_align
                )
                result["loss"] = loss_total
                result["loss_ar"] = loss_ar
                result["loss_ratio"] = loss_ratio
                result["loss_align"] = loss_align
                result["compression_f"] = f_ratio
                result["compression_g"] = g_ratio

        return result


# ---------------------------------------------------------------------------
# Explicit-state ONNX export wrapper modules (4 graphs, opset 17, zero If ops)
# ---------------------------------------------------------------------------


class HNetInspectGraph(nn.Module):
    """Graph 1: input_bytes [1, L] -> boundary_probs [1, L], boundary_flags [1, L]."""

    def __init__(self, model: HNetModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_bytes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, probs, flags = self.model.encode_and_route(input_bytes)
        return probs, flags


class HNetOuterStepGraph(nn.Module):
    """Graph 2: 1-byte step through Outer Encoder + Router."""

    def __init__(self, model: HNetModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        byte_id: torch.Tensor,
        enc_conv_buf: torch.Tensor,
        enc_gru_h: torch.Tensor,
        last_key: torch.Tensor,
        is_first: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_emb = self.model.embedding(byte_id)  # [1, 1, D0]
        x_hat, next_conv_buf, next_gru_h = self.model.outer_encoder.step(x_emb, enc_conv_buf, enc_gru_h)
        p_t, b_t, next_key = self.model.router.step(x_hat, last_key, is_first)
        return x_hat, p_t, b_t, next_conv_buf, next_gru_h, next_key


class HNetMainStepGraph(nn.Module):
    """Graph 3: 1-chunk step through Main Network M (invoked by Web Worker only when b_t == 1)."""

    def __init__(self, model: HNetModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x_hat: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_id: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_hat: [1, 1, 192]
        # k_cache, v_cache: [5, 1, 8, 512, 64]
        # pos_id: [1] int64
        # attn_mask: [1, 1, 1, 512] float32
        expand = self.model.expand_vec.view(1, 1, -1)
        h = torch.cat([x_hat, expand], dim=-1)  # [1, 1, 512]

        cos_step = self.model.rope_cos.index_select(0, pos_id).view(1, 1, 1, -1)
        sin_step = self.model.rope_sin.index_select(0, pos_id).view(1, 1, 1, -1)
        zero_cur = torch.zeros((1, 1, 1, 1), dtype=attn_mask.dtype, device=attn_mask.device)
        attn_mask_full = torch.cat([attn_mask, zero_cur], dim=3)  # [1, 1, 1, 513]

        k_cur_list = []
        v_cur_list = []
        for idx, block in enumerate(self.model.main_blocks):
            h, k_cur_l, v_cur_l = block.step(
                h,
                k_cache[idx],
                v_cache[idx],
                cos_step,
                sin_step,
                attn_mask_full,
            )
            k_cur_list.append(k_cur_l)
            v_cur_list.append(v_cur_l)

        h = self.model.main_final_norm(h)
        z_hat = h[:, :, : self.model.config.d_outer]
        k_cur = torch.stack(k_cur_list, dim=0)  # [5, 1, 8, 1, 64]
        v_cur = torch.stack(v_cur_list, dim=0)  # [5, 1, 8, 1, 64]
        return z_hat, k_cur, v_cur


class HNetDecoderStepGraph(nn.Module):
    """Graph 4: Residual linear merge + Outer Decoder D0 + LM head."""

    def __init__(self, model: HNetModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x_hat: torch.Tensor,
        z_smooth: torch.Tensor,
        dec_conv_buf: torch.Tensor,
        dec_gru_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = z_smooth + self.model.residual_proj(x_hat)
        dec_out, next_dec_conv_buf, next_dec_gru_h = self.model.outer_decoder.step(
            z0, dec_conv_buf, dec_gru_h
        )
        logits = self.model.lm_head(dec_out).squeeze(1)  # [1, 257]
        return logits, next_dec_conv_buf, next_dec_gru_h
