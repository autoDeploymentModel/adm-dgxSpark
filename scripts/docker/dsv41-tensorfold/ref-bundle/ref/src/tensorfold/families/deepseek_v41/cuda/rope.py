# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""DeepSeek-V4.1 RoPE: GPT-J interleaved pairs on the LAST ``rope_dim`` dims, two flavours a layer, as tables.

Math reference: vLLM ``models/deepseek_v4_1/common/rope.py`` and ``rotary_embedding/deepseek_scaling_rope.py``
(Apache-2.0; no code copied):

- compressed layers (ratio > 0): theta ``compress_rope_theta`` (160,000) with DeepSeek YaRN (factor 16 over an
  original 65,536 positions, beta_fast 32, beta_slow 1, mscale 1);
- sliding-window-only layers (ratio 0: layers 0-1 and the DSpark blocks): theta ``rope_theta`` (10,000), plain.

A ``Table`` is ``[max_pos, rope_dim]`` fp32: the cos of each pair frequency, then the sin (the layout vLLM's
``cos_sin_cache`` has and ``csa2.rows.cos_sin`` reads). Angles are ``fp32(t) * fp32(inv_freq)`` in fp32, so a
table entry equals the one computed on the fly for that position (engine/reference/rope.py, bit for bit).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from . import numerics as N

F32 = torch.float32
BLOCK_ELEMS = 8192         # angles a cos / sin call when a table is built (Table.build)


def inplace() -> bool:
    """``TF_DSV41_ROPE_INPLACE`` (G7; 0 = off): the query / index-query RoPE rotates the bf16 projection in place
    (``Table.apply_`` -> ``rope_fused.apply_``) instead of a widened fp32 copy into a new bf16 tensor. G5 nsys at
    2,048 rows: the fp32 copy 0.87 ms + the kernel 0.92 ms a layer; in place only the 64 RoPE dims of each head
    move. The same bits (bf16 widens exactly; the NoPE dims' bf16 rounding of a bf16 value is the value)."""

    return (os.environ.get("TF_DSV41_ROPE_INPLACE", "0").strip() or "0") != "0"


def _correction_dim(num_rotations: float, dim: int, base: float, max_pos: int) -> float:
    return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def inv_freq(rope_dim: int, base: float, factor: float = 1.0, original_max: int = 65536, beta_fast: float = 32.0,
             beta_slow: float = 1.0) -> torch.Tensor:
    """[rope_dim / 2] fp32 pair frequencies; ``factor`` 1 is plain RoPE, > 1 DeepSeek's YaRN blend."""

    pos_freqs = base ** (torch.arange(0, rope_dim, 2, dtype=F32) / rope_dim)
    extrapolation = 1.0 / pos_freqs
    if factor == 1.0:
        return extrapolation
    interpolation = 1.0 / (factor * pos_freqs)
    low = math.floor(_correction_dim(beta_fast, rope_dim, base, original_max))
    high = math.ceil(_correction_dim(beta_slow, rope_dim, base, original_max))
    low, high = max(low, 0), min(high, rope_dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(rope_dim // 2, dtype=F32) - low) / (high - low)).clamp(0, 1)
    mask = 1 - ramp
    return interpolation * (1 - mask) + extrapolation * mask


@dataclass
class Table:
    """cos / sin of every position below ``cs.shape[0]`` for one layer flavour."""

    cs: torch.Tensor            # [max_pos, rope_dim] fp32: cos half, then sin half
    rope_dim: int

    @classmethod
    def build(cls, freqs: torch.Tensor, max_pos: int, device="cpu") -> "Table":
        """Entries are a function of (position, freqs) alone, never of ``max_pos`` (G12 bug 3): torch's CPU cos / sin
        give other bits for an element depending on where it falls in the call (vector body vs scalar tail, one
        thread's chunk vs another's), so one call over [max_pos, F] made a position's entry depend on the table's
        length. The forward's length is ``limit + pchunk`` (the segment size), which made the fast tag's prefill
        depend on the segmentation (G7's 1-ulp rows). Built in fixed blocks of ``BLOCK_ELEMS`` angles (below
        ATen's 32,768 parallel grain: one thread, the same call shape every block), the last block padded."""

        f = freqs.to(F32).reshape(-1)
        per = max(1, BLOCK_ELEMS // max(1, f.numel()))        # positions a block
        n = -(-max(0, int(max_pos)) // per) * per
        t = torch.arange(n, dtype=F32).view(-1, per)
        parts = []
        for blk in t:
            ang = blk[:, None] * f[None, :]
            parts.append(torch.cat([torch.cos(ang), torch.sin(ang)], 1))
        cs = torch.cat(parts)[:max_pos] if parts else torch.empty((0, 2 * f.numel()), dtype=F32)
        return cls(cs.contiguous().to(device), 2 * f.numel())

    def cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.cs.index_select(0, positions.reshape(-1).to(device=self.cs.device, dtype=torch.long))
        half = self.rope_dim // 2
        return rows[:, :half], rows[:, half:]

    def apply(self, x: torch.Tensor, positions: torch.Tensor, inverse: bool = False,
              dtype: torch.dtype | None = None) -> torch.Tensor:
        """Rotate the last ``rope_dim`` dims of x [T, ..., D] at ``positions`` [T] (GPT-J pairs); fp32 math (the
        kernels' and the reference's), the result in ``dtype``. On CUDA, [T, H, Dh] to bf16 is one launch with the
        same bits (``rope_fused``)."""

        if x.is_cuda and N.ACC == F32:
            from . import rope_fused

            if rope_fused.eligible(x, positions, self.rope_dim, dtype):
                return rope_fused.apply(x, self.cs, positions, self.rope_dim, inverse)
        x = x.to(N.ACC)
        cos, sin = self.cos_sin(positions)
        if inverse:
            sin = -sin
        shape = (cos.shape[0],) + (1,) * (x.dim() - 2) + (cos.shape[1],)
        cos, sin = cos.reshape(shape).to(x.device, x.dtype), sin.reshape(shape).to(x.device, x.dtype)
        rot = x[..., -self.rope_dim:]
        even, odd = rot[..., 0::2], rot[..., 1::2]
        out = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
        return torch.cat((x[..., :-self.rope_dim], out), dim=-1).to(dtype or N.ACC)


    def apply_(self, x: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        """``apply(x, positions, dtype=dtype)``'s values; in place (x returned) when x is a bf16 [T, H, Dh] CUDA
        tensor the fused kernel takes (``rope_fused.apply_``), a new tensor otherwise."""

        if x.is_cuda and N.ACC == F32 and x.dtype == torch.bfloat16 and x.stride(-1) == 1:
            from . import rope_fused

            if rope_fused.eligible(x, positions, self.rope_dim, dtype):
                return rope_fused.apply_(x, self.cs, positions, self.rope_dim)
        return self.apply(x, positions, dtype=dtype)


def tables(cfg, max_pos: int, device="cpu") -> dict[int, Table]:
    """{0: the window-only layers' table, 1: the compressed layers'} for a ``config.Config``."""

    r = cfg.rope
    plain = inv_freq(cfg.qk_rope_head_dim, r.rope_theta)
    if r.yarn:
        comp = inv_freq(cfg.qk_rope_head_dim, r.compress_rope_theta, r.factor, r.original_max_position_embeddings,
                        r.beta_fast, r.beta_slow)
    else:
        comp = inv_freq(cfg.qk_rope_head_dim, r.compress_rope_theta)
    return {0: Table.build(plain, max_pos, device), 1: Table.build(comp, max_pos, device)}
