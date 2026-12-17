# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Logits as the kit sees them, and a top-k whose ties go to the lower token id.

The kit's head (an EXL3 linear) returns bf16 logits, and vLLM's greedy sampler takes their ``argmax``: the first
(lowest) id among equal values. Its ``prompt_logprobs`` show it: every top-1 / top-2 margin is a multiple of 1/16
(G2: 0, 0.125, 0.25, ... 1.5625), and at all 8 exact ties among G2's first-copy misses the kit took the lower id while
our fp32 logits took the higher one. So the forward rounds the head's output to bf16 (``numerics.LOGITS``) and every
choice uses ``top``: value descending, then id ascending, whatever the kernel's own tie order.

``keys`` maps bf16-valued fp32 logits to int32 keys that sort the same way: the float's order-preserving integer image
with its low 16 bits (zero for bf16 values) replaced by ``65535 - column``. A rank's vocabulary half (64,640 columns)
fits; wider rows (one-rank tests with a large vocabulary, or float64 logits of the exact twins) take a stable sort.
"""

from __future__ import annotations

import torch

from . import numerics as N

COLS = 1 << 16


def kit_logits(x: torch.Tensor) -> torch.Tensor:
    """The head's fp32 output rounded through ``numerics.LOGITS`` (bf16; float64 = unchanged in ``exact()``)."""

    if N.LOGITS == x.dtype or N.LOGITS == N.ACC:
        return x
    return x.to(N.LOGITS).to(x.dtype)


def keys(lg: torch.Tensor) -> torch.Tensor:
    """int32 [R, C] keys of bf16-valued fp32 logits [R, C]: larger key = larger value, then lower column."""

    bits = (lg + 0.0).contiguous().view(torch.int32)          # -0.0 + 0.0 = +0.0: equal values, equal keys
    mono = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    col = torch.arange(lg.shape[-1], device=lg.device, dtype=torch.int32)
    return (mono & -COLS) | (COLS - 1 - col)


def _bf16_valued(lg: torch.Tensor) -> bool:
    """fp32 logits the forward rounded (``kit_logits`` with LOGITS = bf16), on 16-bit columns (no device sync)."""

    return lg.dtype == torch.float32 and N.LOGITS == torch.bfloat16 and lg.shape[-1] <= COLS


def top(lg: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(values, columns) of each row's best ``k``: value descending, ties by the lower column. ``lg`` must come from
    ``kit_logits`` (or be any float tensor when LOGITS is not bf16: a stable sort then)."""

    k = min(int(k), lg.shape[-1])
    if _bf16_valued(lg):
        _, cols = torch.topk(keys(lg), k, dim=-1)
    else:
        _, cols = torch.sort(lg, dim=-1, descending=True, stable=True)
        cols = cols[..., :k]
    return torch.gather(lg, -1, cols), cols


def argmax(lg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(value, column) of each row's maximum, the lowest column among equal values."""

    v, c = top(lg, 1)
    return v[..., 0], c[..., 0]


def kit_partial(x: torch.Tensor) -> torch.Tensor:
    """A rank's fp32 partial (attention ``wo_b``, the MoE) as the kit exchanges it: bf16 (vLLM's row-parallel output
    before its bf16 all-reduce; the mHC boundary then rounds the sum to bf16 as the all-reduce does). Unchanged when
    ``numerics.KIT_ROUNDING`` is off (and in ``exact()``)."""

    if not N.KIT_ROUNDING or x.dtype != torch.float32:
        return x
    return x.to(torch.bfloat16).to(torch.float32)


def kit_weights(w: torch.Tensor) -> torch.Tensor:
    """Routed expert weights (renormalized x 1.5) as the kit's EXL3 expert kernels take them: fp16."""

    if not N.KIT_ROUNDING or w.dtype not in (torch.float32, torch.float64):
        return w
    return w.to(torch.float16).to(w.dtype)


__all__ = ["argmax", "keys", "kit_logits", "kit_partial", "kit_weights", "top"]
