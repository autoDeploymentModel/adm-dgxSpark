# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""``linear.Plain`` (the indexer's ``weights_proj``, [32, 5,120] bf16) in float64 sums as one Triton launch (G4).

The torch form ``x.double() @ w.double().t()`` runs cuBLAS's DGEMM: at decode widths (1-16 rows) it launches a
split-K kernel with 5 thread blocks, ~275 us a call on sm_121 (the GPU's float64 rate is low), plus a 320-block
conversion of the weight: G4's nsys put ~2.2 ms of every verify window there (8 calls). Here one program a (row,
output) loads the row and the weight row, multiplies in float64 (bf16 / fp32 values widen exactly, so every product
is exact) and adds them in a fixed order: ``BK`` lanes accumulate k ascending in steps of ``BK``, then the lanes are
summed by ``tl.sum``'s fixed tree. That order depends on K alone, never on the number of rows, so a row's value is
the same alone, in a verify window or in a prefill chunk (cuBLAS's split-K choice depends on M).

The sums are float64 like the torch form's; they may differ from cuBLAS's in the last float64 bits (another
order), which the caller's rounding to fp32 / bf16 hides except at a rounding tie of probability ~2^-29 a value.
``TF_DSV41_PLAIN_TRITON`` (1 = on) selects it on CUDA; the CPU twin and every other device keep the torch form.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from . import pdl as P
from .pdl import gdc_launch_dependents, gdc_wait

BK = 256


def enabled() -> bool:
    return (os.environ.get("TF_DSV41_PLAIN_TRITON", "1").strip() or "1") != "0"


@triton.jit
def _plain(X, x_rs, W, w_rs, OUT, K, N, BK: tl.constexpr, PDL: tl.constexpr = False, BF16: tl.constexpr = False):
    if PDL:                                   # G10 (pdl.py, TF_DSV41_PDL): wait for the kernels before, then
        gdc_wait()                            # let the next launch start its prologue
        gdc_launch_dependents()
    r = tl.program_id(0)
    n = tl.program_id(1)
    k = tl.arange(0, BK)
    acc = tl.zeros((BK,), dtype=tl.float64)
    xr = X + r.to(tl.int64) * x_rs
    wr = W + n.to(tl.int64) * w_rs
    for c in range(0, K, BK):
        m = (c + k) < K
        xv = tl.load(xr + c + k, mask=m, other=0.0).to(tl.float64)
        wv = tl.load(wr + c + k, mask=m, other=0.0).to(tl.float64)
        acc += xv * wv
    v = tl.sum(acc, axis=0)
    if BF16:                                  # ``.to(fp32).to(bf16)`` of the float64 sum, both roundings nearest-even
        v = v.to(tl.float32).to(tl.bfloat16)
    tl.store(OUT + r.to(tl.int64) * N + n, v)


def matmul_t(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """x [M, K] (any float dtype), w [N, K] -> float64 [M, N] = x @ w.T in float64 sums, row-invariant.
    ``out_dtype`` bf16 (``branches``, TF_DSV41_BRANCHES): the sums rounded to fp32 and then to bf16 as they are
    stored, the bits of ``.to(fp32).to(bf16)`` after the float64 result without the two cast launches."""

    if out_dtype not in (torch.float64, torch.bfloat16):
        raise ValueError(f"matmul_t: float64 or bf16 output, not {out_dtype}")

    if x.stride(-1) != 1:
        x = x.contiguous()
    if w.stride(-1) != 1:
        w = w.contiguous()
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    if M:
        _plain[(M, N)](x, x.stride(0), w, w.stride(0), out, K, N, BK=BK, num_warps=2,
                       BF16=out_dtype == torch.bfloat16, **P.triton_kw())
    return out


def eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (x.is_cuda and x.dim() == 2 and w.dim() == 2 and w.device == x.device and x.shape[1] == w.shape[1]
            and enabled())


__all__ = ["BK", "eligible", "enabled", "matmul_t"]
