# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Fast prefill kernels for DeepSeek-V4.1-Flash (``TF_DSV41_PREFILL_KERNELS=fast``): prompt rows through GEMMs that
decode a weight once a segment instead of once every 16 rows, with the engine's exactness kept by a session tag
(GLM patches/0080 / 0085, ``glm5_next/spark/fastpf.py``).

Why. The decode kernels (upstream ``Exl3Linear``'s 1-128-row path, the grouped expert kernels) decode the EXL3
trellis again for every 16 rows, which makes a prompt row cost the same at 2,048 rows as at 16. Here, in prefill
runs only:

- the dense EXL3 linears (attention, compressor, indexer, Engram ``wkv``) run upstream's ``exl3.prefill.matmul``:
  W_q decoded once a call into a workspace, then a fixed-tile fp16 GEMM with the Hadamard epilogue; wide layers in
  column blocks so the workspace stays under ``TF_DSV41_PREFILL_WS_MIB`` (64): each 128-column block is its own
  program, so the blocks do not change a bit; ``TF_DSV41_PF_DENSE=fused`` (G16, ``pfdense``) decodes the trellis
  inside the GEMM instead (no workspace, one launch a layer), the same bits;
- the shared expert (``prefill_moe``) runs as three such GEMMs over all of the segment's rows, the routed experts
  through upstream's grouped kernels (or ``TF_DSV41_FAST_EXPERTS=tc``: ``prefill_moe``'s Triton kernel).

Exactness (the GLM 0085 argument, restated for this family):

1. Every fast kernel is ROW-INDEPENDENT: tiles fixed by the weight's shape, K in a fixed order, no split-K chosen by
   the row count, no atomics; a row's bits never depend on its segment-mates or the segment's length. So the state
   after a fast prefill of tokens t[0:n] is a function of t[0:n] alone, whatever the segments (tests:
   ``test_dsv41_prefill_fast``).
2. Fast rows differ from decode rows (new arithmetic). Hence a session tag of their own (``tag_grid``: entries of
   the exact tag never resume fast prompts and back), and no TURN snapshots under it (``rounds.Executor``): a turn's
   end holds rows of the reply written by the row-invariant decode kernels, which a fresh fast prefill of the next
   prompt would not reproduce. Prompt snapshots (at the replay point, before the decode rows) are kept; a next turn
   resumes there and prefills the rest of the old prompt, the reply and the new tokens through the fast path.
3. Decode, verify, DSpark, the head and the last prompt token (the first verify row, ``finish_prompt``) never run
   fast kernels, so drafted == serial holds (the prefill is deterministic) and batched == alone (row-independent).

On the CPU the twin's fast variant (``FastLinear`` over ``linear.Dense``) rounds each output through fp16 first:
other bits, row-independent, so the tests see the tag mechanics. ``active()`` is thread-local (the TP tests run each
rank on a thread).
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import replace

import torch

from . import numerics as N

ENV = "TF_DSV41_PREFILL_KERNELS"
_TL = threading.local()
_WS: dict = {}


def mode() -> str:
    """``TF_DSV41_PREFILL_KERNELS``: fast (default since G4) or exact (prompt rows == decode rows)."""

    v = (os.environ.get(ENV, "fast").strip().lower() or "fast")
    if v not in ("exact", "fast"):
        raise ValueError(f"{ENV}={v!r}: expected exact or fast")
    return v


def experts_variant() -> int:
    """``TF_DSV41_FAST_EXPERTS``: the routed experts of fast prefill runs: 0 = upstream's grouped kernels, 1 = ``tc``
    (``prefill_moe``'s Triton kernel: other bits, hence another tag), 2 = ``gm`` (default since G6; ``x3gm``: CUDA,
    the trellis decoded once a 64-member pass into the mma A fragment, one 2,048-row block a segment; its own tag).
    G6 on the real weights: gm 18.1 vs grouped 60.0 ms a 2,048-row layer segment (1.16x its DRAM floor), prefill
    1,314 / 1,390 / 1,397 / 1,365 tok/s at 8K / 32K / 64K / 128K (G5 grouped: 931 / 965 / 965 / 949). G4: tc
    ~175-290 tok/s."""

    v = (os.environ.get("TF_DSV41_FAST_EXPERTS", "gm").strip().lower() or "gm")
    if v not in ("grouped", "tc", "gm"):
        raise ValueError(f"TF_DSV41_FAST_EXPERTS={v!r}: expected grouped, tc or gm")
    return {"grouped": 0, "tc": 1, "gm": 2}[v]


def attn_variant() -> int:
    """``TF_DSV41_PREFILL_ATTN`` (G7): the CSA2 attention of fast prefill runs: 0 = ``chunks`` (the decode path's
    chunk + merge kernels, default), 1 = ``fused`` (``csa2.attn_pf``: one softmax pass a row, other bits)."""

    v = (os.environ.get("TF_DSV41_PREFILL_ATTN", "chunks").strip().lower() or "chunks")
    if v not in ("chunks", "fused"):
        raise ValueError(f"TF_DSV41_PREFILL_ATTN={v!r}: expected chunks or fused")
    return {"chunks": 0, "fused": 1}[v]


def copies() -> bool:
    """``TF_DSV41_PF_COPIES`` (G16, default 0): the fast prefill run's data movement trimmed, the same bits.

    - a one-segment run takes the attention core's output tensor as is (no ``o[a:b] = ...`` copy: 67 MB at 2,048 rows);
    - the fused prefill attention (``csa2.attn_pf``) stores its output group-major ([groups, R, 8 heads x 512]), so
      every ``wo_a`` group reads a contiguous slice (no ``.contiguous()`` copy a group: 4 x 17 MB);
    - each ``wo_a`` group's GEMM writes its columns of ``z`` in place (no ``torch.cat``);
    - with bf16 prefill exchanges (``TF_DSV41_PREFILL_GATHER=bf16``, kit rounding): ``wo_b`` rounds its sums to bf16
      in the GEMM's store (the same RNE as the ``.to(bf16)`` before the exchange) and the MoE's partial is one
      ``bf16(routed + shared)`` kernel (the same fp32 add and RNE as ``out += shared`` then ``.to(bf16)``).

    G5's nsys at 2,048 rows: ~1.9 ms a layer of copies and casts. Nothing changes a value: only where and in which
    dtype a value already rounded so is stored."""

    return (os.environ.get("TF_DSV41_PF_COPIES", "0").strip() or "0") not in ("0", "off", "no", "false")


def gemm_tiles(k: int, n: int) -> tuple[int, int, int, int, int]:
    """(BM, BK, warps, stages, group) of the prefill GEMM (upstream ``exl3.prefill._gemm``): upstream's ``tiles``
    unless ``TF_DSV41_PREFILL_TILES`` = ``BM,BK,WARPS,STAGES,GROUP`` (G16, a sweep knob). Every choice keeps each
    output's fp32 accumulator a chain of k16 ``mma.sync`` steps in ascending K (Triton's MMAv2 dot over BK walks K in
    16-steps in order; BM / warps / stages / group only move which warp holds an output and when its loads issue), and
    the tiles are a function of the shape alone, so rows stay independent of their segment. Same bits by
    construction; the GPU test ``test_prefill_tiles_same_bits`` checks it, since it rests on Triton's lowering."""

    from tensorfold.cuda.exl3 import prefill as P

    raw = os.environ.get("TF_DSV41_PREFILL_TILES", "").strip()
    if not raw:
        return P.tiles(k, n)
    try:
        bm, bk, warps, stages, group = (int(v) for v in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"TF_DSV41_PREFILL_TILES={raw!r}: expected BM,BK,WARPS,STAGES,GROUP") from exc
    if bm not in (64, 128, 256) or bk not in (16, 32, 64) or warps not in (4, 8) or not 1 <= stages <= 5 \
            or group < 1 or k % bk:
        raise ValueError(f"TF_DSV41_PREFILL_TILES={raw!r}: BM 64 / 128 / 256, BK 16 / 32 / 64 dividing K={k}, "
                         "4 / 8 warps, 1-5 stages, group >= 1")
    return bm, bk, warps, stages, group


def tag_grid() -> int:
    """The session tag's prefill field (``sessions.Tag.grid``): 0 for exact; fast prompts on the 16-token snapshot
    grid, one value a fast kernel set (16: grouped routed experts, 32: tc, 48: gm; + 1 with the fused prefill
    attention, G7)."""

    return 0 if mode() == "exact" else 16 * (1 + experts_variant()) + attn_variant()


@contextmanager
def fast(on: bool = True):
    """The forward's prefill runs: fast kernels for this thread's calls while ``on``."""

    old = getattr(_TL, "on", False)
    _TL.on = bool(on)
    try:
        yield
    finally:
        _TL.on = old


def active() -> bool:
    return getattr(_TL, "on", False)


def workspace(device):
    """One upstream ``prefill.Workspace`` a device (calls run in order on one stream; never shrinks)."""

    key = str(device)
    ws = _WS.get(key)
    if ws is None:
        from tensorfold.cuda.exl3.prefill import Workspace

        ws = _WS[key] = Workspace()
    return ws


def workspace_bytes() -> int:
    return sum(ws.nbytes() for ws in _WS.values())


def ws_limit() -> int:
    mib = int(os.environ.get("TF_DSV41_PREFILL_WS_MIB", "") or 64)
    return max(1, mib) << 20


def column_blocks(lin, limit: int) -> list:
    """An upstream ``Exl3Linear`` ("strips" layout) as sub-layers of whole 128-column blocks, each one's decoded W_q
    (K x N_c fp16) within ``limit`` bytes; the layer itself when it fits or is stored otherwise."""

    k, n = lin.k, lin.n
    # a strip is the leading dimension of both "strips" and dense3's "lanes" words (TF_DSV41_DENSE_V3)
    if k * n * 2 <= limit or getattr(lin, "layout", "strips") not in ("strips", "lanes"):
        return [(0, lin)]
    per = max(1, limit // (k * 2 * 128))           # 128-column blocks a sub-layer
    out = []
    for b0 in range(0, n // 128, per):
        b1 = min(n // 128, b0 + per)
        c0, c1 = 128 * b0, 128 * b1
        sub = replace(lin, words=lin.words[b0:b1], svh=lin.svh[c0:c1],
                      bias=None if lin.bias is None else lin.bias[c0:c1], n=c1 - c0)
        out.append((c0, sub))
    return out


def matmul(lin, x: torch.Tensor, dtype: torch.dtype, parts=None, out: torch.Tensor | None = None) -> torch.Tensor:
    """y [M, N] = x @ W through upstream's ``prefill.matmul`` (column blocks: ``parts``), rounded to ``dtype``.
    ``out`` (G16): an [M, N] view of that dtype with unit column stride to write into (any row stride)."""

    from tensorfold.cuda.exl3.prefill import matmul as pmm

    from . import dense3 as D3

    x = x.contiguous()
    if out is None:
        out = torch.empty((x.shape[0], lin.n), dtype=dtype, device=x.device)
    elif out.shape != (x.shape[0], lin.n) or out.dtype != dtype or out.stride(1) != 1:
        raise ValueError(f"prefill matmul: out {tuple(out.shape)} {out.dtype} for [{x.shape[0]}, {lin.n}] {dtype}")
    ws = workspace(x.device)
    from . import pfdense as PD

    if PD.enabled() and PD.why_not(lin) is None:
        # G16 TF_DSV41_PF_DENSE=fused: the trellis decoded inside the GEMM, the whole layer in one launch (no W_q
        # workspace, so no column blocks); the same bits as the loop below (pfdense.py's exactness notes)
        return PD.matmul(lin, x, out, ws)
    tiled = bool(os.environ.get("TF_DSV41_PREFILL_TILES", "").strip())
    for c0, sub in parts or [(0, lin)]:
        dst = out[:, c0:c0 + sub.n]
        if tiled:
            _tiled_matmul(sub, x, dst, ws)
        else:
            # dense3's lanes words: W_q decoded from that layout (the same values), upstream's GEMM
            (D3.prefill_matmul if D3.is_lanes(sub) else pmm)(sub, x, dst, ws)
    return out


def _tiled_matmul(layer, x: torch.Tensor, out: torch.Tensor, ws) -> torch.Tensor:
    """upstream ``prefill.matmul`` / ``dense3.prefill_matmul`` statement for statement with ``gemm_tiles``' tiles
    (``TF_DSV41_PREFILL_TILES``): the same rotated input, the same decoded W_q, the same kernel."""

    import triton

    from tensorfold.cuda.exl3 import prefill as P
    from tensorfold.cuda.exl3.linear import CODEBOOK_IDS

    from . import dense3 as D3

    m, k, n = x.shape[0], layer.k, layer.n
    if x.shape[1] != k or out.shape != (m, n) or out.stride(1) != 1:
        raise ValueError(f"prefill matmul: x {tuple(x.shape)} and out {tuple(out.shape)} do not match K={k}, N={n}")
    xh = ws._grow("xh", m * k, x.device)[:m * k].view(m, k)
    P._ext().rot_in(x.contiguous(), layer.suh, xh)
    wq = ws._grow("w", k * n, x.device)[:k * n].view(k, n)
    if D3.is_lanes(layer):
        layer.unpack(wq)
    else:
        P._ext().unpack(layer.words, wq, *layer.strides, layer.k2, CODEBOOK_IDS[layer.codebook])
    bm, bk, warps, stages, group = gemm_tiles(k, n)
    bias = layer.bias if layer.bias is not None else layer.svh
    P._gemm[(triton.cdiv(m, bm) * (n // P.BN),)](xh, wq, ws.hadamard(x.device), layer.svh, bias, out, m, out.stride(0),
                                                 K=k, N=n, BM=bm, BK=bk, GROUP=group, HAS_BIAS=layer.bias is not None,
                                                 SCALE=P.HAD_SCALE, num_warps=warps, num_stages=stages)
    return out


class FastLinear:
    """A forward linear (``linear.Exl3`` on CUDA, ``linear.Dense`` on the CPU) that runs the fast arithmetic while
    ``active()``; the decode path's call otherwise. ``k`` / ``n`` / ``lin`` pass through."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self._parts = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, x: torch.Tensor, dtype: torch.dtype = N.ACC, out: torch.Tensor | None = None) -> torch.Tensor:
        """``out`` (G16 ``TF_DSV41_PF_COPIES``): write the result there ([M, N] view of ``dtype``, unit column
        stride) and return it; the values are the same as without it."""

        if not active():
            return _into(self.inner(x, dtype), out)
        lin = getattr(self.inner, "lin", None)
        if lin is not None and x.is_cuda:
            if self._parts is None:
                self._parts = column_blocks(lin, ws_limit())
            return matmul(lin, x, dtype, self._parts, out=out)
        w = getattr(self.inner, "w", None)
        if w is None:
            return _into(self.inner(x, dtype), out)
        y = self.inner(x, torch.float64)
        return _into((y.to(torch.float16) if N.QUANT else y).to(N.ACC).to(dtype), out)  # the twin's fast variant


def _into(y: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        return y
    out.copy_(y)
    return out


def wrap(lin):
    """``FastLinear`` around an EXL3 linear of the forward (None stays None)."""

    return None if lin is None or isinstance(lin, FastLinear) else FastLinear(lin)


__all__ = [
    "FastLinear",
    "active",
    "attn_variant",
    "column_blocks",
    "copies",
    "experts_variant",
    "fast",
    "gemm_tiles",
    "matmul",
    "mode",
    "tag_grid",
    "workspace",
    "workspace_bytes",
    "wrap",
]
