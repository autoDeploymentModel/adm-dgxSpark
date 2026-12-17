"""Hyper-connection mixing dots for fast-prefill chunks, fused with hc_post (patches/0240, ``tf_knobs.b12x`` bit 1).

The idea comes from b12x's fused mHC (https://github.com/local-inference-lab/b12x, ``b12x/norm/mhc``, Apache License
2.0, Copyright Luke Alonso and the b12x contributors): hc_post's new streams X' feed the next hc_pre's 24 mixing dots
and square sums from registers, one launch per site instead of two, and the K split of those dots is laid out over
column blocks of ALL FOUR streams (a program owns columns [c CB, (c + 1) CB) of every stream, which is exactly the
data hc_post needs for them), so the fused kernel has as many programs as the unfused one. Re-implemented in Triton
for this engine; the model math is GLM-5.3's (``glue``'s docstring), not b12x's variant of it (b12x rounds the collapse
once and takes its square sum from a Gram matrix; here nothing but the K split changes):

- X'_s = bf16(post_s * branch + (((c0s X0 + c1s X1) + c2s X2) + c3s X3)), ``glue._hc_post``'s expression, element for
  element (the same bits as ``glue.hc_post``);
- partial block c (c = 0 .. NB - 1): for the column steps t of the block, for s = 0 .. 3: the 24 dots of X'_s's
  bf16 tile with fn's tile of stream s and the square sums, both on tensor cores into fp32 accumulators (the square
  sums as the diagonal of X'_s X'_s^T, so their bits do not depend on how Triton lays a row over threads: every
  number here is an mma chain fixed by the column order, hence the same for any row tile, warp count or step width);
- the finish (mixes = the NB partials summed in order, Sinkhorn, collapse, RMSNorm) is ``glue._hc_finish_u``
  unchanged.

Against the current fast path (``fast_qmm.hc_partial``: 16 blocks of 1,024 contiguous flattened columns, i.e. a
quarter of ONE stream a block, and square sums reduced in a Triton layout) only the summation order of the 24 mixes
and the square sum changes: mixes differ in the last fp32 bits, so pre / post / comb and everything after them do too.
New arithmetic for fast chunks (own snapshot tag, ``b12xpf``); deterministic; row-independent (each row is one row of
the mma tiles; masked rows are zeros). ``partial`` (a site whose streams are already written: the first hc_pre after
the embedding, and the unpipelined lean / non-lean chunks, which run ``glue.hc_post`` first) and ``post_partial`` (the
pipelined slabs of patches/0084) give the same bits, by the construction above (tested on the GPU).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BM = 32          # rows a program (no effect on bits)
BK = 64          # columns a dot step (no effect on bits: the mma chains run in column order whatever the step)
BKP = 16         # columns a step of the fused kernel's hc_post phase (no effect on bits: elementwise)
WARPS = 4
STAGES = 2
_BROKEN = ""     # set when the fused kernel cannot launch here: ``post_partial`` then runs the two kernels (same bits)


@triton.jit
def _mhc_step(vb, FN, fcol, m, acc, sq, WIDE: tl.constexpr):
    """One stream tile's contribution: acc += vb fn_tile^T (the 24 mixes), sq += vb vb^T (its diagonal: the squares)."""

    w = tl.load(FN + m[:, None] * WIDE + fcol[None, :], mask=m[:, None] < 24, other=0.0)
    acc = tl.dot(vb, tl.trans(w), acc)
    sq = tl.dot(vb, tl.trans(vb), sq)
    return acc, sq


@triton.jit
def _mhc_part(X, XOUT, G, POST, COMB, FN, PART, RS, R, D: tl.constexpr, WORLD: tl.constexpr, NB: tl.constexpr,
              BM: tl.constexpr, BK: tl.constexpr, BKP: tl.constexpr, POST_ON: tl.constexpr):
    """Program (row tile, column block c): columns [c CB, (c + 1) CB) of the four streams (CB = D / NB). POST_ON: first
    the new streams from X and the gathered partials G (``glue._hc_post``'s expression, BKP columns a step), stored to
    XOUT; then (both variants, the same code) the block's 24 mixes and square sum from XOUT's bf16 values, stream by
    stream, BK columns a step, every product an mma into fp32 accumulators in column order (so neither BM, BK nor BKP
    changes a bit). PART[r, c, 0:24] the mixes, PART[r, c, 24] the square sum."""

    pid = tl.program_id(0)
    c = tl.program_id(1)
    WIDE: tl.constexpr = 4 * D
    CB: tl.constexpr = D // NB
    rows = pid * BM + tl.arange(0, BM)
    ok = rows < R
    rr = tl.where(ok, rows, 0).to(tl.int64)
    m = tl.arange(0, 32)
    off = rr[:, None] * WIDE
    if POST_ON:
        kp = tl.arange(0, BKP)
        cb = COMB + rr * 16
        c00 = tl.load(cb + 0, mask=ok, other=0.0)
        c10 = tl.load(cb + 4, mask=ok, other=0.0)
        c20 = tl.load(cb + 8, mask=ok, other=0.0)
        c30 = tl.load(cb + 12, mask=ok, other=0.0)
        c01 = tl.load(cb + 1, mask=ok, other=0.0)
        c11 = tl.load(cb + 5, mask=ok, other=0.0)
        c21 = tl.load(cb + 9, mask=ok, other=0.0)
        c31 = tl.load(cb + 13, mask=ok, other=0.0)
        c02 = tl.load(cb + 2, mask=ok, other=0.0)
        c12 = tl.load(cb + 6, mask=ok, other=0.0)
        c22 = tl.load(cb + 10, mask=ok, other=0.0)
        c32 = tl.load(cb + 14, mask=ok, other=0.0)
        c03 = tl.load(cb + 3, mask=ok, other=0.0)
        c13 = tl.load(cb + 7, mask=ok, other=0.0)
        c23 = tl.load(cb + 11, mask=ok, other=0.0)
        c33 = tl.load(cb + 15, mask=ok, other=0.0)
        p0 = tl.load(POST + rr * 4 + 0, mask=ok, other=0.0)
        p1 = tl.load(POST + rr * 4 + 1, mask=ok, other=0.0)
        p2 = tl.load(POST + rr * 4 + 2, mask=ok, other=0.0)
        p3 = tl.load(POST + rr * 4 + 3, mask=ok, other=0.0)
        for t in range(CB // BKP):
            d = c * CB + t * BKP + kp
            gv = tl.load(G + rr[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            for kk in tl.static_range(1, WORLD):
                gv = gv + tl.load(G + kk * RS + rr[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            branch = gv.to(tl.bfloat16).to(tl.float32)
            x0 = tl.load(X + off + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(X + off + D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(X + off + 2 * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            x3 = tl.load(X + off + 3 * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            # glue._hc_post's expression, operand for operand
            v0 = p0[:, None] * branch + (((c00[:, None] * x0 + c10[:, None] * x1) + c20[:, None] * x2) + c30[:, None] * x3)
            v1 = p1[:, None] * branch + (((c01[:, None] * x0 + c11[:, None] * x1) + c21[:, None] * x2) + c31[:, None] * x3)
            v2 = p2[:, None] * branch + (((c02[:, None] * x0 + c12[:, None] * x1) + c22[:, None] * x2) + c32[:, None] * x3)
            v3 = p3[:, None] * branch + (((c03[:, None] * x0 + c13[:, None] * x1) + c23[:, None] * x2) + c33[:, None] * x3)
            tl.store(XOUT + off + d[None, :], v0.to(tl.bfloat16), mask=ok[:, None])
            tl.store(XOUT + off + D + d[None, :], v1.to(tl.bfloat16), mask=ok[:, None])
            tl.store(XOUT + off + 2 * D + d[None, :], v2.to(tl.bfloat16), mask=ok[:, None])
            tl.store(XOUT + off + 3 * D + d[None, :], v3.to(tl.bfloat16), mask=ok[:, None])
        # the dots read the block back (this CTA's own stores, L1 / L2, visible after the barrier) rather than taking it
        # from registers: the unfused kernel's code from here on (hence its bits), and Triton does not re-materialize the
        # post in each consumer's layout (that took 255 registers and spilled)
        tl.debug_barrier()
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    sq = tl.zeros((BM, BM), dtype=tl.float32)
    for s in tl.static_range(4):
        for t in range(CB // BK):
            d = c * CB + t * BK + k
            u = tl.load(XOUT + off + s * D + d[None, :], mask=ok[:, None], other=0.0)
            acc, sq = _mhc_step(u, FN, s * D + d, m, acc, sq, WIDE)
    i = tl.arange(0, BM)
    ss = tl.sum(tl.where(i[:, None] == i[None, :], sq, 0.0), axis=1)       # the diagonal (one term a row: exact)
    pm = ok[:, None] & (m[None, :] < 24)
    tl.store(PART + (rr[:, None] * NB + c) * 32 + m[None, :], acc, mask=pm)
    tl.store(PART + (rr * NB + c) * 32 + 24, ss, mask=ok)


def step(d: int, nb: int, bk: int | None = None) -> int:
    """Columns a step: ``BK`` (or ``bk``), or the whole block when it is narrower (any width gives the same bits)."""

    return min(BK if bk is None else bk, d // nb)


def fits(d: int, nb: int) -> bool:
    """The kernel's shape rule: D splits into NB column blocks of a multiple of 16 columns."""

    cb = d // nb
    return d % nb == 0 and cb % 16 == 0 and cb % step(d, nb) == 0 and cb % step(d, nb, BKP) == 0


def _check(x: torch.Tensor, fn: torch.Tensor, part: torch.Tensor, nb: int) -> tuple[int, int]:
    rows, wide = x.shape
    d = wide // 4
    if wide != 4 * d or x.stride(1) != 1 or x.stride(0) != wide or not fn.is_contiguous() or fn.shape[1] != wide:
        raise ValueError("b12x_mhc: contiguous [R, 4 D] streams and fn [24, 4 D] expected")
    if not fits(d, nb) or part.shape[0] < rows or part.shape[1] != nb or part.shape[2] < 25:
        raise ValueError("b12x_mhc: D / NB must be a multiple of 16 columns, part [R, NB, 32]")
    return rows, d


def partial(x: torch.Tensor, fn: torch.Tensor, part: torch.Tensor, nb: int) -> None:
    """The mixes' partials of streams already in ``x`` [R, 4 D] bf16 (``fast_qmm.hc_partial``'s contract, this
    module's K split)."""

    rows, d = _check(x, fn, part, nb)
    if rows == 0:
        return
    _mhc_part[(triton.cdiv(rows, BM), nb)](x, x, x, x, x, fn, part, 0, rows, D=d, WORLD=1, NB=nb, BM=BM,
                                            BK=step(d, nb), BKP=step(d, nb, BKP), POST_ON=False, num_warps=WARPS, num_stages=STAGES)


def post_partial(x: torch.Tensor, xout: torch.Tensor, gathered: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                 fn: torch.Tensor, part: torch.Tensor, nb: int) -> bool:
    """``glue.hc_post(x, xout, gathered, post, comb)`` then ``partial(xout, fn, part, nb)`` in one pass. False
    (nothing written) when the kernel cannot launch here; the caller then runs the two (same bits)."""

    global _BROKEN
    rows, d = _check(xout, fn, part, nb)
    world = gathered.shape[0]
    if gathered.stride(2) != 1 or gathered.stride(1) != d or gathered.shape[1] < rows:
        raise ValueError("b12x_mhc: the gathered partials' rows must be contiguous")
    if _BROKEN:
        return False
    if rows == 0:
        return True
    try:
        _mhc_part[(triton.cdiv(rows, BM), nb)](x, xout, gathered, post, comb, fn, part, gathered.stride(0), rows, D=d,
                                                WORLD=world, NB=nb, BM=BM, BK=step(d, nb), BKP=step(d, nb, BKP), POST_ON=True, num_warps=WARPS,
                                                num_stages=STAGES)
        return True
    except Exception as exc:                            # noqa: BLE001 - triton.runtime.errors.OutOfResources et al.
        if type(exc).__name__ not in ("OutOfResources", "CompilationError"):
            raise
        _BROKEN = f"{type(exc).__name__}: {exc}"
        print(f"[tensorfold] b12x mhc: the fused kernel cannot run here ({_BROKEN}); post + partial kernels",
              flush=True)
        return False


# -- reference (tests) ------------------------------------------------------------------------------------------------
def partial_reference(x: torch.Tensor, fn: torch.Tensor, nb: int) -> torch.Tensor:
    """float64 partials of this module's K split: [R, nb, 25] (24 mixes, the square sum)."""

    rows, wide = x.shape
    d = wide // 4
    cb = d // nb
    xs = x.double().view(rows, 4, nb, cb)
    f = fn.double().view(24, 4, nb, cb)
    mix = torch.einsum("rsbk,msbk->rbm", xs, f)
    sq = (xs * xs).sum(dim=(1, 3))
    return torch.cat([mix, sq[:, :, None]], 2)
