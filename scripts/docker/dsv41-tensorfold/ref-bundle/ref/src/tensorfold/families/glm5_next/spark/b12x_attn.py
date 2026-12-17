"""One-pass sparse latent attention for fast-prefill chunks (patches/0240, ``tf_knobs.b12x`` bit 4).

The structure follows b12x's sparse MLA prefill (https://github.com/local-inference-lab/b12x,
``b12x/attention/sparse_mla``, Apache License 2.0, Copyright Luke Alonso and the b12x contributors): one program per
query row holding all of the row's local heads, one online softmax over the row's whole selected-token list in list
order, the normalized latent written directly -- no split of the ~2,051 selected tokens into 512-token chunks, so no
fp32 chunk partials ([5, R, H, 512], ~335 MB written and read back a 1,024-row call) and no merge kernel. Re-implemented
in Triton on this engine's latent tiles (``latent._lrows`` / ``latent._ltile``: bf16 or FP8 rows dequantized exactly,
bf16 tensor-core scores and weighted sums, fp32 online softmax); b12x's FP8 query quantization and FP8 P.V are NOT
taken (they change the arithmetic much more).

Arithmetic: ``latent.sparse_latent``'s tile steps in the same list order, the same scale and masks, the running
(m, l, o) carried across what were chunk boundaries instead of being merged at the end: the result differs from the
chunked kernel's in the last fp32 bits of u (the merge's exp(m_c - m) rescaling is gone). Deterministic, one program
per (row, head tile) whatever the call's rows (row-independent); fast chunks only (decode, verify, the MTP head and
exact prefill keep the chunked kernels); new arithmetic, so its fast snapshots carry their own tag (``b12xpf``).

patches/0360 (the FP8 latent cache production uses, patches/0220)
-----------------------------------------------------------------
FP8 == bf16 on the dequantized rows, by construction. Triton gives a ``tl.dot`` operand that was upcast from 8-bit
data another register layout (``kWidth`` 4 instead of 2 on sm_121, Triton 3.7.1 and 3.8), which places the K
elements differently inside each m16n8k16 MMA; with 0240's kernel the FP8 one-pass rows were not the bits of the same
kernel on ``dequantize_rows`` (W3: that check failed; the row-subset and permutation checks passed). The dequantized
tile now passes an impure identity (``_opaque``: one ``mov.b32`` per two values) that the upcast analysis does not look
through, so both caches feed the dots in the same layout and the FP8 kernel is the bf16 kernel after the tile
(``tests/b12x_onepass_ptx.py`` checks the layouts offline). The chunked kernels (decode, verify, exact and FP8
production prefill today) are untouched.

Row independence (0085): the grid is (R, ceil(H / BMQ)) with BMQ fixed by H (the weights); a program reads only its
row's query, count and token list and walks the list in order in KT-token tiles, one fixed chain of mma and online-
softmax steps whatever R, the other rows, the chunk or the lean / pipelined schedule. Nothing is split by R.

Why it need not equal the chunked kernel's bits, and where it may run. It is not bit-identical to
``latent.sparse_latent`` (the chunk merge's rescaling is gone). A kernel with other bits may serve only rows that
are never recomputed by another kernel in the same configuration. Fast chunks are exactly such rows under patches/
0080 / 0085: a fast-prefilled row is reused only through a snapshot of its own tag (fast G + 4 x the b12x bits) at a
multiple of 64, a resumed request re-prefills every later row with fast chunks (so with this kernel), a reply's rows
(decoded by the chunked kernel) are never kept in a fast snapshot, and exact requests never resume fast snapshots.
Hence with bit 4 on: resumed == fresh (both prefill every row past the snapshot with fast chunks), drafted == serial
(the same deterministic prefill, then the unchanged decode / verify kernels), batched == alone (batch pieces run
``decode.prefill`` per slot; decode rounds never set ``b.fast``). Using it for decode / verify too is therefore not
needed; it would also be slow there (one program a row and head tile: 1-2 programs for a 1-row step).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .latent import CHUNK, KT, SCALE_AT, _lrows, _ltile, _paging, _views

BM = 32           # (row, head) queries a program: all 32 local heads of a row (one gather of its latent rows)
STAGES = 1        # software pipelining of the key loop (no effect on bits); 2 needs ~64 KB more shared memory
WARPS = 8


@triton.jit
def _opaque(x):
    """patches/0360: the identity, as an impure inline-asm op (one ``mov.b32`` per two bf16 values). Triton's choice of
    a dot operand's register layout looks back through pure element-wise ops to the narrowest type loaded (e4m3 ->
    ``kWidth`` 4); it stops here, so a dequantized FP8 tile feeds the dots exactly like a bf16 tile."""

    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.bfloat16, is_pure=False, pack=2)


@triton.jit
def _lsparse_one(QA, LC, LCS, TOK, CNT, OUT, W: tl.constexpr, H: tl.constexpr, L: tl.constexpr, KTS: tl.constexpr,
                 SCALE: tl.constexpr, BMQ: tl.constexpr, FP8: tl.constexpr = False, RB: tl.constexpr = 0,
                 SB: tl.constexpr = 0, SA: tl.constexpr = 0, PT=None, PSH: tl.constexpr = 0, OPQ: tl.constexpr = False):
    """Program (row r, head tile): the row's n selected tokens in list order, one online softmax, OUT = o / l.
    ``OPQ`` (patches/0360, FP8 compiled kernels): the dequantized tile through ``_opaque`` (the interpreter has no
    inline asm; there it is the same values anyway)."""

    r = tl.program_id(0)
    hb = tl.program_id(1)
    n = tl.load(CNT + r)
    if n > 0:
        h = hb * BMQ + tl.arange(0, BMQ)
        hok = h < H
        d = tl.arange(0, L)
        m = tl.full((BMQ,), float("-inf"), tl.float32)
        l = tl.zeros((BMQ,), tl.float32)
        o = tl.zeros((BMQ, L), tl.float32)
        q = tl.load(QA + (r * H + h[:, None]) * L + d[None, :], mask=hok[:, None], other=0).to(tl.bfloat16)
        for t in range(0, tl.cdiv(n, KTS)):
            idx = t * KTS + tl.arange(0, KTS)
            ok = idx < n
            tok = tl.load(TOK + r * W + idx, mask=ok, other=0).to(tl.int64)
            kv = _lrows(LC, LCS, tok, ok, d, FP8, RB, SB, SA, PT, PSH)          # patches/0290: paged rows too
            if OPQ:
                kv = _opaque(kv)                                                  # patches/0360
            valid = ok[None, :] & hok[:, None]
            m, l, o = _ltile(q, kv, m, l, o, valid, SCALE)
        tl.store(OUT + (r * H + h[:, None]).to(tl.int64) * L + d[None, :], o / l[:, None], mask=hok[:, None])


# patches/0410 (GLM53_TF_SPARSE_V2=1, load-time; default 0): ``sparse_latent_one`` runs ``sparse_v2._lsparse_v2``, a
# Gluon kernel with THIS kernel's bits (the same tile order, the same mma chains, the reductions on the same #mma
# layout) and pipelined cp.async gathers, no redundant QK work. Same bits, so the same snapshots (bit 4's tag) and no
# rank check. ``V2`` is the sparse_v2 module when on (``enable_v2``; the engine calls it at load).
V2 = None


def enable_v2() -> bool:
    """Read GLM53_TF_SPARSE_V2 (and its CFG) now, so a bad value or a Triton without Gluon fails at load."""

    global V2
    import importlib

    sv = importlib.import_module(f"{__package__}.sparse_v2")
    if not sv.mode():
        V2 = None
        return False
    sv.config(True)
    sv.config(False)
    V2 = sv
    return True


def sparse_latent_one(qa: torch.Tensor, lc: torch.Tensor, tokens: torch.Tensor, counts: torch.Tensor,
                      out: torch.Tensor, scale: float, *, bm: int | None = None, stages: int | None = None,
                      v2: bool | None = None) -> None:
    """``latent.sparse_latent``'s contract (rows with counts > 0 written into ``out`` [R, H, L] fp32, other rows
    untouched), in one pass a row. patches/0410: ``v2`` None follows GLM53_TF_SPARSE_V2 (``V2``), True / False force
    it (benches, tests); v2 serves the production shape (32 local heads, 512-wide latent, default tile) only."""

    R, H, L = qa.shape
    if R == 0:
        return
    use = (V2 is not None) if v2 is None else bool(v2)
    if use and bm is None and stages is None and not _INTERPRETED:
        from . import sparse_v2

        if H == sparse_v2.HEADS and L == SCALE_AT:
            sparse_v2.sparse_latent_v2(qa, lc, tokens, counts, out, scale)
            return
    W = tokens.shape[1]
    if not qa.is_contiguous() or not tokens.is_contiguous() or out.shape != (R, H, L) or not out.is_contiguous():
        raise ValueError("sparse_latent_one: contiguous qa [R, H, L], tokens [R, W] and out [R, H, L] expected")
    bm = (BM if H >= BM else 16) if bm is None else int(bm)             # a function of H only: never of R
    lcv, lcs, f8, rb, sb = _views(lc, L)
    _lsparse_one[(R, triton.cdiv(H, bm))](qa, lcv, lcs, tokens, counts, out, W=W, H=H, L=L, KTS=KT, SCALE=scale,
                                          BMQ=bm, FP8=f8, RB=rb, SB=sb, SA=SCALE_AT // 4, num_warps=WARPS,
                                          num_stages=STAGES if stages is None else int(stages), **_paging(lc),
                                          OPQ=bool(f8) and not _INTERPRETED)                     # patches/0360


_INTERPRETED = type(_lsparse_one).__name__ == "InterpretedFunction"      # TRITON_INTERPRET=1 (no inline asm)


def reference(qa: torch.Tensor, lat: torch.Tensor, tokens: torch.Tensor, counts: torch.Tensor, scale: float):
    """float64 softmax attention of every (row, head) over its selected latent rows (tests): [R, H, L]."""

    R, H, L = qa.shape
    out = torch.zeros((R, H, L), dtype=torch.float64, device=qa.device)
    for r in range(R):
        n = int(counts[r])
        if n == 0:
            continue
        kv = lat[tokens[r, :n].long()].double()
        s = qa[r].double() @ kv.T * scale
        out[r] = torch.softmax(s, dim=-1) @ kv
    return out


assert CHUNK % KT == 0
