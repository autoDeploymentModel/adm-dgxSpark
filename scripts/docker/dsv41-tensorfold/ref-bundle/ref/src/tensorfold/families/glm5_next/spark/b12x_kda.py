"""KDA prefill in 16-row tiles, one fused program per (head, block of value rows) (patches/0240, ``tf_knobs.b12x`` bit 2).

Derived from the chunked lower-bounded KDA prefill of b12x (https://github.com/local-inference-lab/b12x,
``b12x/sequence/kda_prefill`` and ``b12x/sequence/_shared/delta_prefill``, Apache License 2.0, Copyright Luke Alonso
and the b12x contributors): its 16-token chunk, its per-tile operands (q~ = q e^G, k~ = k e^G, k_inv = k e^-G,
k_r = k e^(G_C - G), lambda_C = e^G_C, the strictly lower L = beta k~ k_inv^T, the Neumann-product inverse (I + L)^-1
and the causal q~ k_inv^T) and its recurrence with the fp32 state held on chip while a program walks its tiles.
Re-implemented in Triton for this engine (no b12x code is used): the prologue (conv + SiLU, L2 norms, decay, beta) is
this engine's (``fast_kda``), the tile preparation runs inside the recurrence program (no workspace, no second
kernel, no window pipeline), the operands of the large products are fp32 at tf32 precision by default (b12x rounds
them and a shadow of the state to bf16; ``PREC`` = "bf16" does that), and tiles sit at ABSOLUTE multiples of 16.

Per tile of 16 rows at absolute positions T .. T + 15 (rows past the call's end are identity steps: k = q = v = 0,
beta = 0, decay 1), per head, with G the in-tile cumulative log decay (per key channel; G_t <= 0, > 16 lower):

    L    = strict_lower(beta_t k~_t . k_inv_s)                    [16, 16]   (fp32 FMA dots, "ieee")
    Minv = (I - L)(I + L^2)(I + L^4)(I + L^8) = (I + L)^-1        (L is nilpotent of index <= 16)
    Mqk  = lower_incl(q~_t . k_inv_s)                             [16, 16]
    V'   = beta (V - k~ S^T)                                      [16, BV]   (S: [BV value rows, 128 keys], fp32)
    U    = Minv V'                                                [16, BV]
    O    = q~ S^T + Mqk U  -> bf16 (then the gated RMSNorm, ``fast_kda._kda_norm``)
    S   <- S diag(lambda_C) + U^T k_r

which is the delta rule S'_t = S_{t-1} diag(e^{gl_t}), e_t = beta_t (v_t - S'_t k_t), S_t = S'_t + e_t k_t^T,
o_t = S_t q_t unrolled over the tile (``fast_kda``'s derivation with a 16-row chunk; U is its E).

Magnitudes: k_inv carries e^{-G} <= e^{16 |lower|}, so the tile is safe in fp32 / tf32 / bf16 exponents for
|lower| <= ``MAX_ABS_LOWER`` (GLM-5.3: 5.0, e^80 ~ 5.5e34 and every product of the dots stays below e^75); other
models fall back to ``fast_kda``.

Exactness rules (patches/0085): deterministic (fixed shapes, fixed reduction orders, no atomics); a row's bits depend
only on its 16-row tile's rows and the fp32 state entering the tile (the triangular structure: a valid row t reads
rows <= t of its tile, and padded rows contribute exact zeros), and every fast call starts at a multiple of 64, so
the only partial tile is a prompt's last one, the same in every schedule; the state handed between calls is the
fp32 value the program keeps. NOT bit-identical to ``fast_kda`` (64-row blocks, other factorization) nor to the
serial chain: new arithmetic, so its fast snapshots carry their own tag (``b12xpf``).

Cost model (per 1024 rows x 32 heads, estimated, not measured): no workspace (``fast_kda`` writes and re-reads ~94 MB
of fp32 scratch a call, which is what bounds it at ~1.8 ms); the inputs (~48 KB a row) are read once from DRAM and
re-read from L2 by the 128 / BV value blocks of a head; 64 sequential tile steps a program.
"""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

from .fast_kda import _conv_act, _kda_norm

DK = DV = 128
TILE = 16
MAX_ABS_LOWER = 5.3                   # e^{16 |lower|} stays < 2^127 with the 128-term dot sums (see the docstring)
PREC = os.environ.get("GLM53_TF_B12X_KDA_PREC", "tf32").strip().lower() or "tf32"   # "tf32" | "tf32x3" | "ieee" | "bf16"
BV = int(os.environ.get("GLM53_TF_B12X_KDA_BV", "64") or 64)      # value rows of the state a program holds
WARPS = int(os.environ.get("GLM53_TF_B12X_KDA_WARPS", "4") or 4)    # 255 registers: 2 programs an SM at 4 warps
STAGES = int(os.environ.get("GLM53_TF_B12X_KDA_STAGES", "1") or 1)


def settings() -> list[int]:
    """What decides this kernel's bits, for the load-time check that both ranks agree (``b12xpf.load_settings``): the
    precision, the value block and the warps (Triton's layouts, hence the order of the norms' and the scan's sums,
    follow the shapes and the warp count)."""

    return [("tf32", "tf32x3", "ieee", "bf16").index(PREC) if PREC in ("tf32", "tf32x3", "ieee", "bf16") else -1, BV,
            WARPS]


@triton.jit
def _k16(P, p_stride, b_off, A, a_stride, CS, CW, A_LOG, DT_BIAS, S_IN, S_OUT, OUT, lower, R, off, NT,
         H: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr, B16: tl.constexpr):
    """Program (head h, value block jb): the call's 16-row tiles in order, state rows j = jb BV .. + BV - 1 on chip."""

    h = tl.program_id(0)
    jb = tl.program_id(1)
    C: tl.constexpr = 3 * H * 128
    l = tl.arange(0, 16)
    i = tl.arange(0, 128)
    j = jb * BV + tl.arange(0, BV)
    decay_rate = tl.exp(tl.load(A_LOG + h))
    dtb = tl.load(DT_BIAS + h * 128 + i)
    sptr = h.to(tl.int64) * (128 * 128) + j[:, None] * 128 + i[None, :]
    s = tl.load(S_IN + sptr)                                             # [BV, 128] fp32: s[h, value j, key i]
    strict = l[None, :] < l[:, None]                                     # [t, s]: s < t
    incl = l[None, :] <= l[:, None]
    eye = tl.where(l[:, None] == l[None, :], 1.0, 0.0)
    last = l == 15
    for t in range(NT):
        row = t * 16 - off + l
        valid = (row >= 0) & (row < R)
        rowc = tl.where(valid, row, 0).to(tl.int64)
        # -- the rows' inputs (``fast_kda._kda_prep``'s prologue: the chain kernel's arithmetic) -------------------
        qa = _conv_act(P, p_stride, CS, CW, row, valid, h * 128 + i, C)
        ka = _conv_act(P, p_stride, CS, CW, row, valid, H * 128 + h * 128 + i, C)
        va = _conv_act(P, p_stride, CS, CW, row, valid, 2 * H * 128 + h * 128 + j, C)     # this block's values only
        qinv = 1.0 / tl.sqrt(tl.sum(qa * qa, axis=1) + 1e-6)
        kinv = 1.0 / tl.sqrt(tl.sum(ka * ka, axis=1) + 1e-6)
        q = tl.where(valid[:, None], (qa * qinv[:, None]) * (1.0 / tl.sqrt(128.0)), 0.0)
        k = tl.where(valid[:, None], ka * kinv[:, None], 0.0)
        v = tl.where(valid[:, None], va, 0.0)
        araw = tl.load(A + rowc[:, None] * a_stride + h * 128 + i[None, :], mask=valid[:, None], other=0.0)
        z = decay_rate * (araw.to(tl.float32) + dtb[None, :])
        gl = tl.where(valid[:, None], lower * (1.0 / (1.0 + tl.exp(-z))), 0.0)
        braw = tl.load(P + rowc * p_stride + b_off + h, mask=valid, other=0.0).to(tl.float32)
        beta = tl.where(valid, (1.0 / (1.0 + tl.exp(-braw))).to(tl.bfloat16).to(tl.float32), 0.0)
        # -- the tile's operands (b12x's preparation) ----------------------------------------------------------------
        g = tl.cumsum(gl, axis=0)                                        # [16, 128], G_t (<= 0)
        gc = tl.sum(tl.where(last[:, None], g, 0.0), axis=0)             # G_C (the tile's last row; padding adds 0)
        kt = k * tl.exp(g)                                               # k~
        kv = k * tl.exp(-g)                                              # k_inv
        qt = q * tl.exp(g)                                               # q~ (the 128^-0.5 is in q)
        kr = k * tl.exp(gc[None, :] - g)                                 # k_r
        lam = tl.exp(gc)                                                 # lambda_C
        lm = tl.dot(kt, tl.trans(kv), input_precision="ieee")
        lm = tl.where(strict, lm * beta[:, None], 0.0)
        mqk = tl.dot(qt, tl.trans(kv), input_precision="ieee")
        mqk = tl.where(incl, mqk, 0.0)
        minv = eye - lm
        pw = tl.dot(lm, lm, input_precision="ieee")
        minv = minv + tl.dot(minv, pw, input_precision="ieee")
        pw = tl.dot(pw, pw, input_precision="ieee")
        minv = minv + tl.dot(minv, pw, input_precision="ieee")
        pw = tl.dot(pw, pw, input_precision="ieee")
        minv = minv + tl.dot(minv, pw, input_precision="ieee")
        # -- the recurrence ------------------------------------------------------------------------------------------
        if B16:                                                          # b12x's policy: bf16 operands, fp32 master
            sb = s.to(tl.bfloat16)
            ks = tl.dot(kt.to(tl.bfloat16), tl.trans(sb))
            vp = (v - ks) * beta[:, None]
            u = tl.dot(minv.to(tl.bfloat16), vp.to(tl.bfloat16))
            ub = u.to(tl.bfloat16)
            o = tl.dot(qt.to(tl.bfloat16), tl.trans(sb)) + tl.dot(mqk.to(tl.bfloat16), ub)
            upd = tl.dot(tl.trans(ub), kr.to(tl.bfloat16))
        else:
            ks = tl.dot(kt, tl.trans(s), input_precision=PREC)
            vp = (v - ks) * beta[:, None]
            u = tl.dot(minv, vp, input_precision="ieee")
            o = tl.dot(qt, tl.trans(s), input_precision=PREC) + tl.dot(mqk, u, input_precision="ieee")
            upd = tl.dot(tl.trans(u), kr, input_precision=PREC)
        tl.store(OUT + rowc[:, None] * (H * 128) + h * 128 + j[None, :], o.to(tl.bfloat16), mask=valid[:, None])
        s = s * lam[None, :] + upd
    tl.store(S_OUT + sptr, s)


def supported(lower: float, heads: int | None = None) -> bool:
    """The 16-row tile is safe in fp32 for this lower bound (GLM-5.3: -5.0) and the value blocks divide 128."""

    return math.isfinite(lower) and abs(lower) <= MAX_ABS_LOWER and DV % BV == 0 and BV >= 16


def kda_prefill16(p: torch.Tensor, b_off: int, a: torch.Tensor, g: torch.Tensor, conv_state: torch.Tensor,
                  conv_w: torch.Tensor, state_in: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
                  norm_w: torch.Tensor, eps: float, lower: float, rows: int, scratch=None,
                  state_out: torch.Tensor | None = None, *, pos: int, out: torch.Tensor | None = None,
                  bv: int | None = None, prec: str | None = None, num_warps: int | None = None,
                  num_stages: int | None = None) -> torch.Tensor:
    """``kda.chain``'s contract (``fast_kda.kda_prefill_chunked``'s arguments), 16-row tiles at absolute multiples of 16
    of ``pos``. Writes the gated-RMSNorm rows (``scratch.out[:rows]``, ``out`` or a new [rows, H*128] bf16 tensor) and
    the fp32 state after the last row into ``state_out`` (required; may be ``state_in``). The conv state is not
    advanced (``forward.commit`` does it, as for ``kda.chain``); no replay inputs are written (a fast prefill keeps
    every row). ``bv`` / ``prec`` / warps / stages: tests and the micro-benchmark (the defaults decide the bits)."""

    H = int(a_log.numel())
    bv = BV if bv is None else int(bv)
    prec = PREC if prec is None else prec
    if state_out is None:
        raise ValueError("kda_prefill16: state_out is required")
    if not (math.isfinite(lower) and abs(lower) <= MAX_ABS_LOWER):
        raise ValueError(f"kda_prefill16: |lower| = {abs(lower)} > {MAX_ABS_LOWER} (use fast_kda)")
    if bv not in (16, 32, 64, 128):
        raise ValueError("kda_prefill16: bv must be 16, 32, 64 or 128")
    if prec not in ("tf32", "tf32x3", "ieee", "bf16"):
        raise ValueError(f"kda_prefill16: precision {prec!r}")
    if rows < 1 or p.shape[0] < rows or a.shape[0] < rows or g.shape[0] < rows:
        raise ValueError("kda_prefill16: rows")
    if p.stride(1) != 1 or a.stride(1) != 1 or g.stride(1) != 1:
        raise ValueError("kda_prefill16: unit column strides expected")
    if p.dtype != torch.bfloat16 or a.dtype != torch.bfloat16 or g.dtype != torch.bfloat16:
        raise ValueError("kda_prefill16: bf16 projection/gate rows expected")
    if not (conv_state.is_contiguous() and conv_w.is_contiguous() and state_in.is_contiguous()
            and state_out.is_contiguous()):
        raise ValueError("kda_prefill16: conv state, conv weight and states must be contiguous")
    if state_in.numel() != H * DK * DV or state_out.numel() != H * DK * DV or state_in.dtype != torch.float32:
        raise ValueError("kda_prefill16: states must be fp32 [H, 128, 128]")
    if conv_w.shape[0] != 3 * H * DK or conv_w.shape[1] != 4:
        raise ValueError("kda_prefill16: conv weight [3*H*128, 4] expected")
    if scratch is not None:
        o = scratch.out[:rows]
    elif out is not None:
        o = out[:rows]
    else:
        o = torch.empty((rows, H * DV), dtype=torch.bfloat16, device=p.device)
    if o.shape != (rows, H * DV) or not o.is_contiguous():
        raise ValueError("kda_prefill16: out must be a contiguous [rows, H*128] bf16")
    off = int(pos) % TILE
    nt = -(-(off + rows) // TILE)
    b16 = prec == "bf16"
    _k16[(H, DV // bv)](p, p.stride(0), int(b_off), a, a.stride(0), conv_state, conv_w, a_log, dt_bias, state_in,
                        state_out, o, float(lower), int(rows), off, nt, H=H, BV=bv,
                        PREC="tf32" if b16 else prec, B16=b16,
                        num_warps=WARPS if num_warps is None else num_warps,
                        num_stages=STAGES if num_stages is None else num_stages)
    _kda_norm[(triton.cdiv(rows, 32), H)](o, g, g.stride(0), norm_w, float(eps), int(rows), H=H, BR=32, num_warps=4)
    return o


# -- reference (tests): the tile algorithm in torch fp64 / fp32 -----------------------------------------------------
def tile_reference(p, b_off, a, g, conv_state, conv_w, state_in, a_log, dt_bias, norm_w, eps, lower, rows, pos,
                   dtype=torch.float64):
    """The same 16-row tile algorithm in torch (``dtype`` math, the kernel's bf16 roundings of conv activations, beta
    and the raw outputs kept): returns (out [rows, H*128] bf16, state [H, 128, 128] fp32). A host-side model of
    ``_k16`` for the tests (the float64 variant bounds the kernel's rounding)."""

    H = int(a_log.numel())
    C = 3 * H * DK
    f = dtype
    dev = p.device
    x = torch.cat([conv_state.to(torch.float32), p[:rows, :C].to(torch.float32)], 0)
    w = conv_w.to(torch.float32)
    acc = sum(w[:, tap] * x[tap:tap + rows] for tap in range(4))
    act = (acc / (1.0 + torch.exp(-acc))).to(torch.bfloat16).to(f)
    qa = act[:, :H * DK].view(rows, H, DK)
    ka = act[:, H * DK:2 * H * DK].view(rows, H, DK)
    va = act[:, 2 * H * DK:].view(rows, H, DV)
    q = qa / torch.sqrt((qa * qa).sum(-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(DK))
    k = ka / torch.sqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
    rate = torch.exp(a_log.to(f))[None, :, None]
    z = rate * (a[:rows, :H * DK].to(f).view(rows, H, DK) + dt_bias.to(f).view(1, H, DK))
    gl = lower * torch.sigmoid(z)
    beta = torch.sigmoid(p[:rows, b_off:b_off + H].to(torch.float32)).to(torch.bfloat16).to(f)
    s = state_in.to(f).clone().view(H, DV, DK)
    raw = torch.empty((rows, H, DV), dtype=torch.bfloat16, device=dev)
    off = pos % TILE
    starts = [0] + list(range(TILE - off if off else TILE, rows, TILE))
    for t0 in starts:
        t1 = min(rows, t0 + (TILE - off if t0 == 0 and off else TILE))
        n = t1 - t0
        G = torch.cumsum(gl[t0:t1], 0)                                   # [n, H, K]
        GC = G[-1]
        kt = k[t0:t1] * torch.exp(G)
        kv = k[t0:t1] * torch.exp(-G)
        qt = q[t0:t1] * torch.exp(G)
        kr = k[t0:t1] * torch.exp(GC[None] - G)
        bt = beta[t0:t1]                                                 # [n, H]
        for h in range(H):
            L = torch.tril((kt[:, h] @ kv[:, h].T) * bt[:, h, None], -1)
            Minv = torch.linalg.inv(torch.eye(n, dtype=f, device=dev) + L)
            Mqk = torch.tril(qt[:, h] @ kv[:, h].T)
            Vp = (va[t0:t1, h] - kt[:, h] @ s[h].T) * bt[:, h, None]
            U = Minv @ Vp
            O = qt[:, h] @ s[h].T + Mqk @ U
            raw[t0:t1, h] = O.to(torch.bfloat16)
            s[h] = s[h] * torch.exp(GC[h])[None, :] + U.T @ kr[:, h]
    o = raw.to(torch.float32)
    rinv = 1.0 / torch.sqrt((o * o).mean(-1, keepdim=True) + eps)
    gate = g[:rows, :H * DV].to(torch.float32).view(rows, H, DV)
    out = ((norm_w.to(torch.float32) * (o * rinv)) * torch.sigmoid(gate)).reshape(rows, -1).to(torch.bfloat16)
    return out, s.to(torch.float32)
