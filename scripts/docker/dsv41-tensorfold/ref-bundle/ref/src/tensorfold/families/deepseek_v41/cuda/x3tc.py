# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Routed EXL3 experts for fast prefill runs in Triton (``TF_DSV41_FAST_EXPERTS=tc``; ``prefill_moe``; never decode).

Why. Upstream's grouped kernel (the decode path) decodes an expert's trellis again for every 16 member rows and
splits K into partial sums written to memory: G1 measured 38 us a row a layer at 1,024 rows (~12 TFLOP/s). A
2,048-row segment gives an expert ~32 member rows; here one program holds up to ``BM`` = 32 of them, so each
weight tile is decoded once for all of them, K runs whole in registers (no partials), and the epilogues are fused:

    gate/up  program (expert e, member block, 128-column block of the rank's width I): K = D in steps of 128,
             A = the members' rotated inputs (upstream's ``rot_in``: fp16((x * suh) H / sqrt(128)), per pair),
             B = the trellis tile decoded in registers (mul1: the 16-bit window's state x 0x83DCD12D, the byte sum
             + 1024 as fp16, one fp16 fma -- upstream's values bit for bit, ``decode`` and its test),
             then H / sqrt(128) x svh on the two accumulators, the kit's clamped fp32 SwiGLU, x suh_d, H, fp16:
             the down projection's rotated input;
    down     program (expert e, member block, 128-column block of D): K = I, the same B decode, H / sqrt(128) x
             svh_d x the routed weight -> Y[pair] fp32;
    combine  out[row] = sum over the row's 6 routed slots in slot order (torch, elementwise).

The Hadamard of an fp32 accumulator is two bf16 tensor-core dots (``exl3.prefill``'s split: top + rest). Inline PTX
(``dp4a`` byte sum) is used on the GPU when ``ASM`` (the same integers as the Triton form).

Row independence (the fast tag's rule, ``prefill_mm``): BM, the K order and every tile shape are constants, a pair's
row in its member block only places it, and every reduction is over K in a fixed order; masked rows never mix in.
New arithmetic against the grouped kernel (full-K sums, the dot's order), hence its own tag value (32).

Memory: the per-pair buffers alias the layer geometry's shared upstream scratch (``moe.scratch_for``): rotated
inputs in its ``z``, the down input in its ``xg``, Y in its ``y`` in column halves; segments run in row blocks of
``TF_DSV41_TC_ROWS`` (2,048) so nothing new is allocated at the default sizes.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

BM = 32                               # member rows a program (a constant: rows never depend on the segment)
BKT = 8                               # k tiles a step (128 = one Hadamard block)
# the kernels' globals (Triton reads module globals only as constexpr)
HAD_SCALE = tl.constexpr(0.08838834764831845)
MUL1 = tl.constexpr(0x83DCD12D)
A16 = tl.constexpr(0.00676727294921875)          # fp16 0x1EEE
B16 = tl.constexpr(-10.3828125)                  # fp16 0xC931
BM_ = tl.constexpr(BM)
BKT_ = tl.constexpr(BKT)
TC_ROWS = int(os.environ.get("TF_DSV41_TC_ROWS", "") or 2048)


def config() -> tuple[int, int, int]:
    """``TF_DSV41_TC_CFG`` "kt,stages,warps" (default 2,2,8: sm_121 compiles of both kernels with no spills within
    99 KiB of shared memory; tests/dsv41_x3tc_ptx.py). k tiles a step only regroup the dot's k16 steps."""

    raw = os.environ.get("TF_DSV41_TC_CFG", "").strip() or "2,2,8"
    try:
        kt, st, w = (int(v) for v in raw.split(","))
    except ValueError:
        kt = st = w = -1
    if kt not in (1, 2, 4) or st not in (1, 2, 3) or w not in (4, 8):
        raise ValueError(f"TF_DSV41_TC_CFG={raw!r}: kt in 1/2/4, stages 1-3, warps 4/8")
    return kt, st, w


@triton.jit
def _bytesum(x, ASM: tl.constexpr):
    if ASM:
        return tl.inline_asm_elementwise("dp4a.u32.u32 $0, $1, 16843009, 0;", "=r,r", [x], dtype=tl.uint32,
                                         is_pure=True, pack=1)
    return (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)


@triton.jit
def _decode(T, kt0, nt0, stride_k, NT_STRIDE: tl.constexpr, BITS: tl.constexpr, BNT: tl.constexpr,
            ASM: tl.constexpr, KT: tl.constexpr):
    """W_q[16 kt0 .. + 16 KT, 16 nt0 .. + 16 BNT] fp16 of a mul1 trellis in stored order (tile (kt, nt) at word
    kt * stride_k + nt * NT_STRIDE, 8 * BITS words a tile): upstream's ``format.unpack`` values."""

    TW: tl.constexpr = 8 * BITS
    p = tl.arange(0, 256)
    b = ((p + 1) * BITS - 16 + 256 * BITS) % (256 * BITS)        # the window's first bit in the tile's ring
    i0 = b >> 5
    i1 = (i0 + 1) % TW
    kt = tl.arange(0, KT)
    nt = tl.arange(0, BNT)
    base = (kt0 + kt).to(tl.int64)[:, None, None] * stride_k + (nt0 + nt).to(tl.int64)[None, :, None] * NT_STRIDE
    w0 = tl.load(T + base + i0[None, None, :]).to(tl.uint32, bitcast=True)
    w1 = tl.load(T + base + i1[None, None, :]).to(tl.uint32, bitcast=True)
    if ASM:                                     # the window = the top 16 bits of (w0:w1) << (b & 31): one funnel shift
        sh = tl.broadcast_to((b & 31).to(tl.uint32)[None, None, :], w0.shape)
        top = tl.inline_asm_elementwise("shf.l.clamp.b32 $0, $1, $2, $3;", "=r,r,r,r", [w1, w0, sh],
                                        dtype=tl.uint32, is_pure=True, pack=1)
        x = (top >> 16) * MUL1                  # uint32: the wrapping product
    else:
        sh = (48 - (b & 31)).to(tl.uint64)
        st = (((w0.to(tl.uint64) << 32) | w1.to(tl.uint64)) >> sh[None, None, :]) & 0xFFFF
        x = ((st * MUL1) & 0xFFFFFFFF).to(tl.uint32)               # the 32-bit wrapping product
    h = (_bytesum(x, ASM) + 1024).to(tl.float32)
    v = (h * A16 + B16).to(tl.float16)                             # exact in fp32, one rounding: hfma2's value
    # stream order p = 32 (c & 7) + 8 ((r >> 1) & 3) + 4 (c >> 3) + 2 (r >> 3) + (r & 1)  ->  [k = 16 kt + r, n]
    v = tl.reshape(v, (KT, BNT, 8, 4, 2, 2, 2))
    v = tl.permute(v, (0, 5, 3, 6, 1, 4, 2))
    return tl.reshape(v, (KT * 16, BNT * 16))


@triton.jit
def _had(acc, H):
    """acc fp32 [BM_, 128] times the +-1 Hadamard H (bf16 [128, 128]) as two bf16 dots (top + rest), fp32."""

    top = acc.to(tl.bfloat16)
    rest = (acc - top.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(rest, H, tl.dot(top, H))


@triton.jit
def _item(ITEM_E, ITEM_M, CNT, OFF, ORDER, pid, E):
    e = tl.load(ITEM_E + pid)
    ok_e = e < E
    e = tl.minimum(e, E - 1)
    mb = tl.load(ITEM_M + pid)
    c = tl.load(CNT + e)
    o = tl.load(OFF + e)
    m = mb * BM_ + tl.arange(0, BM_)
    ok = (m < c) & ok_e
    pair = tl.load(ORDER + o + m, mask=ok, other=0).to(tl.int64)
    return e, ok_e, ok, pair


@triton.jit
def _gateup(XG, XU, TG, TU, SVG, SVU, SUD, XD, H, ITEM_E, ITEM_M, CNT, OFF, ORDER, E, limit, se_t, sk_t,
            D: tl.constexpr, I: tl.constexpr, BITS: tl.constexpr, ASM: tl.constexpr, KT: tl.constexpr):
    pid, nb = tl.program_id(0), tl.program_id(1)
    e, ok_e, ok, pair = _item(ITEM_E, ITEM_M, CNT, OFF, ORDER, pid, E)
    if ok_e:
        kk = tl.arange(0, 128)
        cols = nb * 128 + kk
        NT: tl.constexpr = 8 * BITS
        acc_g = tl.zeros((BM_, 128), dtype=tl.float32)
        acc_u = tl.zeros((BM_, 128), dtype=tl.float32)
        tg = TG + e.to(tl.int64) * se_t
        tu = TU + e.to(tl.int64) * se_t
        ka = tl.arange(0, 16 * KT)
        for k0 in range(0, D // 16, KT):
            xa = pair[:, None] * D + (k0 * 16 + ka)[None, :]
            ag = tl.load(XG + xa, mask=ok[:, None], other=0.0)
            au = tl.load(XU + xa, mask=ok[:, None], other=0.0)
            acc_g = tl.dot(ag, _decode(tg, k0, nb * 8, sk_t, NT, BITS, 8, ASM, KT), acc_g)
            acc_u = tl.dot(au, _decode(tu, k0, nb * 8, sk_t, NT, BITS, 8, ASM, KT), acc_u)
        h = tl.load(H + kk[:, None] * 128 + kk[None, :])
        g = _had(acc_g, h) * HAD_SCALE * tl.load(SVG + e * I + cols).to(tl.float32)[None, :]
        u = _had(acc_u, h) * HAD_SCALE * tl.load(SVU + e * I + cols).to(tl.float32)[None, :]
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        act = g / (1.0 + tl.exp(-g)) * u
        v = act * tl.load(SUD + e * I + cols).to(tl.float32)[None, :]
        xd = (_had(v, h) * HAD_SCALE).to(tl.float16)
        tl.store(XD + pair[:, None] * I + cols[None, :], xd, mask=ok[:, None])


@triton.jit
def _down(XD, TD, SVD, WTS, Y, H, ITEM_E, ITEM_M, CNT, OFF, ORDER, E, se_t, sk_t, n0, y_stride,
          D: tl.constexpr, I: tl.constexpr, BITS: tl.constexpr, ASM: tl.constexpr, KT: tl.constexpr):
    pid, nb = tl.program_id(0), tl.program_id(1)
    e, ok_e, ok, pair = _item(ITEM_E, ITEM_M, CNT, OFF, ORDER, pid, E)
    if ok_e:
        kk = tl.arange(0, 128)
        cols = n0 + nb * 128 + kk
        NT: tl.constexpr = 8 * BITS
        acc = tl.zeros((BM_, 128), dtype=tl.float32)
        td = TD + e.to(tl.int64) * se_t
        ka = tl.arange(0, 16 * KT)
        for k0 in range(0, I // 16, KT):
            a = tl.load(XD + pair[:, None] * I + (k0 * 16 + ka)[None, :], mask=ok[:, None], other=0.0)
            acc = tl.dot(a, _decode(td, k0, (n0 // 16) + nb * 8, sk_t, NT, BITS, 8, ASM, KT), acc)
        h = tl.load(H + kk[:, None] * 128 + kk[None, :])
        y = _had(acc, h) * HAD_SCALE * tl.load(SVD + e * D + cols).to(tl.float32)[None, :]
        y = y * tl.load(WTS + pair, mask=ok, other=0.0)[:, None]
        tl.store(Y + pair[:, None] * y_stride + (nb * 128 + kk)[None, :], y, mask=ok[:, None])


@triton.jit
def _decode_kernel(T, OUT, sk_t, n_tiles, BITS: tl.constexpr, ASM: tl.constexpr):
    """Tests: W_q of a [128 k, 128 n] block (program (k block, n block)) into OUT [K, N] fp16."""

    kb, nb = tl.program_id(0), tl.program_id(1)
    w = _decode(T, kb * BKT_, nb * 8, sk_t, 8 * BITS, BITS, 8, ASM, BKT_)
    r = kb * 128 + tl.arange(0, 128)
    c = nb * 128 + tl.arange(0, 128)
    tl.store(OUT + r[:, None] * (n_tiles * 16) + c[None, :], w)


# -- host ----------------------------------------------------------------------------------------------------------
def asm_ok(device) -> bool:
    """Inline PTX on a GPU (not under Triton's interpreter); ``TF_DSV41_TC_ASM=0`` turns it off (the same bits)."""

    if torch.device(device).type != "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1":
        return False
    return (os.environ.get("TF_DSV41_TC_ASM", "1").strip() or "1") != "0"


def hadamard(device) -> torch.Tensor:
    i = torch.arange(128)
    par = torch.tensor([v.bit_count() & 1 for v in range(128)])[i[:, None] & i[None, :]]
    return (1.0 - 2.0 * par.float()).to(torch.bfloat16).to(device).contiguous()


def words(trellis: torch.Tensor) -> tuple[torch.Tensor, int]:
    """A stored trellis stack int16 [E, K/16, N/16, 16 bits] as int32 words and its (integer) bits."""

    if trellis.dtype != torch.int16 or trellis.shape[-1] % 16 or not trellis.is_contiguous():
        raise ValueError("x3tc: contiguous int16 trellis of an integer bit width (mul1)")
    return trellis.view(torch.int32), trellis.shape[-1] // 16


def decode(trellis: torch.Tensor, asm: bool | None = None) -> torch.Tensor:
    """W_q [K, N] fp16 of one stored trellis [K/16, N/16, 16 bits] through the kernel's decoder (tests)."""

    w, bits = words(trellis.contiguous())
    kt, nt = trellis.shape[0], trellis.shape[1]
    out = torch.empty((kt * 16, nt * 16), dtype=torch.float16, device=trellis.device)
    _decode_kernel[(kt // BKT, nt // 8)](w, out, nt * 8 * bits, nt, BITS=bits,
                                         ASM=asm_ok(trellis.device) if asm is None else asm)
    return out


def items(pick: torch.Tensor, E: int):
    """The member lists of a row block's routed pairs: (item_e, item_m, cnt, off, order, items) on the device, no
    host sync (item i = (expert, member block); items past the last are expert E: the programs exit)."""

    flat = pick.reshape(-1).to(torch.int64)
    P = flat.numel()
    order = torch.argsort(flat, stable=True).to(torch.int32)
    cnt = torch.bincount(flat, minlength=E)[:E]
    off = torch.cumsum(cnt, 0) - cnt
    blk = (cnt + BM - 1) // BM
    iend = torch.cumsum(blk, 0)
    n = P // BM + E
    i = torch.arange(n, device=pick.device)
    ie = torch.searchsorted(iend, i, right=True)
    im = i - (iend - blk)[ie.clamp(max=E - 1)]
    return ie.to(torch.int32), im.to(torch.int32), cnt.to(torch.int32), off.to(torch.int32), order, n


def rot_in_torch(x: torch.Tensor, pick: torch.Tensor, suh: torch.Tensor) -> torch.Tensor:
    """fp16((x[row] * suh[e]) H / sqrt(128)) per pair (row-major pairs): upstream ``rot_in``'s math (CPU tests)."""

    R, S = pick.shape
    xs = x.float()[:, None, :] * suh[pick.long()].float()                  # [R, S, D]
    h = hadamard(x.device).float()
    y = (xs.reshape(R, S, -1, 128) @ h).reshape(R * S, -1) * HAD_SCALE.value
    return y.to(torch.float16)


class Buffers:
    """Per-pair buffers of a row block: aliased into the shared upstream scratch when it is large enough."""

    def __init__(self, scratch, rows: int, slots: int, D: int, I: int, device) -> None:
        P = rows * slots
        need_x = 2 * P * D * 2
        z = getattr(scratch, "z", None)
        if z is not None and z.numel() * 4 >= need_x and scratch.xg.numel() * 2 >= P * I * 2:
            flat = z.view(torch.float16)
            self.xg, self.xu = flat[:P * D].view(P, D), flat[P * D:2 * P * D].view(P, D)
            self.xd = scratch.xg.view(-1)[:P * I].view(P, I)
            ybuf = scratch.y.view(-1)
        else:
            self.xg = torch.empty((P, D), dtype=torch.float16, device=device)
            self.xu = torch.empty((P, D), dtype=torch.float16, device=device)
            self.xd = torch.empty((P, I), dtype=torch.float16, device=device)
            ybuf = torch.empty((P * D,), dtype=torch.float32, device=device)
        self.halves = 1
        while P * (D // self.halves) > ybuf.numel() or (D // self.halves) % 128:
            self.halves *= 2
            if self.halves > D // 128:
                raise ValueError("x3tc: the scratch cannot hold a column block of Y")
        self.dh = D // self.halves
        self.y = ybuf[:P * self.dh].view(P, self.dh)


def routed(moe, x: torch.Tensor, pick: torch.Tensor, wts: torch.Tensor, limit: float) -> torch.Tensor:
    """This rank's routed experts' partial fp32 [R, D] for a fast prefill run (``prefill_moe``): ``pick`` / ``wts``
    [R, 6] (routed slots only, the kit's fp16 weights)."""

    m = moe.block.keep[0]
    return run(x, pick, wts, m.w1, m.w3, m.w2, limit, scratch=moe.scratch)


def run(x, pick, wts, gate, up, down, limit: float, *, scratch=None, rows: int | None = None,
        asm: bool | None = None) -> torch.Tensor:
    """The routed experts of rows x [R, D] (gate / up / down: ``weights.X3Stack``), in row blocks of ``rows``."""

    R, D = x.shape
    S = pick.shape[1]
    E = gate.trellis.shape[0]
    I = gate.trellis.shape[2] * 16
    dev = x.device
    tg, bits = words(gate.trellis)
    tu, bu = words(up.trellis)
    td, bd = words(down.trellis)
    if not bits == bu == bd:
        raise ValueError("x3tc: gate, up and down of one width")
    asm = asm_ok(dev) if asm is None else asm
    kt, stages, warps = config()
    h = hadamard(dev)
    rows = int(rows or TC_ROWS)
    out = torch.empty((R, D), dtype=torch.float32, device=dev)
    buf = Buffers(scratch, min(rows, R), S, D, I, dev)
    se_gu, sk_gu = tg.shape[1] * tg.shape[2] * tg.shape[3], tg.shape[2] * tg.shape[3]
    se_d, sk_d = td.shape[1] * td.shape[2] * td.shape[3], td.shape[2] * td.shape[3]
    cuda = dev.type == "cuda"
    for a in range(0, R, rows):
        b = min(R, a + rows)
        pk, w = pick[a:b].contiguous(), wts[a:b].contiguous()
        P = (b - a) * S
        xg, xu, xd, y = buf.xg[:P], buf.xu[:P], buf.xd[:P], buf.y[:P]
        if cuda:
            from tensorfold.cuda.exl3 import experts as x3

            x3._ext().rot_in(x[a:b], x.stride(0), pk, gate.suh, up.suh, xg, xu, b - a, D, S, E)
        else:
            xg.copy_(rot_in_torch(x[a:b], pk, gate.suh))
            xu.copy_(rot_in_torch(x[a:b], pk, up.suh))
        ie, im, cnt, off, order, n = items(pk, E)
        _gateup[(n, I // 128)](xg, xu, tg, tu, gate.svh, up.svh, down.suh, xd, h, ie, im, cnt, off, order, E,
                               float(limit), se_gu, sk_gu, D=D, I=I, BITS=bits, ASM=asm, KT=kt, num_warps=warps,
                               num_stages=stages)
        wf = w.reshape(-1).to(torch.float32).contiguous()
        for half in range(buf.halves):
            n0 = half * buf.dh
            _down[(n, buf.dh // 128)](xd, td, down.svh, wf, y, h, ie, im, cnt, off, order, E, se_d, sk_d, n0,
                                      y.stride(0), D=D, I=I, BITS=bits, ASM=asm, KT=kt, num_warps=warps,
                                      num_stages=stages)
            ys = y.view(b - a, S, buf.dh)
            o = out[a:b, n0:n0 + buf.dh]
            o.copy_(ys[:, 0])
            for k in range(1, S):
                o.add_(ys[:, k])
    return out


def flops(rows: int, topk: int = 6, D: int = 5120, I: int = 1152) -> float:
    return 2.0 * rows * topk * 3 * D * I


__all__ = ["BM", "Buffers", "decode", "flops", "items", "rot_in_torch", "routed", "run", "words"]
