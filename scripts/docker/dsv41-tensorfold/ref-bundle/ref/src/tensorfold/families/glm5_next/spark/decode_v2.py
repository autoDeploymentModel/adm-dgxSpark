"""Decode-step kernels v2 for GLM-5.3-Flash (patches/0130, ``GLM53_TF_DECODE_KERNELS=v2``): fewer kernel launches
and hidden launch latency for windows of 1-16 rows (serial steps, verify windows, MTP steps), with the bits of the
kernels they replace.

A 1-row step launches about 1,560 kernels a rank (90 of them NCCL all-gathers), most of them small or short: every
split-K matmul is two kernels (the slices, then ``qmm._reduce``), the router four (slices, their sum, top-k,
grouping), the EXL3 experts five, and the shared expert's result is copied into its slot. In a CUDA graph each
boundary costs the launch gap plus the drain of the kernel before it. The features (comma list after ``v2``;
``-name`` drops one, ``+name`` or ``name`` adds one; ``v2`` alone is every feature but ``pdl``):

``fixup``      split-K matmuls (``qmm.matmul``, 4-bit, <= 16 rows) in one kernel: every K slice stores its fp32 partial
               as before, then takes a ticket on its column tile; the last slice to arrive adds the slices in slice
               order (``_reduce``'s sum, loads through L2) and stores the result. Also takes strided outputs and
               group sums (``pairs``, ``sharedout``).
``route``      the MoE router in one kernel (<= 16 rows): the router's K slices as before; the last program adds them
               in order, runs every row's top-k (``glue._topk``'s arithmetic on a [rows, experts] tile) and groups
               the window's experts (``glue._group``'s code).
``exl3``       the EXL3 routed experts in three kernels instead of five (<= 16 rows): the grouped trellis GEMV with
               its weight words and input fragments loaded one k tile ahead (registers; the same mma sequence), and
               the gate/up and down epilogues run by the last of a Hadamard block's programs (``exl3_dec.cu``).
``pairs``      KDA: the forget/output gate inputs' group sums in one launch, and their two 128-wide matmuls in one;
               DSA: the key and value projections of the latent in one launch.
``sharedout``  the EXL3 shared expert's down projection writes straight into its slot of the expert outputs (no copy).
``hc``         the hyper-connection mix's partial dots (``glue._hc_partial``) with their K loop unrolled: the 8
               blocks of weights and streams are loaded at once instead of one DRAM round trip after another; the
               same dots and squares added in the same order.
``pdl``        programmatic dependent launch: every v2 kernel and the glue kernels are launched with the programmatic
               stream serialization attribute and wait (``griddepcontrol.wait``) before touching anything an earlier
               kernel wrote, so a kernel's blocks become resident and prefetch their weights into L2 while the
               previous kernel drains. Needs sm_90+ and a Triton with ``gdc_wait``; opt in with ``v2,pdl``.

Exactness: every feature keeps the per-element arithmetic, the K slices and the summation order of the kernel it
replaces (the fixup adds the same fp32 partials in the same order as ``_reduce``; the top-k picks and weights are
the same float operations per row; the EXL3 kernels run the same mma sequence and the same epilogue code; unrolling
reorders loads, never adds). Tickets decide which program adds, not what is added. So v2 gives the v1 bits for every
row count, which keeps the three guarantees: rows of a window equal serial steps, drafted replies equal serial ones,
and a state left by decoding resumes like a fresh (exact, 64-row-chunk) prefill -- prefill chunks of more than 16 rows
still run the v1 kernels, with the same bits. Ranks may even differ in the knob without changing a bit.
"""

from __future__ import annotations

import contextlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from . import exl3_mm, glue, qmm

try:                                     # Triton >= 3.3: grid dependency control (programmatic dependent launch)
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_launch, gdc_wait as _gdc_wait
    GDC = True
except Exception:  # noqa: BLE001
    GDC = False

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_launch():
        pass

ENV = "GLM53_TF_DECODE_KERNELS"
FEATURES = ("fixup", "route", "exl3", "pairs", "sharedout", "hc", "pdl")
DEFAULT_V2 = ("fixup", "route", "exl3", "pairs", "sharedout", "hc")
MAX_ROWS = 16                           # route / exl3: windows up to this many rows (one 16-row member tile)
MM_ROWS = 32                            # fixup / pairs / sharedout: calls up to this many rows (batched windows)
# weight bytes a PDL-launched matmul program prefetches into L2 before it waits (GLM53_TF_DEC_PF_KB, 0 = none)
PF_KB = int(os.environ.get("GLM53_TF_DEC_PF_KB", "16"))
# the decode EXL3 kernels' column tiles (gate/up, down): they place work, the warps and K splits of
# exl3_mm.GATEUP_CFG / DOWN_CFG define the sums (GLM53_TF_DEC_EXL3_NT="8,8"; each of 2, 4, 8)
EXL3_NT = tuple(int(v) for v in os.environ.get("GLM53_TF_DEC_EXL3_NT", "8,8").split(","))

SPEC: frozenset[str] = frozenset()
PDL = False


def parse(value: str | None) -> frozenset[str]:
    """``GLM53_TF_DECODE_KERNELS``: '' / v1 / off (upstream kernels), v2, or v2 with a comma list of changes."""

    raw = (value or "").strip().lower()
    if raw in ("", "0", "v1", "off", "none"):
        return frozenset()
    toks = [t.strip() for t in raw.split(",") if t.strip()]
    if toks[0] != "v2":
        raise ValueError(f"{ENV} must be v1 or v2[,feature,-feature...], not {value!r}")
    feats = set(DEFAULT_V2)
    for t in toks[1:]:
        name = t[1:] if t[0] in "+-" else t
        if name not in FEATURES:
            raise ValueError(f"{ENV}: unknown feature {name!r} (one of {', '.join(FEATURES)})")
        if t[0] == "-":
            feats.discard(name)
        else:
            feats.add(name)
    return frozenset(feats)


def pdl_supported() -> bool:
    if not GDC or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 9


def has(feature: str) -> bool:
    return feature in SPEC


def configure(value: str | None = None) -> frozenset[str]:
    """Read the knob (or ``value``) and install the kernels. CUDA graphs keep the kernels they captured."""

    return _apply(parse(os.environ.get(ENV) if value is None else value))


def _apply(spec: frozenset[str]) -> frozenset[str]:
    global SPEC, PDL
    if "pdl" in spec and not pdl_supported():
        print(f"[tensorfold] {ENV}: programmatic dependent launch needs sm_90+ and Triton's gdc_wait; pdl is off",
              file=sys.stderr, flush=True)
        spec = spec - {"pdl"}
    SPEC = spec
    PDL = "pdl" in spec
    qmm.V2 = sys.modules[__name__] if "fixup" in spec else None
    exl3_mm.V2 = sys.modules[__name__] if "exl3" in spec else None
    _install_glue()
    return spec


@contextlib.contextmanager
def using(value: str | None):
    """Tests: run with ``value`` (eager kernels; graphs already captured keep theirs), then restore."""

    saved = SPEC
    configure(value or "")
    try:
        yield SPEC
    finally:
        _apply(saved)


# -- launch helpers ---------------------------------------------------------------------------------------------
class _Launch:
    """``kernel[grid](...)`` with extra launch arguments (the PDL flag and attribute): stands in for a glue kernel."""

    def __init__(self, kernel, **extra) -> None:
        self.kernel, self.extra = kernel, extra

    def __getitem__(self, grid):
        run = self.kernel[grid]
        extra = self.extra
        return lambda *args, **kw: run(*args, **kw, **extra)


def _pdl_kw() -> dict:
    return {"launch_pdl": True} if PDL else {}


@triton.jit
def _enter(PDL: tl.constexpr):
    """PDL: wait for the previous kernel (all its writes visible), then let the next one launch."""

    if PDL:
        _gdc_wait()
        _gdc_launch()


@triton.jit
def _l2_prefetch(ptrs):
    tl.inline_asm_elementwise("prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs],
                              dtype=tl.int32, is_pure=False, pack=1)


# -- split-K matmuls with the reduction in the kernel (``fixup``) --------------------------------------------------
@triton.jit
def _qmm_acc(X, XS, W, S, B, M, x_stride, xs_stride, pid_m, pid_n, pid_s,
             N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr, BLOCK_N: tl.constexpr,
             GPI: tl.constexpr):
    """``qmm._qmm``'s sums for one (row tile, column tile, K slice), line for line (group sums may be strided)."""

    KG: tl.constexpr = K // 64
    PER: tl.constexpr = KG // SK
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, 64)
    rw = tl.arange(0, 8)
    shifts = tl.arange(0, 8) * 4
    m_ok = rm < M
    n_ok = rn < N
    tile = W + pid_n * (KG * BLOCK_N * 8)
    local = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
    for i in range(PER // GPI):
        for j in tl.static_range(GPI):
            g = pid_s * PER + i * GPI + j
            words = tl.load(tile + g * (BLOCK_N * 8) + local[:, None] * 8 + rw[None, :])
            x = tl.load(X + rm[:, None] * x_stride + (g * 64 + rk)[None, :], mask=m_ok[:, None], other=0.0)
            q = (words[:, :, None] >> shifts[None, None, :]) & 0xF
            q = tl.reshape(q, (BLOCK_N, 64)).to(tl.bfloat16)
            p = tl.dot(x, tl.trans(q))
            s = tl.load(S + g * N + rn, mask=n_ok, other=0.0).to(tl.float32)
            b = tl.load(B + g * N + rn, mask=n_ok, other=0.0).to(tl.float32)
            xs = tl.load(XS + rm * xs_stride + g, mask=m_ok, other=0.0)
            acc = acc + p * s[None, :] + xs[:, None] * b[None, :]
    return acc


@triton.jit
def _qmm_prefetch(W, pid_n, pid_s, K: tl.constexpr, SK: tl.constexpr, BLOCK_N: tl.constexpr, PFL: tl.constexpr):
    """The first PFL 128-byte lines of this program's weight words (one contiguous run) into L2."""

    KG: tl.constexpr = K // 64
    PER: tl.constexpr = KG // SK
    LINES: tl.constexpr = PER * BLOCK_N * 8 // 32                   # 32 words a line
    base = W + pid_n * (KG * BLOCK_N * 8) + pid_s * (PER * BLOCK_N * 8)
    line = tl.minimum(tl.arange(0, PFL), LINES - 1)
    _l2_prefetch(base + line * 32)


@triton.jit
def _qmm_out(acc, OUT, PART, CNT, M, out_stride, pid_m, pid_n, pid_s, cidx,
             N: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr, BLOCK_N: tl.constexpr, F32: tl.constexpr):
    """SK == 1: the store of ``qmm._qmm``. Else this slice's partial as ``_qmm`` stores it, then a ticket on the
    column tile; the last slice adds the SK partials in slice order (``qmm._reduce``'s sum) and stores it."""

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_mask = (rm < M)[:, None] & (rn < N)[None, :]
    if SK == 1:
        if F32:
            tl.store(OUT + rm[:, None] * out_stride + rn[None, :], acc, mask=out_mask)
        else:
            tl.store(OUT + rm[:, None] * out_stride + rn[None, :], acc.to(tl.bfloat16), mask=out_mask)
    else:
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=out_mask)
        tl.debug_barrier()                                          # every thread's partial before the ticket
        ticket = tl.atomic_add(CNT + cidx, 1, sem="acq_rel", scope="gpu")
        if ticket == SK - 1:
            tot = tl.load(PART + rm[:, None] * N + rn[None, :], mask=out_mask, other=0.0, cache_modifier=".cg")
            for s in tl.static_range(1, SK):
                tot = tot + tl.load(PART + (s * M + rm[:, None]) * N + rn[None, :], mask=out_mask, other=0.0,
                                    cache_modifier=".cg")
            if F32:
                tl.store(OUT + rm[:, None] * out_stride + rn[None, :], tot, mask=out_mask)
            else:
                tl.store(OUT + rm[:, None] * out_stride + rn[None, :], tot.to(tl.bfloat16), mask=out_mask)
            tl.atomic_xchg(CNT + cidx, 0, sem="relaxed", scope="gpu")     # ready for the next launch


@triton.jit
def _qmm2(X, XS, W, S, B, OUT, PART, CNT, M, x_stride, xs_stride, out_stride,
          N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr, BLOCK_N: tl.constexpr,
          GPI: tl.constexpr, F32: tl.constexpr, PDL: tl.constexpr, PFL: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    if PDL:
        if PFL > 0:
            _qmm_prefetch(W, pid_n, pid_s, K, SK, BLOCK_N, PFL)
        _enter(PDL)
    acc = _qmm_acc(X, XS, W, S, B, M, x_stride, xs_stride, pid_m, pid_n, pid_s, N, K, SK, BM, BLOCK_N, GPI)
    _qmm_out(acc, OUT, PART, CNT, M, out_stride, pid_m, pid_n, pid_s, pid_m * tl.num_programs(1) + pid_n,
             N, SK, BM, BLOCK_N, F32)


@triton.jit
def _qmm2_pair(X0, XS0, W0, S0, B0, OUT0, X1, XS1, W1, S1, B1, OUT1, PART, CNT, M,
               x_stride0, xs_stride0, out_stride0, x_stride1, xs_stride1, out_stride1,
               N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr, BLOCK_N: tl.constexpr,
               GPI: tl.constexpr, F32: tl.constexpr, PDL: tl.constexpr, PFL: tl.constexpr):
    """Two matmuls of one shape in one launch: program (row tile, column tile, mat * SK + slice)."""

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    mat = tl.program_id(2) // SK
    pid_s = tl.program_id(2) % SK
    tiles = tl.num_programs(0) * tl.num_programs(1)
    cidx = pid_m * tl.num_programs(1) + pid_n
    if mat == 0:
        if PDL:
            if PFL > 0:
                _qmm_prefetch(W0, pid_n, pid_s, K, SK, BLOCK_N, PFL)
            _enter(PDL)
        acc = _qmm_acc(X0, XS0, W0, S0, B0, M, x_stride0, xs_stride0, pid_m, pid_n, pid_s, N, K, SK, BM, BLOCK_N,
                       GPI)
        _qmm_out(acc, OUT0, PART, CNT, M, out_stride0, pid_m, pid_n, pid_s, cidx, N, SK, BM, BLOCK_N, F32)
    else:
        if PDL:
            if PFL > 0:
                _qmm_prefetch(W1, pid_n, pid_s, K, SK, BLOCK_N, PFL)
            _enter(PDL)
        acc = _qmm_acc(X1, XS1, W1, S1, B1, M, x_stride1, xs_stride1, pid_m, pid_n, pid_s, N, K, SK, BM, BLOCK_N,
                       GPI)
        _qmm_out(acc, OUT1, PART + SK * M * N, CNT + tiles, M, out_stride1, pid_m, pid_n, pid_s, cidx, N, SK, BM,
                 BLOCK_N, F32)


_COUNTERS: dict[tuple, torch.Tensor] = {}
COUNTER_SLOTS = 8192


def counters(key: torch.Tensor, n: int = COUNTER_SLOTS) -> torch.Tensor:
    """Zeroed int32 tickets owned by the scratch tensor ``key`` (one set per partial buffer, so two windows that
    run concurrently on different buffers never share one). Every launch leaves them at zero. Allocated on the
    first (eager) use, before any graph capture."""

    k = (key.device.index, key.data_ptr(), n)
    c = _COUNTERS.get(k)
    if c is None:
        c = torch.zeros((n,), dtype=torch.int32, device=key.device)
        _COUNTERS[k] = c
    return c


def _cfg(q: qmm.Q4, m: int) -> tuple[int, int, int, int, int]:
    """(row tile, K slices, groups a step, warps, stages): ``qmm.matmul``'s choice for ``m`` rows (the row tile and
    the settings place work; the K slices define the sums)."""

    bm = qmm.bucket(m)
    c_gpi, warps, stages = qmm.SHAPE_CFG.get(f"{q.n}x{q.k}", qmm.CONFIG[bm]) if bm == 16 else qmm.CONFIG[bm]
    sk = qmm.split_k(q.n, q.k)
    return bm, sk, qmm.gpi_for((q.k // qmm.GS) // sk, c_gpi), warps, stages


def _pfl(sk: int, k: int) -> int:
    if not PDL or PF_KB <= 0:
        return 0
    lines = (k // qmm.GS) // sk * qmm.BN * 8 // 32
    return min(triton.next_power_of_2(max(PF_KB * 1024 // 128, 1)), triton.next_power_of_2(lines))


def matmul(x: torch.Tensor, q, xs: torch.Tensor | None = None, *, out: torch.Tensor | None = None,
           f32: bool = False, part: torch.Tensor | None = None) -> torch.Tensor | None:
    """``qmm.matmul`` for 4-bit weights and <= MM_ROWS rows with a partial buffer (the forward's ``b.sk``): one
    kernel. ``out`` may have strided rows (unit column stride). None: not handled here (the caller runs v1)."""

    if not isinstance(q, qmm.Q4) or part is None:
        return None
    m, k = x.shape
    if m > MM_ROWS or m == 0 or k != q.k or x.stride(1) != 1 or x.dtype != torch.bfloat16:
        return None
    if xs is None:
        xs = qmm.group_sums(x)
    if xs.stride(1) != 1:
        return None
    if out is None:
        out = torch.empty((m, q.n), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    elif out.shape != (m, q.n) or out.stride(1) != 1:
        return None
    bm, sk, gpi, warps, stages = _cfg(q, m)
    grid = (triton.cdiv(m, bm), triton.cdiv(q.n, qmm.BN), sk)
    if sk > 1 and (part.numel() < sk * m * q.n or grid[0] * grid[1] > COUNTER_SLOTS):
        return None
    _qmm2[grid](x, xs, q.weight, q.scales, q.biases, out, part, counters(part), m, x.stride(0), xs.stride(0),
                out.stride(0), N=q.n, K=k, SK=sk, BM=bm, BLOCK_N=qmm.BN, GPI=gpi, F32=f32, PDL=PDL,
                PFL=_pfl(sk, k), num_warps=warps, num_stages=stages, **_pdl_kw())
    return out


def pair(x0: torch.Tensor, xs0: torch.Tensor, q0, out0: torch.Tensor, x1: torch.Tensor, xs1: torch.Tensor, q1,
         out1: torch.Tensor, part: torch.Tensor) -> bool:
    """out0 = x0 @ q0.T and out1 = x1 @ q1.T (bf16) in one launch, each with ``qmm.matmul``'s bits. False: not
    handled (different shapes, BF16 weights, too many rows, or ``pairs`` off)."""

    if "pairs" not in SPEC or "fixup" not in SPEC:
        return False
    if not (isinstance(q0, qmm.Q4) and isinstance(q1, qmm.Q4)) or (q0.n, q0.k) != (q1.n, q1.k):
        return False
    m, k = x0.shape
    if m > MM_ROWS or m == 0 or x1.shape != (m, k) or k != q0.k:
        return False
    for t in (x0, x1, xs0, xs1, out0, out1):
        if t.stride(1) != 1:
            return False
    if x0.dtype != torch.bfloat16 or x1.dtype != torch.bfloat16 or out0.shape != (m, q0.n) or out1.shape != (m, q0.n):
        return False
    bm, sk, gpi, warps, stages = _cfg(q0, m)
    grid = (triton.cdiv(m, bm), triton.cdiv(q0.n, qmm.BN), 2 * sk)
    if sk > 1 and (part.numel() < 2 * sk * m * q0.n or 2 * grid[0] * grid[1] > COUNTER_SLOTS):
        return False
    _qmm2_pair[grid](x0, xs0, q0.weight, q0.scales, q0.biases, out0,
                                   x1, xs1, q1.weight, q1.scales, q1.biases, out1, part, counters(part), m,
                                   x0.stride(0), xs0.stride(0), out0.stride(0), x1.stride(0), xs1.stride(0),
                                   out1.stride(0), N=q0.n, K=k, SK=sk, BM=bm, BLOCK_N=qmm.BN, GPI=gpi, F32=False,
                                   PDL=PDL, PFL=_pfl(sk, k), num_warps=warps, num_stages=stages, **_pdl_kw())
    return True


def _scratch(owner, name: str, shape: tuple, dtype, device) -> torch.Tensor:
    """A buffer kept on ``owner`` (a forward's Buffers, an EXL3 Scratch), allocated once at its full size on the
    first (eager) use, before any graph capture; zeroed."""

    t = getattr(owner, name, None)
    if t is None:
        t = torch.zeros(shape, dtype=dtype, device=device)
        setattr(owner, name, t)
    if t.shape != shape:
        raise RuntimeError(f"decode_v2: scratch {name} is {tuple(t.shape)}, not {shape}")
    return t


def _pairable(q0, q1, m: int) -> bool:
    return ("pairs" in SPEC and "fixup" in SPEC and 0 < m <= MM_ROWS and isinstance(q0, qmm.Q4)
            and isinstance(q1, qmm.Q4) and (q0.n, q0.k) == (q1.n, q1.k))


def kda_gates(p: torch.Tensor, k, b, R: int) -> bool:
    """KDA's gate inputs: the 64-group sums of f_a and g_a (adjacent columns of the projection rows) in one launch,
    then f_b and g_b in one launch (``pairs``). False: run v1."""

    if k.ga_off != k.fa_off + 128 or not _pairable(k.fb, k.gb, R):
        return False
    xs4 = _scratch(b, "_v2_kxs4", (b.rows, 4), torch.float32, b.ids.device)[:R]
    qmm.group_sums(p[:, k.fa_off:k.fa_off + 256], xs4)
    fa = p[:, k.fa_off:k.fa_off + 128]
    ga = p[:, k.ga_off:k.ga_off + 128]
    if not pair(fa, xs4[:, 0:2], k.fb, b.ka[:R], ga, xs4[:, 2:4], k.gb, b.kg[:R], b.sk):
        raise RuntimeError("decode_v2: KDA gate pair refused after its checks")
    return True


def kv_pair(lat: torch.Tensor, xs: torch.Tensor, kv_k, kv_v, kn: torch.Tensor, vn: torch.Tensor, part) -> bool:
    """DSA's key and value projections of the latent in one launch (``pairs``). False: run v1."""

    if not _pairable(kv_k, kv_v, lat.shape[0]):
        return False
    return pair(lat, xs, kv_k, kn, lat, xs, kv_v, vn, part)


def shared_out(b, q, R: int, slot: int) -> torch.Tensor | None:
    """``sharedout``: the view of the expert outputs' shared slot [R, D] (strided rows) that the shared expert's
    down projection writes directly, or None (v1: into ``b.sy``, then a copy)."""

    if "sharedout" not in SPEC or "fixup" not in SPEC or not 0 < R <= MM_ROWS or not isinstance(q, qmm.Q4):
        return None
    if q.n != b.ey.shape[2] or b.sk.numel() < qmm.split_k(q.n, q.k) * R * q.n:
        return None
    if -(-R // qmm.bucket(R)) * -(-q.n // qmm.BN) > COUNTER_SLOTS:
        return None
    return b.ey[:R, slot]


# -- the MoE router in one kernel (``route``) ----------------------------------------------------------------------
@triton.jit
def _route(X, W, BIAS, PART, CNT, MLOG, PICK, WTS, UIDS, UCOUNT, UMEM, M, x_stride, scale,
           D: tl.constexpr, NE: tl.constexpr, BM: tl.constexpr, BLOCK_E: tl.constexpr, BK: tl.constexpr,
           KS: tl.constexpr, TOPK: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr, SLOTP: tl.constexpr,
           NORM: tl.constexpr, MAXU: tl.constexpr, MAXM: tl.constexpr, PDL: tl.constexpr):
    """Program (0, expert tile, K slice): ``glue._router_part``'s partial; the last program to finish then does
    ``_router_sum``, ``_topk`` for every row at once, and ``_group``."""

    _enter(PDL)
    # glue._router_part
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    re = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
    s = tl.program_id(2)
    rk = tl.arange(0, BK)
    m_ok = rm < M
    e_ok = re < NE
    acc = tl.zeros((BM, BLOCK_E), dtype=tl.float32)
    lo = s * (D // KS)
    for k0 in range(lo, lo + D // KS, BK):
        x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
        w = tl.load(W + re[:, None] * D + (k0 + rk)[None, :], mask=e_ok[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(PART + (s * M + rm[:, None]) * NE + re[None, :], acc, mask=m_ok[:, None] & e_ok[None, :])
    tl.debug_barrier()
    ticket = tl.atomic_add(CNT, 1, sem="acq_rel", scope="gpu")
    if ticket == tl.num_programs(1) * tl.num_programs(2) - 1:
        rows = tl.arange(0, BM)
        ar = tl.arange(0, BLOCK)
        ak = tl.arange(0, SLOTP)
        r_ok = rows < M
        ok = ar < NE
        mk = r_ok[:, None] & ok[None, :]
        # glue._router_sum: the slices in order
        lg = tl.load(PART + rows[:, None] * NE + ar[None, :], mask=mk, other=0.0, cache_modifier=".cg")
        for t in tl.static_range(1, KS):
            lg = lg + tl.load(PART + (t * M + rows[:, None]) * NE + ar[None, :], mask=mk, other=0.0,
                              cache_modifier=".cg")
        tl.store(MLOG + rows[:, None] * NE + ar[None, :], lg, mask=mk)
        # glue._topk, every row of the tile at once (the same float operations per row)
        score = 1.0 / (1.0 + tl.exp(-lg))
        choice = tl.where(ok[None, :], score + tl.load(BIAS + ar, mask=ok, other=0.0)[None, :], float("-inf"))
        picks = tl.zeros((BM, SLOTP), dtype=tl.int32)
        wts = tl.zeros((BM, SLOTP), dtype=tl.float32)
        total = tl.zeros((BM,), dtype=tl.float32)
        for k in tl.static_range(TOPK):
            mx = tl.max(choice, axis=1)
            idx = tl.min(tl.where(choice == mx[:, None], ar[None, :], BLOCK), axis=1)
            sk = tl.sum(tl.where(ar[None, :] == idx[:, None], score, 0.0), axis=1)
            picks = tl.where(ak[None, :] == k, idx[:, None], picks)
            wts = tl.where(ak[None, :] == k, sk[:, None], wts)
            total += sk
            choice = tl.where(ar[None, :] == idx[:, None], float("-inf"), choice)
        if NORM:
            wts = wts / (total[:, None] + 1e-20)
        wts = wts * scale
        picks = tl.where(ak[None, :] == TOPK, NE, picks)
        wts = tl.where(ak[None, :] == TOPK, 1.0, wts)
        smask = r_ok[:, None] & (ak < SLOTS)[None, :]
        tl.store(PICK + rows[:, None] * SLOTS + ak[None, :], picks, mask=smask)
        tl.store(WTS + rows[:, None] * SLOTS + ak[None, :], wts, mask=smask)
        tl.debug_barrier()                                          # the picks, read back below by every thread
        # glue._group
        counts = tl.zeros((BLOCK,), dtype=tl.int32)
        for r in range(M):
            for kk in tl.static_range(SLOTS):
                e = tl.load(PICK + r * SLOTS + kk, cache_modifier=".cg")
                counts += tl.where(ar == e, 1, 0)
        used = counts > 0
        place = tl.cumsum(used.to(tl.int32), axis=0) - 1
        n_used = tl.sum(used.to(tl.int32), axis=0)
        tl.store(UIDS + place, ar, mask=used)
        tl.store(UCOUNT, n_used)
        filled = tl.zeros((BLOCK,), dtype=tl.int32)
        for r in range(M):
            for kk in tl.static_range(SLOTS):
                e = tl.load(PICK + r * SLOTS + kk, cache_modifier=".cg")
                hit = ar == e
                tl.store(UMEM + place * MAXM + filled, r * 32 + kk, mask=hit)
                filled += tl.where(hit, 1, 0)
        for j in range(MAXM):
            tl.store(UMEM + place * MAXM + j, -1, mask=used & (filled <= j))
        tail = n_used + ar
        for j in range(MAXM):
            tl.store(UMEM + tail * MAXM + j, -1, mask=tail < MAXU)
        tl.atomic_xchg(CNT, 0, sem="relaxed", scope="gpu")


def route(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, mlog: torch.Tensor, pick: torch.Tensor,
          wts: torch.Tensor, grp, top_k: int, experts: int, scale: float, norm: bool) -> bool:
    """``glue.router`` then ``glue.select`` in one kernel, same outputs (mlog too). False: run v1."""

    if "route" not in SPEC:
        return False
    m, d = x.shape
    ne = w.shape[0]
    ks = glue.ROUTER_KS
    slots = top_k + 1
    if m > MAX_ROWS or m == 0 or ks <= 1 or d % (ks * 64) or ne != experts or grp.members.shape[1] != m:
        return False
    if not (mlog.is_contiguous() and pick.is_contiguous() and wts.is_contiguous() and x.stride(1) == 1):
        return False
    if pick.shape != (m, slots) or wts.shape != (m, slots):
        return False
    part = _route_part(mlog, ks * MAX_ROWS * ne)
    block = triton.next_power_of_2(experts + 1)
    _route[(1, triton.cdiv(ne, 32), ks)](x, w, bias, part, counters(part, 1), mlog, pick, wts, grp.ids, grp.count,
                                          grp.members, m, x.stride(0), float(scale), D=d, NE=ne, BM=16, BLOCK_E=32,
                                          BK=64, KS=ks, TOPK=top_k, SLOTS=slots, BLOCK=block,
                                          SLOTP=triton.next_power_of_2(slots), NORM=norm, MAXU=grp.ids.shape[0],
                                          MAXM=grp.members.shape[1], PDL=PDL, num_warps=4, num_stages=3,
                                          **_pdl_kw())
    return True


_ROUTE_PARTS: dict[tuple, torch.Tensor] = {}


def _route_part(owner: torch.Tensor, n: int) -> torch.Tensor:
    k = (owner.device.index, owner.data_ptr())
    t = _ROUTE_PARTS.get(k)
    if t is None or t.numel() < n:
        t = torch.empty((n,), dtype=torch.float32, device=owner.device)
        _ROUTE_PARTS[k] = t
    return t


# -- hyper-connection mix (``hc``) ----------------------------------------------------------------------------------
@triton.jit
def _hc_partial2(X, FN, PART, WIDE: tl.constexpr, NB: tl.constexpr, SUB: tl.constexpr, PDL: tl.constexpr = False):
    """``glue._hc_partial`` with its K loop unrolled: the same dots and squares added in the same order."""

    _enter(PDL)
    r = tl.program_id(0)
    b = tl.program_id(1)
    KB: tl.constexpr = WIDE // NB
    m = tl.arange(0, 32)
    k = tl.arange(0, SUB)
    acc = tl.zeros((32,), dtype=tl.float32)
    ss = tl.zeros((SUB,), dtype=tl.float32)
    for t in tl.static_range(KB // SUB):
        base = b * KB + t * SUB
        x = tl.load(X + r * WIDE + base + k).to(tl.float32)
        w = tl.load(FN + m[:, None] * WIDE + base + k[None, :], mask=m[:, None] < 24, other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
        ss += x * x
    tl.store(PART + (r * NB + b) * 32 + m, acc, mask=m < 24)
    tl.store(PART + (r * NB + b) * 32 + 24, tl.sum(ss, axis=0))


# -- PDL wrappers of the glue kernels (the originals inlined after the wait) --------------------------------------
_ORIG = {name: getattr(glue, name) for name in ("_embed", "_embed_b16", "_rmsnorm", "_hc_partial", "_hc_finish",
                                                "_hc_post", "_residual_add", "_stream_mean", "_swiglu", "_combine")}
_ORIG_GROUP_SUMS = qmm._group_sums
_o_embed, _o_embed_b16, _o_rmsnorm = _ORIG["_embed"], _ORIG["_embed_b16"], _ORIG["_rmsnorm"]
_o_hc_partial, _o_hc_finish, _o_hc_post = _ORIG["_hc_partial"], _ORIG["_hc_finish"], _ORIG["_hc_post"]
_o_residual_add, _o_stream_mean, _o_swiglu, _o_combine = (_ORIG["_residual_add"], _ORIG["_stream_mean"],
                                                          _ORIG["_swiglu"], _ORIG["_combine"])


@triton.jit
def _p_embed(IDS, W, S, B, OUT, D: tl.constexpr, COPIES: tl.constexpr):
    _enter(True)
    _o_embed(IDS, W, S, B, OUT, D, COPIES)


@triton.jit
def _p_embed_b16(IDS, W, OUT, D: tl.constexpr, COPIES: tl.constexpr):
    _enter(True)
    _o_embed_b16(IDS, W, OUT, D, COPIES)


@triton.jit
def _p_rmsnorm(X, x_stride, W, OUT, o_stride, XS, eps, D: tl.constexpr, BLOCK: tl.constexpr, SUMS: tl.constexpr):
    _enter(True)
    _o_rmsnorm(X, x_stride, W, OUT, o_stride, XS, eps, D, BLOCK, SUMS)


@triton.jit
def _p_hc_partial(X, FN, PART, WIDE: tl.constexpr, NB: tl.constexpr, SUB: tl.constexpr):
    _enter(True)
    _o_hc_partial(X, FN, PART, WIDE, NB, SUB)


@triton.jit
def _p_hc_finish(X, PART, BASE, SCALE, NW, OUT, XS, POST, COMB, eps_norm, hc_eps, D: tl.constexpr, S: tl.constexpr,
                 NB: tl.constexpr, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    _enter(True)
    _o_hc_finish(X, PART, BASE, SCALE, NW, OUT, XS, POST, COMB, eps_norm, hc_eps, D, S, NB, ITERS, BLOCK)


@triton.jit
def _p_hc_post(X, XOUT, G, POST, COMB, RS, D: tl.constexpr, S: tl.constexpr, WORLD: tl.constexpr,
               BLOCK: tl.constexpr):
    _enter(True)
    _o_hc_post(X, XOUT, G, POST, COMB, RS, D, S, WORLD, BLOCK)


@triton.jit
def _p_residual_add(X, XOUT, G, RS, D: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    _enter(True)
    _o_residual_add(X, XOUT, G, RS, D, WORLD, BLOCK)


@triton.jit
def _p_stream_mean(X, OUT, D: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    _enter(True)
    _o_stream_mean(X, OUT, D, S, BLOCK)


@triton.jit
def _p_swiglu(GU, OUT, XS, LIMIT, W: tl.constexpr, BLOCK: tl.constexpr):
    _enter(True)
    _o_swiglu(GU, OUT, XS, LIMIT, W, BLOCK)


@triton.jit
def _p_combine(Y, WTS, OUT, D: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
    _enter(True)
    _o_combine(Y, WTS, OUT, D, SLOTS, BLOCK)


@triton.jit
def _p_group_sums(X, XS, x_stride, K: tl.constexpr, GB: tl.constexpr):
    _enter(True)
    _ORIG_GROUP_SUMS(X, XS, x_stride, K, GB)


_PDL_WRAPPERS = {"_embed": _p_embed, "_embed_b16": _p_embed_b16, "_rmsnorm": _p_rmsnorm, "_hc_post": _p_hc_post,
                 "_residual_add": _p_residual_add, "_stream_mean": _p_stream_mean, "_swiglu": _p_swiglu,
                 "_combine": _p_combine}


def _install_glue() -> None:
    """Point glue's (and qmm's group-sum) kernel names at the v2 / PDL kernels, or back at the originals. The glue
    functions look their kernels up at call time, so nothing else changes."""

    for name, fn in _ORIG.items():
        setattr(glue, name, fn)
    qmm._group_sums = _ORIG_GROUP_SUMS
    if "hc" in SPEC:
        glue._hc_partial = _Launch(_hc_partial2, PDL=PDL, **_pdl_kw())
    elif PDL:
        glue._hc_partial = _Launch(_p_hc_partial, launch_pdl=True)
    if PDL:
        glue._hc_finish = _Launch(_p_hc_finish, launch_pdl=True)
    if PDL:
        for name, fn in _PDL_WRAPPERS.items():
            setattr(glue, name, _Launch(fn, launch_pdl=True))
        qmm._group_sums = _Launch(_p_group_sums, launch_pdl=True)


# -- EXL3 routed experts (``exl3``) ----------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _ext():
    from tensorfold.cuda.build import load

    here = Path(__file__).parent
    return load(name="tensorfold_glm_exl3_dec_v1", sources=[str(here / "exl3_dec.cpp"), str(here / "exl3_dec.cu")],
                extra_cuda_cflags=["-O3"], verbose=False)


def routed(x: torch.Tensor, pick: torch.Tensor, group, ex, s, y: torch.Tensor, R: int, limit: float) -> bool:
    """``exl3_mm.routed`` for windows of <= 16 rows in three kernels (rot_in, gate/up + its epilogue, down + its
    epilogue), the same bits. False: run v1."""

    if "exl3" not in SPEC or R > MAX_ROWS or group.members.shape[1] > 16:
        return False
    gnt, gw, gsk = exl3_mm.GATEUP_CFG
    dnt, dw, dsk = exl3_mm.DOWN_CFG
    D, NI = ex.dims, ex.width
    ntg, ntd = EXL3_NT
    if gw != 4 or dw != 4 or ntg not in (2, 4, 8) or ntd not in (2, 4, 8) or D % 128 or NI % 128:
        return False
    if D % (16 * gsk * gw) or NI % (16 * dsk * dw):
        return False
    ext = _ext()
    slots, P = s.slots, s.rows * s.slots
    maxu = group.ids.shape[0]
    per = NI // 128 + D // 128
    cnt = _scratch(s, "_v2_cnt", ((ex.count + 1) * per,), torch.int32, x.device)
    if maxu > ex.count + 1:
        return False
    cg, cd = cnt[:maxu * (NI // 128)], cnt[(ex.count + 1) * (NI // 128):]
    ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, s.xg, s.xu, R, D, slots, PDL)
    ext.gateup(s.xg, s.xu, ex.gt, ex.ut, group.ids, group.count, group.members, s.z, ex.svh_g, ex.svh_u, ex.suh_d,
               s.xd, cg, D, NI, P, gsk, slots, ntg, float(limit), PDL)
    ext.down(s.xd, ex.dt, group.ids, group.count, group.members, s.z, ex.svh_d, y, cd, NI, D, P, dsk, slots, ntd,
             PDL)
    return True


configure()
