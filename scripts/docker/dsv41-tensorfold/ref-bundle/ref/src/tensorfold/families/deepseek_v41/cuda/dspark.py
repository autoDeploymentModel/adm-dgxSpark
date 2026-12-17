# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""DSpark (checkpoint ``mtp.0-2``) for DeepSeek-V4.1-Flash on sm_121: the glue of the 3 draft blocks, the Markov
head, the confidence head and keyed draft noise. Verification is exact whatever this module drafts (``accept`` below).

A drafting pass for a slot whose pending token sits at position P (vLLM ``nvidia/dspark.py``, ``spec_decode/dspark``;
engine/reference/model.py: DSpark):

1. taps: ``mhc.boundary(..., tap=taps[:, i * D:(i + 1) * D])`` at the boundaries entering layers 37, 38, 39 (the
   streams' mean); ``main_x = bf16(rms_norm(main_proj(taps), main_norm))`` (EXL3 linear + ``rms_norm``) for the
   committed rows of the verify;
2. context rows: each block b stores ``rope(kv_norm(wkv_b(main_x)))`` of the committed positions into its own ring
   (``csa2.compress.kv_store`` ratio 0, ``ring`` rows): the ring then holds positions P - 128 .. P - 1;
3. the block input: ``block_ids`` = [anchor, noise x (N - 1)] at positions P .. P + N - 1, embedded and copied to 4
   streams; the 3 blocks run like backbone blocks (``mhc``, attention, the 128-expert top-3 MoE), their attention
   through ``csa2.attn.attention(q, comp=ring, tokens, counts, swa=ring, lo, pos, ..., hi=hi)`` with
   ``attention_meta``: every draft row sees the 128 context rows (as the compressed list, ring slots in position
   order) plus all N block rows (the SWA chunk with lo = P, hi = P + N - 1): vLLM's non-causal DSpark window
   (``max(P - 128, 0) .. P + N - 1``, 128 + N keys; the plain ``hi`` window would see only 128 - N context rows);
4. the head: ``mhc.final`` (hidden = collapse with the last pre-mix, in scratch.c; normed), ``head`` (vocabulary
   halves), ``candidates`` (a rank's best K by (value desc, id asc)), gathered across ranks, then ``chain``.

Interface:

    block_ids(anchor int32 [S], noise, n) -> ids int32 [S, n]; positions(P int32 [S], n) -> int32 [S, n]
    attention_meta(P: int, n: int, ring: int, device) -> (tokens int32 [n, 128], counts int32 [n], lo int32 [n],
        hi int32 [n])                         the csa2.attn arguments of one slot's draft rows (ring slots)
    candidates(logits fp32 [M, V_rank], k, id0) -> (ids int32 [M, k], values fp32 [M, k])
    chain(cand int32 [S, N, C], cval fp32 [S, N, C] (overwritten with the draft logits z),
          w1 bf16 [V, 256], w2 bf16 [V, 256], anchor int32 [S],
          ipar int64 [S, 4] (seed, POS0 = P + 1, top_k, sampled), fpar fp32 [S, 3] (T, top_p, min_p),
          hid bf16 [S, N, D] | None, cw fp32 [D + 256] | None, draft int32 [S, N], conf fp32 [S, N] | None)
    sampling_params(sampling, P) -> (ipar row, fpar row)       from ``exact_sampling.Sampling`` (None = greedy)

The chain kernel:

Math (vLLM ``v1/worker/gpu/spec_decode/dspark/speculator.py: _sample_sequential_topk`` and
``model_executor/models/qwen3_dspark.py: DSparkMarkovHead / DSparkConfidenceHead``, Apache-2.0, math only;
``engine/reference/model.py: DSpark.draft``): for draft positions i = 0 .. N - 1 (row i predicts the token after
position P + i; prev_0 = the anchor):

    me_i      = markov_w1[prev_i]                                       (bf16 [256])
    z_i[c]    = base_i[c] + markov_w2[c] . me_i                         over the row's candidates c only
    token_i   = keyed choice over z_i (below);   prev_{i+1} = token_i
    conf_i    = sigmoid(w_conf . [h_i ; me_i])                          (h_i: the block's pre-norm head hidden)

Candidates: the base logits' best K a rank (``candidates``), gathered (WORLD x K entries): the bias on candidates only
(vLLM's ``dspark_draft_topk``; ARCH-LEVERAGE 5.2) instead of 5 sequential 66 MB GEMVs.

Keyed draft noise (ENGINE-PLAN 7, GLM DFlash2's rule): token_i follows ``exact_sampling.choose`` on the candidates
with the request's seed at the absolute position of the drafted token (POS0 + i): order by (value desc, id asc),
top_k, temperature, top_p, min_p, then argmax of z / T - log(-log(u(seed, position, id))). When the draft's
distribution equals the target's, the draft IS the target's keyed sample, so acceptance at T > 0 tracks greedy's.
Greedy (T = 0): the first of the order. The float64 log / exp here are libdevice's, not glibc's (the host's), and the
candidate set is the drafter's: drafts only change speed, never a reply (verification is exact, ``accept``).

Exact verification (drafted == serial):

Serial decoding at position p: the target's logits row for the context t_0 .. t_{p-1} gives the token
t_p = choose(row, seed, p) (``exact_sampling.choose_rows``: keyed Gumbel over (seed, position, id); greedy = the first
of (value desc, id asc)). A round with pending token t_P (at position P) and drafts d_1 .. d_k verifies the window
w = [t_P, d_1, .., d_k] in one forward at positions P .. P + k:

1. row i of the window is computed from the context t_0 .. t_P, d_1 .. d_i only (causal attention, and every kernel
   row-invariant: a row's bits do not depend on the window's other rows or their count: csa2, mhc, engram, router,
   experts, the EXL3 linears). So whenever d_1 .. d_i equal the serial tokens t_{P+1} .. t_{P+i}, row i IS the serial
   step at position P + i, bit for bit;
2. its choice c_i = choose(row_i, seed, P + i + 1) is then the serial token t_{P+i+1};
3. ``accept`` keeps d_{i+1} only while d_{i+1} == c_i, and emits c_0 .. c_a (a = the drafts kept): by induction on i
   every emitted token is the serial token at its position, and every later row (after the first mismatch) is
   discarded, whatever it computed.

Nothing about the drafts enters the emitted tokens: not the drafter's numerics, its candidates, its noise, its depth
or its acceptance. So DSpark's draft side (``chain``) is free to approximate (candidate-only Markov bias, libdevice
log); the keyed draft noise (the same uniform at the same position as the target's choice) only raises acceptance.
The Engram rows of rejected drafts are read and discarded (rows are keyed by token ids, never by state), and the
DSpark context rings are refreshed from the committed rows' taps only.

Staged and tested in the development tree (unpublished) (engine/kernels/dspark); tests/dsv41_kref.py has the torch reference of the chain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

RANK = 256
KP = 128          # candidate slots a position (WORLD x K <= 128)
CH = 16           # candidates a compare chunk
RB = 32           # Markov rank columns a step of the bias
WARPS = 4         # 8 warps cap ptxas at 128 registers and spill with the confidence head


@triton.jit
def _mix(x):
    x = x ^ (x >> 30)
    x = x * 0xBF58476D1CE4E5B9
    x = x ^ (x >> 27)
    x = x * 0x94D049BB133111EB
    return x ^ (x >> 31)


@triton.jit
def keyed_uniform(seed, pos, ids):
    """``exact_sampling.uniform``: splitmix64 of (seed, position, id) -> (0, 1) float64."""

    x = _mix(seed.to(tl.int64).to(tl.uint64, bitcast=True) + 0x9E3779B97F4A7C15)
    x = _mix(x ^ (pos.to(tl.int64).to(tl.uint64, bitcast=True) * 0xD1B54A32D192ED03))
    x = _mix(x ^ ids.to(tl.int64).to(tl.uint64, bitcast=True))
    return (x >> 11).to(tl.float64) * 1.1102230246251565e-16 + 5.551115123125783e-17


@triton.jit
def _chain(CAND, CVAL, c_stride, n_cand, W1, W2, HID, CW, ANCHOR, IPAR, FPAR, DRAFT, CONF, SCR, D: tl.constexpr,
           N: tl.constexpr, KP: tl.constexpr, CH: tl.constexpr, R: tl.constexpr, RB: tl.constexpr, HB: tl.constexpr,
           HAS_CONF: tl.constexpr):
    """Program s (a slot). CAND int32 / CVAL fp32 [S, N, c_stride] the candidates (n_cand used, id -1 = none; CVAL is
    overwritten with the biased draft logits z), IPAR int64 [S, 4] (seed, POS0, top_k (0 = all), sampled 0 / 1),
    FPAR fp32 [S, 3] (temperature, top_p, min_p), HID bf16 [S, N, D], CW fp32 [D + R], SCR fp64 [S, 2, KP] (ranks
    and weights, the program's own) -> DRAFT int32 [S, N], CONF fp32 [S, N]."""

    s = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, KP)
    ok = j < n_cand
    col0 = tl.arange(0, 16)[None, :] == 0
    seed = tl.load(IPAR + s * 4 + 0)
    pos0 = tl.load(IPAR + s * 4 + 1)
    topk = tl.load(IPAR + s * 4 + 2)
    sampled = tl.load(IPAR + s * 4 + 3)
    temp = tl.maximum(tl.load(FPAR + s * 3 + 0).to(tl.float64), 1e-6)
    top_p = tl.load(FPAR + s * 3 + 1).to(tl.float64)
    min_p = tl.load(FPAR + s * 3 + 2).to(tl.float64)
    kk = tl.where(topk > 0, topk, n_cand)
    prev = tl.load(ANCHOR + s).to(tl.int64)
    scr = SCR + s * (2 * KP)
    for i in range(N):
        row = (s * N + i) * c_stride
        ids = tl.load(CAND + row + j, mask=ok, other=-1)
        live = ok & (ids >= 0)
        base = tl.load(CVAL + row + j, mask=live, other=float("-inf"))
        # the Markov bias of every candidate: markov_w2[ids] . markov_w1[prev] (bf16 products, fp32 sums)
        acc = tl.zeros((KP, 16), tl.float32)
        for r0 in range(0, R, RB):
            cols = r0 + tl.arange(0, RB)
            w2 = tl.load(W2 + tl.where(live, ids, 0).to(tl.int64)[:, None] * R + cols[None, :],
                         mask=live[:, None] & (cols[None, :] < R), other=0.0)                    # [KP, RB] bf16
            me = tl.load(W1 + prev * R + cols, mask=cols < R, other=0.0)
            acc = tl.dot(w2, tl.where(col0, me[:, None], 0.0).to(tl.bfloat16), acc)
        z = tl.where(live, base + tl.sum(tl.where(col0, acc, 0.0), 1), float("-inf"))
        tl.store(CVAL + row + j, z, mask=ok)
        tl.debug_barrier()
        # the order (z desc, id asc) as ranks
        rank = tl.zeros((KP,), tl.int32)
        for c0 in range(0, KP, CH):
            jc = c0 + tl.arange(0, CH)
            okc = jc < n_cand
            idc = tl.load(CAND + row + jc, mask=okc, other=-1)
            zc = tl.load(CVAL + row + jc, mask=okc, other=float("-inf"))
            before = (zc[None, :] > z[:, None]) | ((zc[None, :] == z[:, None]) & (idc[None, :] < ids[:, None]))
            rank += tl.sum((before & (idc >= 0)[None, :]).to(tl.int32), 1)
        rank = tl.where(live, rank, KP + 1)
        tok = tl.sum(tl.where(rank == 0, ids, 0))
        if sampled != 0:
            keep = rank < kk
            sc = z.to(tl.float64) / temp
            top = tl.max(tl.where(keep, sc, float("-inf")))
            mkeep = sc >= tl.where(min_p > 0.0, top + tl.log(tl.maximum(min_p, 1e-300)), float("-inf"))
            if (top_p > 0.0) & (top_p < 1.0):            # over the top_k set, before min_p (``choose``'s order)
                e = tl.where(keep, tl.exp(sc - top), 0.0)
                tot = tl.sum(e)
                tl.store(scr + j, rank.to(tl.float64))
                tl.store(scr + KP + j, e)
                tl.debug_barrier()
                cx = tl.zeros((KP,), tl.float64)          # the mass strictly before each candidate in the order
                for c0 in range(0, KP, CH):
                    jc = c0 + tl.arange(0, CH)
                    rc = tl.load(scr + jc)
                    ec = tl.load(scr + KP + jc)
                    cx += tl.sum(tl.where(rc[None, :] < rank.to(tl.float64)[:, None], ec[None, :], 0.0), 1)
                tl.debug_barrier()
                keep = keep & ((rank == 0) | (cx / tot < top_p))
            keep = keep & mkeep
            u = keyed_uniform(seed, pos0 + i, ids)
            score = tl.where(keep, sc - tl.log(-tl.log(u)), float("-inf"))
            best = tl.max(score)
            rmin = tl.min(tl.where(score == best, rank, KP + 1))
            tok = tl.sum(tl.where(rank == rmin, ids, 0))
        tl.store(DRAFT + s * N + i, tok)
        if HAS_CONF:
            cacc = 0.0
            for r0 in range(0, R, RB):
                cols = r0 + tl.arange(0, RB)
                cacc += tl.sum(tl.load(W1 + prev * R + cols, mask=cols < R, other=0.0).to(tl.float32) *
                               tl.load(CW + D + cols, mask=cols < R, other=0.0))
            for t in range(D // HB):
                d = t * HB + tl.arange(0, HB)
                cacc += tl.sum(tl.load(HID + (s * N + i) * D + d).to(tl.float32) * tl.load(CW + d))
            tl.store(CONF + s * N + i, 1.0 / (1.0 + tl.exp(-cacc)))
        prev = tok.to(tl.int64)


BLOCK = 5
NOISE = 128799
WINDOW = 128


def block_ids(anchor: torch.Tensor, noise: int = NOISE, n: int = BLOCK) -> torch.Tensor:
    ids = torch.full((anchor.shape[0], n), noise, dtype=torch.int32, device=anchor.device)
    ids[:, 0] = anchor
    return ids


def positions(p: torch.Tensor, n: int = BLOCK) -> torch.Tensor:
    return (p.to(torch.int32)[:, None] + torch.arange(n, dtype=torch.int32, device=p.device)[None, :]).contiguous()


def attention_meta(p: int, n: int, ring: int, device="cpu", window: int = WINDOW):
    """One slot's draft rows at P .. P + n - 1: the context positions max(P - window, 0) .. P - 1 as the
    "compressed" list (ring slots, ascending positions), the block itself as the SWA window [P, P + n - 1]."""

    if ring < window + n or ring & (ring - 1):
        raise ValueError("dspark: the ring is a power of two holding the window and the block")
    a = max(p - window, 0)
    ctx = torch.arange(a, p, dtype=torch.int64) % ring
    tokens = torch.full((n, window), -1, dtype=torch.int32)
    tokens[:, :ctx.numel()] = ctx.to(torch.int32)
    counts = torch.full((n,), ctx.numel(), dtype=torch.int32)
    lo = torch.full((n,), p, dtype=torch.int32)
    hi = torch.full((n,), p + n - 1, dtype=torch.int32)
    return tokens.to(device), counts.to(device), lo.to(device), hi.to(device)


def candidates(logits: torch.Tensor, k: int, id0: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A rank's best ``k`` of each row by (value desc, id asc): unique keys (``csa2.index.sort_keys``), so the set
    does not depend on the top-k implementation."""

    from .csa2 import index

    keys = index.sort_keys(logits.float().contiguous())
    top = torch.topk(keys, k, dim=1).values
    col = (0x7FFFFFFF - (top & 0xFFFFFFFF)).to(torch.int64)
    vals = torch.gather(logits.float(), 1, col)
    return (col + id0).to(torch.int32), vals


def sampling_params(sampling, p: int) -> tuple[list[int], list[float]]:
    """(seed, POS0, top_k, sampled), (T, top_p, min_p) for a slot whose pending token is at position ``p``: the
    first draft is the token at p + 1, keyed at that position like the target's choice for it."""

    if sampling is None or float(sampling.temperature) <= 0.0:
        return [0, p + 1, 0, 0], [1.0, 1.0, 0.0]
    return ([int(sampling.seed) & ((1 << 63) - 1), p + 1, int(sampling.top_k), 1],
            [float(sampling.temperature), float(sampling.top_p), float(sampling.min_p)])


def chain(cand: torch.Tensor, cval: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, anchor: torch.Tensor,
          ipar: torch.Tensor, fpar: torch.Tensor, draft: torch.Tensor, *, hid: torch.Tensor | None = None,
          cw: torch.Tensor | None = None, conf: torch.Tensor | None = None,
          scr: torch.Tensor | None = None) -> torch.Tensor:
    """``cval`` is overwritten with the biased draft logits; ``scr`` fp64 [S, 2, 128] (allocated once for graphs)."""

    S, N, C = cand.shape
    rank = w1.shape[1]
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("dspark.chain: the Markov head's tables are bf16")
    if C > KP or not cand.is_contiguous() or not cval.is_contiguous() or rank & (rank - 1) or w2.shape[1] != rank:
        raise ValueError("dspark.chain: at most 128 contiguous candidates a position, a power-of-two Markov rank")
    has_conf = conf is not None
    d = hid.shape[2] if has_conf else 1024
    if has_conf and (cw.shape[0] != d + rank or not hid.is_contiguous() or d % 64):
        raise ValueError("dspark.chain: hid [S, N, D] contiguous, cw [D + rank]")
    if scr is None:
        scr = torch.empty((S, 2, KP), dtype=torch.float64, device=cand.device)
    if S:
        _chain[(S,)](cand, cval, cand.stride(1), C, w1, w2, hid if has_conf else cval, cw if has_conf else cval,
                       anchor, ipar, fpar, draft, conf if has_conf else cval, scr, D=d, N=N, KP=KP, CH=CH,
                       R=rank, RB=max(16, min(RB, rank)), HB=math.gcd(d, 1024), HAS_CONF=has_conf, num_warps=WARPS)
    return draft

def accept(window: Sequence[int], chosen: Sequence[int]) -> tuple[int, list[int]]:
    """window = [pending, d_1 .. d_k], chosen = the target's keyed choice after each window row (k + 1 of them) ->
    (drafts kept a, the a + 1 tokens the round emits)."""

    a = 0
    for d, c in zip(window[1:], chosen):
        if int(d) != int(c):
            break
        a += 1
    return a, [int(c) for c in chosen[:a + 1]]


def verify_positions(p: int, k: int) -> list[int]:
    """The keyed positions of a window's choices: row i chooses the token at P + i + 1."""

    return [p + 1 + i for i in range(k + 1)]


__all__ = ["accept", "attention_meta", "block_ids", "candidates", "chain", "positions", "sampling_params",
           "verify_positions"]
