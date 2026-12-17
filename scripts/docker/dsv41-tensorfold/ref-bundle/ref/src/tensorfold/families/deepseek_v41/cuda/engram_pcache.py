# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Engram's projected-row cache (``TF_DSV41_ENGRAM_PCACHE=<rows a layer>``, 0 = off; with the gate only).

What it saves. An Engram layer's ``wkv`` (EXL3 5-bit, K = 24 heads x 256 = 6,144 -> N = 5 x 5,120 = 25,600,
replicated on every rank: 98 MB of trellis) reads its whole matrix for any row count: ~0.45 ms a layer a window at
~220 GB/s (G9: grid 200, 0.82 ms over layers 1 and 14). Its input row is the 24 table rows a token's n-grams hash to
(orders 2-4 x 8 heads, every rank's heads gathered), so a token's ``kv`` row is a function of the layer's 24 row ids
alone (static table, static weights). Upstream's linear is row-invariant (a row's bits never depend on the other rows
of the launch), so a ``kv`` row computed once is the bits every later window would compute for the same ids.

The matmul's cost does not shrink with fewer rows, so only a window whose rows *all* hit saves it. The host decides
per layer at ``Gate.arm`` (after the arm's stream sync: no window is running) and writes a plan into pinned memory:

    plan int32 [1 + R]: [0] skip (1: every row of the window hit); [1 + i] the slot row i reads (skip; padded rows read
    row 0's) or writes (a miss's first occurrence), else -1

In the forward (eager or captured, the same nodes either way): one H2D copy of the plan, ``rot_in`` + the EXL3 linear
with the plan's first word as its device-side skip (``Exl3Linear(skip=)``: the launch returns at once when nonzero),
then ``_apply``: skip -> kv[i] = P[slot i]; else P[slot i] = kv[i] for the misses. A graph captured once serves every
round. Keys: the layer's 24 row ids (bytes), the LRU on the host, slots in a device store [cap, N] bf16 (51 KB a row).
A window whose rows failed to arrive (a read error, a gate timeout) forgets the keys it inserted (``forget``).

Expected effect (CPU replays of real token streams through the hasher, ``tests/test_dsv41_engram_pcache.py`` docs):
rows hit 5-20% on fresh prose / code at 1K-16K rows, 36% on the kit's greedy replies; whole windows of 2-4 rows hit
3-11%: ~0.05-0.1 ms a window on fresh text, up to ~0.9 ms on repetitive output. Off by default.
"""

from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np
import torch

KNOB = "TF_DSV41_ENGRAM_PCACHE"
BLOCK = 2048                    # columns a program of ``_apply``


def rows_knob() -> int:
    raw = os.environ.get(KNOB, "").strip()
    return int(raw) if raw else 0


class Lru:
    """One layer's keys -> store slots (host side, the main thread's alone)."""

    def __init__(self, cap: int) -> None:
        self.cap = int(cap)
        self.where: OrderedDict[bytes, int] = OrderedDict()
        self.free = list(range(self.cap - 1, -1, -1))

    def plan(self, keys: list, out: np.ndarray) -> list:
        """Fill ``out`` int32 [1 + R] for ``keys`` (the window's rows, len <= R); returns the keys inserted."""

        n = len(keys)
        if not 0 < n < out.size or 2 * (out.size - 1) > self.cap:
            raise ValueError(f"Engram pcache: {n} rows for a plan of {out.size - 1} (cap {self.cap})")
        w = self.where
        slots = [w.get(k) for k in keys]
        out[:] = -1
        for k, s in zip(keys, slots):
            if s is not None:
                w.move_to_end(k)                # hits first: an eviction below never takes this window's rows
        if all(s is not None for s in slots):
            out[0] = 1
            out[1:1 + n] = slots
            out[1 + n:] = slots[0]              # padded rows (a graph over more rows): finite, discarded
            return []
        out[0] = 0
        new = []
        for i, (k, s) in enumerate(zip(keys, slots)):
            if s is None and k not in w:        # a repeated miss: its first occurrence writes
                slot = self.free.pop() if self.free else w.popitem(last=False)[1]
                w[k] = slot
                out[1 + i] = slot
                new.append(k)
        return new

    def forget(self, keys) -> None:
        for k in keys:
            s = self.where.pop(k, None)
            if s is not None:
                self.free.append(s)


def _triton_apply():
    import triton
    import triton.language as tl

    @triton.jit
    def _apply(KV, kv_stride, P, p_stride, PLAN, N, BLOCK: tl.constexpr):
        """Program (r, c): skip -> KV[r] = P[slot r]; else slot r >= 0 -> P[slot r] = KV[r] (int16 words: bits)."""

        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < N
        skip = tl.load(PLAN)
        s = tl.load(PLAN + 1 + r).to(tl.int64)
        if skip != 0:
            tl.store(KV + r * kv_stride + c, tl.load(P + s * p_stride + c, mask=m), mask=m)
        elif s >= 0:
            tl.store(P + s * p_stride + c, tl.load(KV + r * kv_stride + c, mask=m), mask=m)

    return _apply


_APPLY = None


def apply(kv: torch.Tensor, store: torch.Tensor, plan: torch.Tensor, m: int) -> None:
    """The plan's copies between ``kv`` [m, N] and ``store`` [cap, N] (plan on kv's device)."""

    global _APPLY
    if kv.is_cuda:
        import triton

        if _APPLY is None:
            _APPLY = _triton_apply()
        n = kv.shape[1]
        a, p = kv.view(torch.int16), store.view(torch.int16)
        _APPLY[(m, triton.cdiv(n, BLOCK))](a, a.stride(0), p, p.stride(0), plan, n, BLOCK=BLOCK, num_warps=4)
        return
    pl = plan.tolist()
    for r in range(m):
        s = pl[1 + r]
        if pl[0]:
            kv[r].copy_(store[s])
        elif s >= 0:
            store[s].copy_(kv[r])


def _exl3(wkv):
    """The upstream ``Exl3Linear`` the decode path runs for ``wkv`` (``linear.Exl3``, maybe in a ``FastLinear``), or
    None when that path is something else (x3dn, the CPU twin): those have no skip word."""

    from . import dense as D
    from . import linear as LN

    inner = getattr(wkv, "inner", wkv)
    if not isinstance(inner, LN.Exl3) or D.wanted(inner.lin):
        return None
    return inner.lin


class PCache:
    """A rank's projected rows of its Engram layers (``pos`` order: the gate's). ``lins``: {layer: callable
    ``lin(x, out=, skip=)``} (upstream ``Exl3Linear``; tests pass fakes)."""

    def __init__(self, layers, lins: dict, n: int, rows: int, cap: int, device) -> None:
        self.layers = list(layers)
        self.lins = lins
        self.n, self.rows = int(n), int(rows)
        self.cap = max(int(cap), 2 * self.rows)
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        self.store = {L: torch.zeros((self.cap, self.n), dtype=torch.bfloat16, device=self.device)
                      for L in self.layers}
        self.host = torch.full((len(self.layers), 1 + self.rows), -1, dtype=torch.int32, pin_memory=cuda)
        self.host[:, 0] = 0
        self.host_np = self.host.numpy()
        self.dev = self.host.to(self.device) if cuda else self.host
        self.lru = {L: Lru(self.cap) for L in self.layers}
        self.stats = {"windows": 0, "skipped": 0, "rows": 0, "hits": 0, "forgotten": 0}

    def plan(self, keys: dict) -> dict:
        """{layer: [row keys]} of the armed window -> the plans in pinned memory; {layer: keys inserted}."""

        new = {}
        for k, L in enumerate(self.layers):
            ks = keys[L]
            self.stats["hits"] += sum(1 for x in ks if x in self.lru[L].where)
            new[L] = self.lru[L].plan(ks, self.host_np[k])
            self.stats["windows"] += 1
            self.stats["skipped"] += int(self.host_np[k, 0])
            self.stats["rows"] += len(ks)
        return new

    def forget(self, new: dict) -> None:
        for L, ks in new.items():
            self.lru[L].forget(ks)
            self.stats["forgotten"] += len(ks)

    def project(self, k: int, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Layer ``pos`` k's ``kv`` [m, N] of the gathered rows ``x`` [m, K] through the plan."""

        L = self.layers[k]
        m = x.shape[0]
        if not 0 < m <= self.rows:
            raise ValueError(f"Engram pcache: {m} rows (plans hold {self.rows})")
        plan = self.dev[k]
        if plan.data_ptr() != self.host[k].data_ptr():
            plan.copy_(self.host[k], non_blocking=True)        # a graph node: the plan of the replay's round
        out = torch.empty((m, self.n), dtype=dtype, device=x.device)
        self.lins[L](x.contiguous(), out=out, skip=plan[:1])
        apply(out, self.store[L], plan, m)
        return out

    def describe(self) -> str:
        s = self.stats
        return (f"Engram pcache: {s['skipped']} / {s['windows']} layer windows skipped, rows {s['hits']} / {s['rows']} "
                f"hit, {s['forgotten']} forgotten, {self.cap} rows a layer")


def make(fw, layers, rows: int) -> PCache | None:
    """The cache when ``TF_DSV41_ENGRAM_PCACHE`` > 0 and every Engram layer's decode ``wkv`` is upstream's EXL3 linear
    with at most 128 rows a window (one launch); else None (saying why when asked for)."""

    cap = rows_knob()
    if cap <= 0:
        return None
    why = None
    lins = {}
    from . import numerics as N

    by = {blk.index: blk for blk in fw.blocks if blk.engram is not None}
    for L in layers:
        lin = _exl3(by[L].engram[0])
        if lin is None:
            why = f"layer {L}'s wkv is not upstream's EXL3 linear on this path (x3dn / CPU twin)"
            break
        lins[L] = lin
    if why is None and not 0 < rows <= 128:
        why = f"{rows} gate rows (one launch holds 128)"
    if why is None and N.ACT is not torch.bfloat16:
        why = "not bf16 numerics"
    if why is not None:
        print(f"[tensorfold] dsv41 Engram pcache off: {why}", file=sys.stderr, flush=True)
        return None
    n = {lin.n for lin in lins.values()}
    if len(n) != 1:
        print("[tensorfold] dsv41 Engram pcache off: layers of different widths", file=sys.stderr, flush=True)
        return None
    return PCache(layers, lins, n.pop(), rows, cap, fw.device)


__all__ = ["KNOB", "Lru", "PCache", "apply", "make", "rows_knob"]
