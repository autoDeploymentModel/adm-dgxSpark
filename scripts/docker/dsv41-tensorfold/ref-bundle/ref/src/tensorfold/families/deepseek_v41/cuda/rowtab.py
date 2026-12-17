# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Slot-agnostic verify windows (G8): the per-row metadata tables, the padded row buckets and the padding rule.

A verify forward over any mix of slots runs as **one** sequence of launches over its rows padded to a bucket
(``BUCKETS``: 1-8, 12, 16, 24, 32, 48, 64 rows), so one CUDA graph a (bucket, context bucket) serves every mix
(``rowgraphs.py``). What used to be a per-slot Python scalar or a per-slot tensor is a column of one int64 table
[``NCOL``, rows] on the device, written by one asynchronous copy from a pinned host buffer before each replay:

- ``ids``: the token ids (the embedding's input);
- ``pos``: each row's position (RoPE, the CSA2 kernels' POS in row mode, the indexer's visible range, the SWA
  window, the compressor's group);
- ``rslot``: the slot whose rings / page table / carry a row reads; ``wslot``: the slot a row writes (-1: padding);
- ``prev``: ratio-2 pooling's previous row in [the slots' carries (row s = slot s) | the window's rows (S + r)]:
  the slot's carry for a segment's first row, else the row before;
- ``src``: the row whose Engram rows a row takes (itself; a padding row the last real row's: an in-graph gather,
  so the Engram inputs need only the real rows, staged or through ``engram_gate``).

The SWA rings, ratio-2 carries and page tables of every slot are stacked (``rowmode.py``), so a row's slot id is
an offset into them. **Padding rows** mirror the last real row (its id, position, read slot and previous row: the
same arithmetic, so the same experts: no extra expert reads) and write nothing (``wslot`` -1: the kernels skip
their stores); their logits are cut before the candidates (``rows`` of the plan). The sampling keys and window
boundaries stay on the host (``bounds``): the candidates are merged there.

This module runs no CUDA: tests check the tables, the padding and the bucket choice on the CPU.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64)
SEG_MAX = 16                    # rows a slot's window at most (graphs.MAX_ROWS)
COLS = ("ids", "pos", "rslot", "wslot", "prev", "src")
IDS, POS, RSLOT, WSLOT, PREV, SRC = range(len(COLS))
NCOL = len(COLS)
WARM = {"decode": BUCKETS[:8], "all": BUCKETS, "none": ()}

Mix = Sequence[tuple[int, int, int]]          # (slot, start, rows) of each window, in plan order


def bucket_rows(n: int, buckets: Sequence[int] = BUCKETS) -> int | None:
    """The smallest bucket holding ``n`` rows (None: more rows than the largest)."""

    for b in buckets:
        if b >= n:
            return int(b)
    return None


def row_key(mix: Mix, size: int, limit: int, buckets: Sequence[int] = BUCKETS, seg_max: int = SEG_MAX):
    """``mix`` -> (padded rows, context bucket) or None (not graphable: no window, a slot twice, a window of more
    than ``seg_max`` rows, more rows than the largest bucket, a position past ``limit``). ``size``: the context
    bucket's tokens (``TF_DSV41_GRAPH_BUCKET``)."""

    if not mix or len({int(m[0]) for m in mix}) != len(mix):
        return None
    if any(not 1 <= int(r) <= seg_max for _, _, r in mix):
        return None
    R = bucket_rows(sum(int(r) for _, _, r in mix), buckets)
    last = max(int(s) + int(r) - 1 for _, s, r in mix)
    if R is None or last >= limit:
        return None
    from .graphs import bucket_of

    return R, bucket_of(last, size)


def bounds(mix: Mix) -> list[tuple[int, int]]:
    """Each window's rows [a, b) in the padded run."""

    out, a = [], 0
    for _, _, n in mix:
        out.append((a, a + int(n)))
        a += int(n)
    return out


def plan_rows(mix: Mix, ids: Sequence[int], R: int, carries: int) -> np.ndarray:
    """The table int64 [NCOL, R] of ``mix`` (``ids``: every window's ids in order) padded to ``R`` rows;
    ``carries``: the slots' stacked carry rows (the offset of the window's rows in ratio-2 pooling's buffer)."""

    n = sum(int(m[2]) for m in mix)
    if len(ids) != n:
        raise ValueError(f"{len(ids)} ids for a mix of {n} rows")
    if not 1 <= n <= R:
        raise ValueError(f"{n} rows do not fit a {R}-row bucket")
    t = np.empty((NCOL, R), dtype=np.int64)
    t[IDS, :n] = np.asarray(ids, dtype=np.int64)
    for (slot, start, rows), (a, b) in zip(mix, bounds(mix)):
        if not 0 <= int(slot) < carries:
            raise ValueError(f"slot {slot} past the {carries} stacked slots")
        t[POS, a:b] = np.arange(int(start), int(start) + int(rows))
        t[RSLOT, a:b] = t[WSLOT, a:b] = int(slot)
        t[PREV, a] = int(slot)                            # the slot's carry: position start - 1
        t[PREV, a + 1:b] = carries + np.arange(a, b - 1)  # the row before, in the window's rows
    t[SRC, :n] = np.arange(n)
    if n < R:                                             # padding: the last real row, writing nothing
        t[:, n:] = t[:, n - 1:n]
        t[WSLOT, n:] = -1
    return t


def warm_buckets(warm: str) -> tuple[int, ...]:
    """The boot captures (context bucket 0): ``decode`` 1-8 rows, ``all`` every bucket, ``none`` none."""

    if warm not in WARM:
        raise ValueError(f"TF_DSV41_GRAPH_WARM={warm!r}: expected one of {', '.join(WARM)}")
    return WARM[warm]


class RowTable:
    """The persistent device table [NCOL, rmax] int64 and its pinned host mirror: ``stage`` writes a plan's
    columns and copies the whole table in one non-blocking copy (every graph reads views of the same buffer, so
    the addresses never move). Before the host mirror is written again, the previous copy is waited for (an
    event), so a pending copy never reads a half-written plan."""

    def __init__(self, rmax: int, device) -> None:
        import torch

        self.torch, self.rmax = torch, int(rmax)
        cuda = torch.device(device).type == "cuda"
        self.host = torch.zeros((NCOL, self.rmax), dtype=torch.int64, pin_memory=cuda)
        self.dev = torch.zeros((NCOL, self.rmax), dtype=torch.int64, device=device)
        self.cuda = cuda
        self.event = None

    def stage(self, t: np.ndarray) -> None:
        R = t.shape[1]
        if t.shape[0] != NCOL or R > self.rmax:
            raise ValueError(f"a table [{t.shape[0]}, {R}] for [{NCOL}, {self.rmax}]")
        if self.event is not None:
            self.event.synchronize()
        self.host.numpy()[:, :R] = t
        self.dev.copy_(self.host, non_blocking=self.cuda)
        if self.cuda:
            if self.event is None:
                self.event = self.torch.cuda.Event()
            self.event.record()

    def ids(self, R: int):
        return self.dev[IDS, :R]

    def src(self, R: int):
        return self.dev[SRC, :R]

    def win(self, R: int, cap: int):
        """The ``csa2.backend.RowWin`` of the first ``R`` rows; ``cap``: the context bucket's last position."""

        from .csa2.backend import RowWin

        d = self.dev
        return RowWin(R, d[POS, :R], d[RSLOT, :R], d[WSLOT, :R], d[PREV, :R], int(cap))

    def ptr(self) -> int:
        return self.dev.data_ptr()


__all__ = ["BUCKETS", "COLS", "NCOL", "RowTable", "SEG_MAX", "bounds", "bucket_rows", "plan_rows", "row_key",
           "warm_buckets"]
