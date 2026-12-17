# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Shadow slots: the scratch state of tree verification's sibling branches (``tree.py``, TF_DSV41_TREE).

A round that verifies a tree branching at the first draft position runs each extra branch as its own segment of the
verify window: [pending, sibling, its chain ...] at the slot's positions, on a **shadow slot** (a forward slot no
request owns). Every row then attends to its own ancestors only (the shadow holds the slot's committed context and
its branch's rows; siblings live in different slots and never see each other), and no kernel changes: a branch is a
chain window, which every kernel already computes row-invariantly. The pending row is computed twice (once a
branch, the same bits: the same token, position and state), which costs a row of dense / attention work but no
expert reads (the same routing).

- ``extend(slots)`` (``DecodeForward.bind``): ``per`` shadows a request slot, as pool slots of their own (a page
  table row each, stacked like every slot's by ``rowmode.stack``) and 2 private pool pages a shadow (a window's
  rows span at most 2 pages: 16 rows, 256-token pages), taken once (deterministic: both ranks, same calls).
- ``fork(slot, j, start, rows)``: shadow j of ``slot`` becomes the slot's committed state: the SWA rings of every
  layer and the ratio-2 carries copied (one ``_foreach_copy_``), the position and the Engram lookback; its page
  table is the slot's (the committed compressed rows and index keys, read only) except the 1-2 pages the branch's
  positions [start, start + rows) fall in, which map to the shadow's private pages holding a copy of the slot's.
  So a branch's writes (rings, compressed rows, index keys) land only in shadow state;
- ``promote(slot, j, start, acc)``: the branch won (its first ``acc`` drafts kept): its rings and private pages back
  into the slot (its writes past ``start + acc`` lie past the committed position: overwritten before any read, as
  any rejected draft's), and its pending rows (ratio-2 projections, DSpark taps) become the slot's for the commit.

Nothing of a losing branch reaches the slot: the slot's own window wrote the slot's state (the main chain), the
shadows wrote theirs. Snapshots, sessions and the pool's accounting never see shadow slots (no request maps them).
"""

from __future__ import annotations

import torch

PRIVATE = 2                     # private pages a shadow (a window's rows span at most 2 pages)


def store_tensors(store) -> list:
    """A row store's tensors (``csa2.stores``: Records' values and scales, Keys / Floats data)."""

    if hasattr(store, "values"):
        return [store.values, store.scales]
    return [store.data]


def copy_all(dst: list, src: list) -> None:
    """dst[i].copy_(src[i]) for every pair, in as few launches as torch allows."""

    if not dst:
        return
    fe = getattr(torch, "_foreach_copy_", None)
    if fe is None:
        for d, s in zip(dst, src):
            d.copy_(s)
        return
    groups: dict = {}
    for d, s in zip(dst, src):
        g = groups.setdefault((d.device, d.dtype, s.dtype), ([], []))
        g[0].append(d)
        g[1].append(s)
    for d, s in groups.values():
        fe(d, s)


class Shadows:
    """``per`` shadow slots for each request slot of ``fw`` (``slots.SlotsForward``)."""

    def __init__(self, fw, per: int) -> None:
        self.fw, self.per = fw, int(per)
        self.n = 0                              # request slots
        self.pool = None
        self.real: list = []                    # the request slots' pool slots
        self.ps: list = []                      # the shadows' pool slots (slot x per + j - 1)
        self.priv: list[list[int]] = []         # their private pages
        self.mapped: dict[int, list[tuple[int, int]]] = {}     # shadow -> [(logical page, private page)] of its fork
        self._lists: dict = {}

    # -- binding ---------------------------------------------------------------------------------------------------
    def extend(self, slots) -> list:
        """The pool slots to bind: the request slots, then every shadow (made once)."""

        slots = list(slots)
        if not slots or self.per <= 0:
            return slots
        if self.n:
            if len(slots) != self.n:
                raise ValueError(f"tree shadows were made for {self.n} slots, bound again with {len(slots)}")
            return slots + self.ps
        pool = slots[0].pool
        self.pool, self.n, self.real = pool, len(slots), slots
        cap = max(int(s.capacity) for s in slots)
        for _ in range(self.n * self.per):
            sp = pool.new_slot(cap)
            self.ps.append(sp)
            self.priv.append(pool.take(PRIVATE) if pool.device.type != "meta" else [pool.null] * PRIVATE)
        return slots + self.ps

    def sid(self, slot: int, j: int) -> int:
        """The forward slot of shadow ``j`` (1 .. per) of request slot ``slot``."""

        if not 1 <= j <= self.per or not 0 <= slot < self.n:
            raise ValueError(f"no shadow {j} of slot {slot}")
        return self.n + slot * self.per + j - 1

    def _pair(self, a: int, b: int, carries: bool) -> tuple[list, list]:
        """(dst, src) tensor lists copying forward slot ``b``'s rings (and carries) into slot ``a``'s, made once."""

        key = (a, b, carries)
        got = self._lists.get(key)
        if got is None:
            sa, sb = self.fw.slots[a], self.fw.slots[b]
            dst, src = [], []
            for L in sorted(sb.swa):
                dst += store_tensors(sa.swa[L])
                src += store_tensors(sb.swa[L])
            if carries:
                for L in sorted(sb.carry):
                    dst.append(sa.carry[L])
                    src.append(sb.carry[L])
            got = self._lists[key] = (dst, src)
        return got

    def _pages(self, src: int, dst: int) -> tuple[list, list]:
        pool = self.pool
        d, s = [], []
        for f in pool.fams:
            per = f.page_rows(pool.page)
            t = pool.phys[f.name]
            d.append(t[dst * per:(dst + 1) * per])
            s.append(t[src * per:(src + 1) * per])
        return d, s

    def forget(self) -> None:
        """Drop the cached view lists (a re-stack moved the rings)."""

        self._lists.clear()

    # -- a round ---------------------------------------------------------------------------------------------------
    def fork(self, slot: int, j: int, start: int, rows: int) -> int:
        """Shadow j of ``slot`` := the slot's committed state, its private pages under positions [start, start +
        rows); -> the shadow's forward slot."""

        fw, sid = self.fw, self.sid(slot, j)
        k = sid - self.n
        real, sh = fw.slots[slot], fw.slots[sid]
        if real.pos != start:
            raise RuntimeError(f"slot {slot}: a branch at {start}, the slot is at {real.pos}")
        dst, src = self._pair(sid, slot, True)
        dst, src = list(dst), list(src)
        sp, sh_ps = self.real[slot], self.ps[k]
        page = self.pool.page
        lo, hi = start // page, (start + max(1, rows) - 1) // page
        mapped = []
        for t, idx in enumerate(range(lo, hi + 1)):
            pr = self.priv[k][t]
            if idx < len(sp.pages):
                d, s = self._pages(sp.pages[idx], pr)
                dst += d
                src += s
            mapped.append((idx, pr))
        copy_all(dst, src)
        if sh_ps.table is not None and sp.table is not None:
            m = min(sh_ps.table.numel(), sp.table.numel())
            sh_ps.table[:m].copy_(sp.table[:m])
            for idx, pr in mapped:
                if idx < sh_ps.table.numel():
                    sh_ps.table[idx] = pr
        self.mapped[sid] = mapped
        sh.pos, sh.tail, sh.taps, sh.pending = real.pos, list(real.tail), {}, None
        return sid

    def promote(self, slot: int, j: int, start: int, acc: int) -> None:
        """Shadow j's branch won with ``acc`` drafts kept: its state and pending rows become the slot's."""

        fw, sid = self.fw, self.sid(slot, j)
        real, sh = fw.slots[slot], fw.slots[sid]
        if sh.pending is None or sh.pending.start != start:
            raise RuntimeError(f"slot {slot}: shadow {j} holds no window at {start}")
        dst, src = self._pair(slot, sid, False)
        dst, src = list(dst), list(src)
        sp = self.real[slot]
        page = self.pool.page
        for idx, pr in self.mapped.get(sid, []):
            if idx * page <= start + acc and idx < len(sp.pages):
                d, s = self._pages(pr, sp.pages[idx])
                dst += d
                src += s
        copy_all(dst, src)
        real.pending, sh.pending = sh.pending, None


__all__ = ["PRIVATE", "Shadows", "copy_all", "store_tensors"]
