# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""CUDA graphs for DeepSeek-V4.1-Flash verify windows (M2; GLM ``spark/graphs.py`` + patches/0050's lazy keys).

A verify forward is replayed from a graph keyed by its **mix** (the (slot, rows) of each window in plan order: a
slot's rings and page table are fixed addresses, so the slot is part of the key) and its **context bucket** (the
indexer scores ``nvis_max`` keys, a host value fixed at capture: a graph serves every window whose longest context
ends inside its bucket of ``TF_DSV41_GRAPH_BUCKET`` tokens, scoring up to the bucket's end; the keys past a row's
own end score -inf and never reach its attention, whose rows are its own: the replay's bits are the eager run's).

- **Warm-up** at boot (both ranks, the same keys in the same order): ``TF_DSV41_GRAPH_WARM`` = ``decode`` (default:
  one slot at widths 1-6, DSpark's windows), ``all`` (also widths 8, 12, 16 and, with ``TF_DSV41_GRAPH_SLOTS`` > 1,
  the mixes of equal widths) or ``none``, within ``TF_DSV41_GRAPH_BUDGET_S`` (15) seconds: the ranks agree after
  each capture whether either is past the budget.
- **Memory**: before a capture the ranks agree that MemAvailable is at least ``TF_DSV41_GRAPH_FLOOR_GIB`` (5.0: the
  4 GiB hard floor + a capture's own growth); below it the cache evicts its least recently replayed quarter and
  lowers its cap to what is left (down to ``MIN_KEEP``, then no more captures; the held ones stay). All graphs
  share one memory pool (outputs are read before the next replay: the logits at once, the pending rows at the next
  commit). Multi-slot mixes are eager by default (``TF_DSV41_GRAPH_SLOTS`` 1): their keys are combinatorial and a
  4-slot round is GPU-bound (~200 ms against ~10 ms of launches).
- **Persistent buffers**: a graph holds the addresses it captured. Every buffer a window reads or writes outside its
  own allocations is allocated once (the slots' rings, page tables and ratio-2 carries are written in place; the
  MoE scratch is one per geometry, sized for the forward's largest run: ``decode.DecodeForward``). If one is ever
  reallocated (a run wider than the scratch), the fingerprint check before each replay drops every graph (G3's
  illegal memory accesses and garbage draft ids: per-layer MoE scratch grown after capture, carries replaced by a
  clone at every commit).
- **First use**: a key met without a graph runs eagerly (its result is the round's), then is captured for the next
  time; widths past 16 rows or more slots than captured mixes stay eager.
- **Cap (LRU)**: at most ``TF_DSV41_GRAPHS_MAX`` (48) held; a capture past the cap first evicts the least recently
  replayed graph. Each graph holds ~15 MiB of driver host memory plus its outputs in the pool, and the context
  bucket is in the key, so long agent sessions walk through new keys: G16's soak held 132 graphs (+1.9 GiB glibc in
  use, +1.4 GiB torch reserved) and parked MemAvailable on the floor. Both ranks meet the same keys in the same
  order, so they evict the same graphs.
- **Fallback**: a capture that fails on either rank (agreed through one int exchange) turns graphs off for the
  rest of the run, both ranks alike; the step's result is the eager run's, so no reply changes.

Inputs a replay reads from static buffers, staged on the host side before each replay (``Static``): the ids, the
windows' positions (``Win.t`` / ``positions``), and the Engram rows: hashing and reads stay on the host, outside the
graphs (``prefetch.py``), and land in the static rows with one copy a layer. The forward builds those through its
hooks ``win_of`` / ``ids_of`` / ``_engram_inputs`` (``decode.DecodeForward`` points them at a ``Static``).

``GraphCache`` (keys, budget, lazy capture, fallback) runs no CUDA: tests run it on the CPU with a fake capture.
Knobs: TF_DSV41_GRAPHS (1; 0 = eager), TF_DSV41_GRAPH_BUDGET_S (15), TF_DSV41_GRAPHS_MAX (48),
TF_DSV41_GRAPH_BUCKET (2048), TF_DSV41_GRAPH_SLOTS (1: the widest mix captured), TF_DSV41_GRAPH_WARM (decode),
TF_DSV41_GRAPH_FLOOR_GIB (5.0), TF_DSV41_GRAPH_BUCKET_GROW (1.25: context buckets past the first 16 end 1.25x further;
1 = equal steps).
"""

from __future__ import annotations

import bisect
import functools
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .csa2.backend import Win
from .phases import PH

WIDTHS = (1, 2, 3, 4, 5, 6, 8, 12, 16)
DECODE_WIDTHS = (1, 2, 3, 4, 5, 6)
MIX_WIDTHS = (6, 1, 4, 2, 3, 5)
WARM = ("decode", "all", "none")
MAX_ROWS = 16
MIN_KEEP = 8                # under the memory floor the cache evicts down to this many, then stops capturing
PAUSE = 64                  # after an eviction under the floor, this many capture attempts are skipped (no cascade)

Key = tuple            # (((slot, rows), ...), bucket)


class Recent:
    """Rounds since the last round with prefill pieces, on this rank (``rounds.Executor.run`` notes every plan; both
    ranks run the same plans, so both count alike). G19: a capture refused for memory within
    ``TF_DSV41_GRAPH_DIP_ROUNDS`` (64) rounds of a prefill evicts nothing: a long prefill's transient comes back when
    it ends (G18's 2,048-row soak walked the cap 48 -> 8 over seven such dips, one eviction each)."""

    def __init__(self, rounds: int | None = None) -> None:
        self.rounds = (int(os.environ.get("TF_DSV41_GRAPH_DIP_ROUNDS", "").strip() or 64) if rounds is None
                       else int(rounds))
        if self.rounds < 0:
            raise ValueError(f"TF_DSV41_GRAPH_DIP_ROUNDS={self.rounds}: expected >= 0")
        self.since = 1 << 30

    def note(self, prefill: bool) -> None:
        self.since = 0 if prefill else min(self.since + 1, 1 << 30)

    def recent(self) -> bool:
        return self.since <= self.rounds


PREFILL = Recent()


def env_settings() -> dict:
    g = lambda k, d: os.environ.get(k, "").strip() or d
    warm = g("TF_DSV41_GRAPH_WARM", "decode").lower()
    if warm not in WARM:
        raise ValueError(f"TF_DSV41_GRAPH_WARM={warm!r}: expected one of {', '.join(WARM)}")
    return {"on": g("TF_DSV41_GRAPHS", "1") != "0", "budget_s": float(g("TF_DSV41_GRAPH_BUDGET_S", "15")),
            "max_graphs": int(g("TF_DSV41_GRAPHS_MAX", "48")), "bucket": int(g("TF_DSV41_GRAPH_BUCKET", "2048")),
            "slots": int(g("TF_DSV41_GRAPH_SLOTS", "1")), "warm": warm,
            "floor_gib": float(g("TF_DSV41_GRAPH_FLOOR_GIB", "5.0"))}


def room_for(floor_gib: float, meminfo=None) -> Callable[[], bool]:
    """``GraphCache.room``: MemAvailable >= ``floor_gib`` (True where /proc/meminfo is missing)."""

    def room() -> bool:
        from tensorfold.families.glm5_next.spark import memsafe

        mi = meminfo() if meminfo is not None else memsafe.read_meminfo()
        avail = mi.get("MemAvailable")
        return avail is None or avail >= floor_gib * 2 ** 30

    return room


def make_key(mix: Sequence[tuple[int, int, int]], bucket: int, limit: int, slots: int = 4) -> Key | None:
    """``mix``: (slot, start, rows) of each window -> the key, or None (not graphable: a window past 16 rows, more
    windows than ``slots``, a slot twice, a context past ``limit``)."""

    if not mix or len(mix) > slots or len({m[0] for m in mix}) != len(mix):
        return None
    if any(not 1 <= r <= MAX_ROWS for _, _, r in mix):
        return None
    last = max(s + r - 1 for _, s, r in mix)
    if last >= limit:
        return None
    return tuple((int(sl), int(r)) for sl, _, r in mix), bucket_of(last, bucket)


LINEAR = 16                 # context buckets 0-15 are ``size`` tokens each; past them each ends GROW x further


def _grow() -> float:
    return float(os.environ.get("TF_DSV41_GRAPH_BUCKET_GROW", "").strip() or "1.25")


@functools.lru_cache(maxsize=64)
def _ends(size: int, grow: float, upto: int) -> tuple[int, ...]:
    """Each bucket's end (exclusive) up to ``upto``: ``size`` steps for ``LINEAR`` buckets, then x ``grow`` rounded
    up to ``size`` (grow <= 1: equal steps throughout)."""

    ends = [size * (b + 1) for b in range(LINEAR)]
    while ends[-1] < upto:
        nxt = -(-int(ends[-1] * grow) // size) * size if grow > 1 else ends[-1] + size
        ends.append(max(nxt, ends[-1] + size))
    return tuple(ends)


def bucket_of(last: int, size: int, grow: float | None = None) -> int:
    """The context bucket of a window whose last position is ``last`` (G16: 2048-token steps to 32K, then 1.25x
    apart, 26 buckets to 300K instead of 147; a graph scores its bucket's keys, those past a row's end masked)."""

    g = _grow() if grow is None else grow
    ends = _ends(size, g, last + 1)
    return bisect.bisect_right(ends, last)


def bucket_end(bucket: int, size: int, limit: int, grow: float | None = None) -> int:
    """The last position a bucket's graphs score keys for."""

    g = _grow() if grow is None else grow
    ends = _ends(size, g, size * (bucket + 1))
    while len(ends) <= bucket:
        ends = _ends(size, g, ends[-1] * 2)
    return min(ends[bucket] - 1, limit - 1)


def warmup_keys(slots: int, max_slots: int = 4, warm: str = "all") -> list[Key]:
    """The boot captures in priority order (bucket 0): slot 0 alone at the decode widths (``warm`` "decode") or at
    every graph width then equal-width mixes of the first ``min(slots, max_slots)`` slots ("all"); "none": none."""

    if warm == "none":
        return []
    keys: list[Key] = [(((0, w),), 0) for w in (DECODE_WIDTHS if warm == "decode" else WIDTHS)]
    n = min(slots, max_slots)
    if n > 1 and warm == "all":
        keys += [(tuple((s, w) for s in range(n)), 0) for w in MIX_WIDTHS]
    return keys


@dataclass
class GraphCache:
    """The keys' graphs and the rules for making them. ``capture(key) -> entry | None`` (None: failed) is given
    by the CUDA side; ``agree(ok) -> bool`` is every rank's verdict (all ok / any past the budget)."""

    capture: Callable[[Key], Any]
    budget_s: float = 15.0
    max_graphs: int = 48
    bucket: int = 2048
    slots: int = 4
    on: bool = True
    agree_all: Callable[[bool], bool] = lambda ok: ok
    agree_any: Callable[[bool], bool] = lambda flag: flag
    clock: Callable[[], float] = time.monotonic
    room: Callable[[], bool] = lambda: True         # memory for one more capture (``room_for``)
    forget: Callable[[Key], None] = lambda key: None    # the CUDA side's own per-key state of an evicted graph
    release: Callable[[], None] = lambda: None          # after an eviction under the floor: the freed pool back to the OS
    pause: int = 0                                      # capture attempts still skipped after that eviction
    prefill_recent: Callable[[], bool] = lambda: False  # G19: a prefill ran lately (``PREFILL.recent``): no eviction
    graphs: dict = field(default_factory=dict)
    full: bool = False                              # a capture was refused for memory: no more captures
    stats: dict = field(default_factory=lambda: {"warm": 0, "lazy": 0, "replays": 0, "eager": 0, "failed": 0,
                                                 "warm_s": 0.0, "full": 0, "dropped": 0,
                                                 "evicted": 0})

    def key(self, mix, limit: int) -> Key | None:
        return make_key(mix, self.bucket, limit, self.slots) if self.on else None

    def get(self, key: Key | None):
        e = self.graphs.pop(key, None) if key is not None else None
        if e is not None:
            self.graphs[key] = e                        # most recently replayed last (the LRU order)
            self.stats["replays"] += 1
        else:
            self.stats["eager"] += 1
        return e

    def wants(self, key: Key | None) -> bool:
        return self.on and not self.full and key is not None and key not in self.graphs and self.max_graphs > 0

    def drop(self) -> None:
        """Every graph forgotten (a persistent buffer moved; both ranks see the same event)."""

        if self.graphs:
            self.stats["dropped"] += len(self.graphs)
            self.graphs.clear()

    def evict(self, n: int) -> None:
        """The ``n`` least recently replayed graphs forgotten (their host and pool memory freed with them)."""

        for key in list(self.graphs)[:max(0, n)]:
            del self.graphs[key]
            self.forget(key)
            self.stats["evicted"] += 1

    def _take(self, key: Key) -> bool:
        if self.pause > 0:                            # G17 soak: one eviction a dip, not 48 -> 8 in 0.4 s (the freed
            self.pause -= 1                           # graphs reach MemAvailable only after the release); both ranks
            return False                              # count the same attempts, so they resume together
        if self.agree_any(not self.room()):           # either rank under the floor: neither captures
            held = len(self.graphs)
            if self.prefill_recent():                 # G19: a prefill's transient; it returns when the prompt ends
                self.stats["deferred"] = self.stats.get("deferred", 0) + 1
                return False
            if held > MIN_KEEP:
                self.max_graphs = max(MIN_KEEP, held * 3 // 4)
                self.evict(held - self.max_graphs)
                self.release()
                self.pause = PAUSE
                print(f"[tensorfold] dsv41 CUDA graphs: memory under the capture floor; {held} held, the least "
                      f"recent evicted, cap now {self.max_graphs}", file=sys.stderr, flush=True)
                return False
            self.full = True
            self.stats["full"] += 1
            print(f"[tensorfold] dsv41 CUDA graphs: memory under the capture floor; {held} held, no "
                  "more captured", file=sys.stderr, flush=True)
            return False
        self.evict(len(self.graphs) - self.max_graphs + 1)
        try:
            entry = self.capture(key)
        except Exception as exc:        # noqa: BLE001 - any capture failure: eager from here on
            print(f"[tensorfold] dsv41 CUDA graph capture of {key} failed ({type(exc).__name__}: {exc})",
                  file=sys.stderr, flush=True)
            entry = None
        if not self.agree_all(entry is not None):
            self.on = False
            self.graphs.clear()
            self.stats["failed"] += 1
            print("[tensorfold] dsv41 CUDA graphs off (a capture failed on a rank): windows run eagerly",
                  file=sys.stderr, flush=True)
            return False
        self.graphs[key] = entry
        return True

    def lazy(self, key: Key | None) -> None:
        """After an eager window: capture its key for the next time (both ranks meet the same keys in order)."""

        if self.wants(key) and self._take(key):
            self.stats["lazy"] += 1

    def warmup(self, keys: Sequence[Key]) -> int:
        """Capture ``keys`` in order within the budget; the number captured."""

        t0 = self.clock()
        n = 0
        for key in keys:
            if not self.wants(key):
                continue
            if self.agree_any(self.clock() - t0 > self.budget_s):
                break
            if not self._take(key):
                break
            n += 1
        self.stats["warm"] += n
        self.stats["warm_s"] = round(self.clock() - t0, 2)
        return n

    def describe(self) -> str:
        s = self.stats
        return (f"graphs {'on' if self.on else 'off'}: {len(self.graphs)} held ({s['warm']} at boot in "
                f"{s['warm_s']} s, {s['lazy']} on first use), {s['replays']} replays, {s['eager']} eager windows"
                + (f", {s['dropped']} dropped" if s["dropped"] else "")
                + (f", {s['evicted']} evicted (cap {self.max_graphs})" if s["evicted"] else "")
                + (f", {s['deferred']} captures deferred in prefill dips" if s.get("deferred") else "")
                + (", memory full" if self.full else ""))


# -- the CUDA side ---------------------------------------------------------------------------------------------------
@dataclass
class Static:
    """One key's static inputs and the forward's outputs captured with it."""

    key: Key
    ids: Any                    # int64 [R]
    t: list                     # int32 [1] a window (its start)
    pos: list                   # int64 [n] a window
    cap: int                    # the bucket's last position (the indexer's key range)
    engram: dict = field(default_factory=dict)      # layer -> static rows [R, cols]
    wins: list = field(default_factory=list)
    graph: Any = None
    out: Any = None
    pend: dict = field(default_factory=dict)        # slot -> (proj, taps) of the captured run


class CudaGraphs:
    """Graphs of ``fw`` (``decode.DecodeForward``) windows: ``run(segs)`` replays, or runs eagerly and captures."""

    def __init__(self, fw, *, agree_all=None, agree_any=None, settings: dict | None = None) -> None:
        import torch

        self.torch, self.fw = torch, fw
        st = settings or env_settings()
        self.pool = torch.cuda.graph_pool_handle()
        self._pending_segs = None
        self.warm = st.get("warm", "all")            # env_settings: "decode" unless TF_DSV41_GRAPH_WARM
        self.cache = GraphCache(self._capture, st["budget_s"], st["max_graphs"], st["bucket"], st["slots"],
                                st["on"], agree_all or (lambda ok: ok), agree_any or (lambda f: f),
                                room=room_for(float(st.get("floor_gib", 5.0))), release=torch.cuda.empty_cache,
                                prefill_recent=PREFILL.recent)
        self._fp = self.fingerprint()

    def fingerprint(self) -> tuple:
        """The persistent buffers a captured window reads or writes (object identities / addresses): the MoE
        scratch of every block, every slot's ratio-2 carries. Any change drops the graphs (``run``)."""

        fw = self.fw
        parts = [id(getattr(b.moe, "scratch", None)) for b in fw.blocks]
        for s in fw.slots:
            parts += [c.data_ptr() for c in s.carry.values()]
        return tuple(parts)

    def _mix(self, segs):
        return [(sg.slot, sg.start, len(sg.ids)) for sg in segs]

    def _static(self, key: Key, segs) -> Static:
        torch, fw = self.torch, self.fw
        dev = fw.device
        R = sum(n for _, n in key[0])
        cap = bucket_end(key[1], self.cache.bucket, fw.limit)
        st = Static(key, torch.zeros((R,), dtype=torch.long, device=dev),
                    [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in key[0]],
                    [torch.zeros((n,), dtype=torch.long, device=dev) for _, n in key[0]], cap)
        st.wins = [StaticWin(0, n, t, p, cap) for (_, n), t, p in zip(key[0], st.t, st.pos)]
        rows = fw.engram_inputs_eager(segs)
        st.engram = {L: torch.empty_like(v) for L, v in rows.items()}
        self._stage(st, segs, rows)
        return st

    def _stage(self, st: Static, segs, rows=None) -> None:
        torch, fw = self.torch, self.fw
        st.ids.copy_(torch.tensor([t for sg in segs for t in sg.ids], dtype=torch.long), non_blocking=False)
        for sg, t, p, w in zip(segs, st.t, st.pos, st.wins):
            t.fill_(int(sg.start))
            p.copy_(torch.arange(sg.start, sg.start + len(sg.ids), dtype=torch.long))
            w.p0 = int(sg.start)
        rows = fw.engram_inputs_eager(segs) if rows is None else rows
        for L, v in rows.items():
            st.engram[L].copy_(v)

    def _capture(self, key: Key) -> Static | None:
        torch, fw = self.torch, self.fw
        segs = self._pending_segs
        saved = {sg.slot: fw.slots[sg.slot].pending for sg in segs}
        hidden = getattr(fw, "hidden", None)
        st = self._static(key, segs)
        g = torch.cuda.CUDAGraph()
        fw.static = st
        try:
            # the static path once eagerly (the same rows at the same positions: the same writes), so every Triton
            # specialisation of the bucket's key range is compiled and loaded before the capture
            fw.run(segs)
            torch.cuda.synchronize()
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                out = fw.run(segs)
        finally:
            fw.static = None
        st.graph, st.out = g, out
        for sg in segs:
            p = fw.slots[sg.slot].pending
            st.pend[sg.slot] = (p.proj, p.taps)
            fw.slots[sg.slot].pending = saved[sg.slot]
        fw.hidden = hidden
        return st

    def run(self, segs):
        """This rank's logits of the windows ``segs`` (``forward.Seg``), replayed or eager (+ captured)."""

        from .forward import Pending

        fw = self.fw
        fp = self.fingerprint()
        if fp != self._fp:
            if self.cache.graphs:
                print(f"[tensorfold] dsv41 CUDA graphs: a persistent buffer moved; {len(self.cache.graphs)} graphs "
                      "dropped (captured again on use)", file=sys.stderr, flush=True)
            self.cache.drop()
            self._fp = fp
        key = self.cache.key(self._mix(segs), fw.limit)
        st = self.cache.get(key)
        if st is not None:
            with PH("graph.stage"):
                self._stage(st, segs)
            with PH("graph.replay"):
                st.graph.replay()
            from . import xmap as XM

            XM.replayed(fw, segs, sum(len(sg.ids) for sg in segs))     # G15 TF_DSV41_XMAP_TRACE: the window's host note
            for sg in segs:
                proj, taps = st.pend[sg.slot]
                fw.slots[sg.slot].pending = Pending(sg.start, list(sg.ids), proj, taps)
            return st.out
        out = fw.run(segs)
        if self.cache.wants(key):
            self._pending_segs = segs
            try:
                with PH("graph.capture"):
                    self.cache.lazy(key)
            finally:
                self._pending_segs = None
        return out

    def warmup(self, slots: int, ensure: Callable[[int, int], None], bos: int = 0) -> int:
        """Boot captures: slots at position 0 (``ensure(slot, rows)`` maps their pages), each key eagerly once
        (Triton compiles) then captured; the slots are reset afterwards (the caller releases their pages)."""

        from .forward import Seg

        fw = self.fw
        keys = warmup_keys(slots, self.cache.slots, self.warm)

        def capture_key(key, inner=self.cache.capture):
            segs = []
            for sl, n in key[0]:
                fw.reset(sl)
                ensure(sl, n + 1)
                segs.append(Seg(sl, 0, tuple([int(bos)] * n)))
            fw.run(segs)
            self._pending_segs = segs
            try:
                return inner(key)
            finally:
                self._pending_segs = None

        real = self.cache.capture
        self.cache.capture = capture_key
        try:
            n = self.cache.warmup(keys)
        finally:
            self.cache.capture = real
            for s in range(slots):
                fw.reset(s)
        return n


@dataclass
class StaticWin(Win):
    """A static window: ``t`` / ``positions`` are the key's buffers; ``last`` reaches the bucket's end (the
    indexer's key range at capture)."""

    cap: int = 0

    @property
    def last(self) -> int:
        return max(self.p0 + self.n - 1, self.cap)


__all__ = [
    "WIDTHS",
    "CudaGraphs",
    "GraphCache",
    "Static",
    "StaticWin",
    "bucket_end",
    "env_settings",
    "make_key",
    "warmup_keys",
]
