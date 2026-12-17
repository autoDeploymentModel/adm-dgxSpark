# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""The round executor of the V4.1 batcher: one ``plan.Plan`` applied to the forward, the pool, the session store and
the slots' grammars, identically on both ranks (rank 0's ``batch.Batcher`` plans and samples; rank 1 only executes).

Everything here is deterministic given the plan and the rank's previous state, so both ranks' pools, stores and
grammar matchers stay identical; the only cross-rank data is the plan (and, inside the forward, its exchanges).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .phases import PH
from .plan import Admit, Plan
from .pool import Pool
from .protocol import REPLAY, Candidates, Piece, Rows


@dataclass
class Result:
    rows: list[Rows] = field(default_factory=list)          # the windows run, in plan order (after grammar cuts)
    cand: Candidates | None = None
    errors: dict[int, BaseException] = field(default_factory=dict)    # slot -> its request's failure
    restored: dict[int, int] = field(default_factory=dict)            # slot -> tokens resumed
    skipped: set[int] = field(default_factory=set)    # slots whose restore failed: nothing more for them this round
    piece_s: float = 0.0                                # the prefill forward's seconds (fairness)
    window_s: float = 0.0                               # the verify forward's seconds

    def out(self, slot: int) -> bool:
        return slot in self.errors or slot in self.skipped


class Executor:
    """One rank's slots: page tables, token histories (what each slot's state holds), grammar states."""

    def __init__(self, fwd, pool: Pool, n_slots: int, capacity: int, *, store=None, grammars=None, tag: int = 0,
                 mode: str = "full", rank: int = 0, session_min: int = 64) -> None:
        self.fwd = fwd
        self.pool = pool
        self.store = store
        self.grammars = grammars
        self.tag = int(tag)
        self.mode = mode
        self.rank = rank
        self.session_min = int(session_min)
        self.capacity = int(capacity)
        self.slots = [pool.new_slot(capacity) for _ in range(n_slots)]
        if callable(getattr(fwd, "bind", None)):
            fwd.bind(self.slots)                # the forward reads the slots' page tables (``Forward.bind``)
        self.hist: list[list[int]] = [[] for _ in range(n_slots)]
        self.prompts: list[list[int] | None] = [None] * n_slots
        self.cons: list[Any] = [None] * n_slots
        self.last: list[Rows | None] = [None] * n_slots
        self.rounds = 0
        from . import hostmem

        self.watch = None                       # ``stall.Watch`` (the batcher's): the round's phase names
        self.now = "idle"                       # the phase running (``failfast``'s reason names it)
        self.inject = None                      # ``failfast.Inject`` (TF_DSV41_FAILFAST_INJECT), the batcher's
        self.trim = hostmem.Trimmer(rank=rank)  # G12 bug 1 + the serving leak: freed host memory back (off-thread)
        self.probe = hostmem.Probe(rank)        # TF_DSV41_MEMPROBE: a memory line every N rounds
        self.probe.extra = lambda: (f"trims {self.trim.stats['trims']} ({self.trim.kinds['idle']} idle, "
                                    f"{self.trim.kinds['busy']} busy), {self.trim.stats['mib'] / 1024:.2f} GiB back")

    # -- steps ---------------------------------------------------------------------------------------------------
    def _phase(self, name: str) -> None:
        self.now = name
        if self.watch is not None:
            self.watch.phase(name)
        if self.inject is not None:
            self.inject(self.rounds, name)

    def run(self, plan: Plan) -> Result:
        res = Result()
        self.rounds += 1
        self._phase("commit")
        with PH("commit"):
            for slot, acc, bonus in plan.commits:
                self._commit(slot, int(acc), int(bonus))
        for slot, save, cancelled in plan.finishes:
            self._finish(slot, bool(save))
        for key in plan.spills:
            self.store.evict(key)
        self._phase("admit")
        for a in plan.admits:
            self._admit(a, res)
        rows = 0
        from . import graphs

        graphs.PREFILL.note(bool(plan.pieces))  # G19: the graph caches keep their graphs through prefill dips
        if plan.release:                        # G19 adaptive rows stepped down: the larger rows' cached blocks
            self._release()
        if plan.pieces:
            self._phase("prefill")
            pieces = []
            for slot, start, end in plan.pieces:
                if res.out(slot):
                    continue
                self.slots[slot].ensure(end)
                ids = tuple(self.prompts[slot][start:end])
                pieces.append(Piece(slot, start, ids))
                self.hist[slot].extend(ids)
            if pieces:
                t0 = time.perf_counter()
                with PH("prefill"):
                    self._prefetch(pieces, [], ahead=True)
                    self.fwd.prefill(pieces, mode=plan.mode)
                res.piece_s = time.perf_counter() - t0
                rows = sum(len(pc.ids) for pc in pieces)
                self.trim.prefilled(rows)
        self._phase("saves")
        for slot in plan.saves:
            if not res.out(slot):
                self._save(slot, "prompt")
        if plan.finals:
            self._phase("finals")
        for slot in plan.finals:
            if res.out(slot):
                continue
            p = self.prompts[slot]
            n = len(p)
            self.fwd.finish_prompt(slot, n - 1, tuple(p[max(0, n - REPLAY):n - 1]), mode=plan.mode)
        if plan.finals:
            self.trim.prompt_done()             # after a long prompt: gc, malloc_trim, torch's pinned cache
        if plan.windows:
            self._phase("window")
            t0 = time.perf_counter()
            self._windows(plan, res)
            res.window_s = time.perf_counter() - t0
        if plan.finishes:                       # freed host memory back once the box goes idle
            self.trim.finished(all(p is None for p in self.prompts))
        self.probe.round(rows)
        self.now = "idle"
        return res

    def _release(self) -> None:
        """torch's unused cached blocks back to the system (a plan's ``release``: rank 0 stepped the prefill rows
        down). Local to the rank and outside any exchange; the bits are not touched."""

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                       # noqa: BLE001 - a release must never stop serving
            pass
        self.releases = getattr(self, "releases", 0) + 1

    def _commit(self, slot: int, acc: int, bonus: int) -> None:
        rows = self.last[slot]
        if rows is None:
            raise RuntimeError(f"commit for slot {slot} without a window")
        self.fwd.commit(slot, acc)
        seen = getattr(self.fwd, "committed", None)
        if callable(seen):
            seen(slot, acc, bonus)              # the depth's counterfactual first draft (``depth.Depth.bonus``)
        nxt = getattr(self.fwd, "prefetch_pending", None)
        if callable(nxt):
            nxt(slot, bonus)                    # the next window's pending row: its Engram reads start now
        kept = list(rows.tokens[:acc + 1])
        self.hist[slot].extend(kept)
        con = self.cons[slot]
        if con is not None:
            con.advance(kept[1:] + [bonus])
        self.last[slot] = None

    def _finish(self, slot: int, save: bool) -> None:
        # prompt snapshots only under the fast prefill tag (``prefill_mm``) and in CED replay mode (``replay``): a
        # turn's end holds rows a fresh prefill of the next prompt would compute differently
        if save and not self.tag >> 8 and self.mode != "replay":
            self._save(slot, "turn")
        self.slots[slot].release()
        self.hist[slot] = []
        self.prompts[slot] = None
        self.cons[slot] = None
        self.last[slot] = None

    def _save(self, slot: int, kind: str):
        if self.store is None or len(self.hist[slot]) < self.session_min:
            return None
        snap = self.fwd.snapshot(slot)
        if snap.pos != len(self.hist[slot]):
            raise RuntimeError(f"slot {slot}: snapshot at {snap.pos}, history {len(self.hist[slot])}")
        return self.store.save(self.slots[slot], snap, self.hist[slot], self.tag, kind)

    def _admit(self, a: Admit, res: Result) -> None:
        sl = self.slots[a.slot]
        if sl.pages:
            raise RuntimeError(f"slot {a.slot} admitted while it maps pages")
        sl.reserve(a.quota)
        self.fwd.reset(a.slot)
        self.prompts[a.slot] = list(a.prompt)
        self.hist[a.slot] = []
        self.last[a.slot] = None
        cached = 0
        if a.tier:
            try:
                snap = self.store.restore(a.tier, a.key, sl)
                if snap.pos != a.cached:
                    raise ValueError(f"entry holds {snap.pos} tokens, the plan says {a.cached}")
                self.fwd.restore(a.slot, snap)
                cached = a.cached
            except (ValueError, KeyError):      # a damaged NVMe entry: prefill from the start instead
                sl.truncate(0)
                self.fwd.reset(a.slot)
                cached = 0
                res.skipped.add(a.slot)
        self.hist[a.slot] = list(a.prompt[:cached])
        res.restored[a.slot] = cached
        cone = getattr(self.fwd, "set_cone", None)
        if callable(cone) and self.mode == "full":      # G17 TF_DSV41_FULL_CONE: the decoder over its cone only
            cone(a.slot, len(a.prompt), cached)
        self.cons[a.slot] = None
        if a.grammar:
            from tensorfold.families.glm5_next.spark import grammar as gm

            body, _ = gm.split(a.grammar)
            try:
                bound = self.grammars.follow(body)
                self.cons[a.slot] = self.grammars.constraint(bound)
            except Exception as exc:            # noqa: BLE001  (the request fails, not the server)
                res.errors[a.slot] = exc

    def _windows(self, plan: Plan, res: Result) -> None:
        specs = [w for w in plan.windows if not res.out(w.slot)]
        drafts: dict[int, list[int]] = {}
        deep = [w for w in specs if w.depth > 0]
        if deep and callable(getattr(self.fwd, "draft", None)):
            for w in deep:                      # the window's rows (pending + depth) may be written by the drafter
                self.slots[w.slot].ensure(w.start + w.depth + 1)
            kw = {"noises": [list(w.noise) for w in deep]} if getattr(self.fwd, "keyed_noise", False) else {}
            if getattr(self.fwd, "zero_depth", False):
                kw["alone"] = len(specs) == 1   # no other window shares the verify: k may be 0 (``depth.py``)
            if getattr(self.fwd, "joint_depth", False):     # the shared window's other rows (``joint.py``)
                kw["others"] = [1 + len(w.drafts) for w in specs if w.depth <= 0]
            with PH("draft"):
                got = self.fwd.draft([w.slot for w in deep], [w.pending for w in deep], [w.start for w in deep],
                                     [w.depth for w in deep], **kw)
            drafts = {w.slot: [int(t) for t in d][:w.depth] for w, d in zip(deep, got)}
        rows, masks, nucs, flags, any_mask = [], [], [], [], False
        for w in specs:
            tokens = [int(w.pending)] + (drafts.get(w.slot) or [int(t) for t in w.drafts])
            con = self.cons[w.slot]
            bits = None
            if con is not None:
                try:
                    gwin = con.fill(con.cut(tokens))
                    tokens, bits = gwin.tokens, self._full_bits(gwin, len(gwin.tokens), con.words)
                except Exception as exc:        # noqa: BLE001  (GrammarError: that request ends)
                    res.errors[w.slot] = exc
                    continue
            any_mask = any_mask or bits is not None
            self.slots[w.slot].ensure(w.start + len(tokens))
            r = Rows(w.slot, w.start, tuple(tokens))
            self.last[w.slot] = r
            rows.append(r)
            masks.append(bits)
            nucs.append(list(getattr(w, "nucleus", None) or []))
            flags.append((w.slot in drafts, list(w.noise)))     # a DSpark round: the next pass may start early
        res.rows = rows
        if rows:
            with PH("prefetch"):
                self._prefetch([], rows)        # drafter end: the window's Engram reads (``Forward.prefetch``)
            kw = {"nucleus": nucs} if any(nucs) else {}         # top-p rows' normalizers (``nucleus.py``)
            if getattr(self.fwd, "speculates", False):
                kw["spec"] = flags                              # ``spec.py`` (TF_DSV41_SPEC_DRAFT)
            with PH("window"):
                res.cand = self.fwd.window(rows, count=plan.count, masks=masks if any_mask else None, **kw)
            took = getattr(self.fwd, "took", None)
            if callable(took):                  # tree verification (``tree.py``): the branch each window presents
                res.rows = took(rows)
                for r in res.rows:
                    self.last[r.slot] = r

    def _prefetch(self, pieces, rows, ahead: bool = False) -> None:
        pf = getattr(self.fwd, "prefetch", None)
        if not callable(pf):
            return
        from . import prefetch as PF

        nxt = PF.next_pieces(pieces, self.prompts) if ahead and PF.ahead_enabled() else []
        if nxt:                                 # the next segment's Engram reads behind this one's (G7)
            pf(pieces, rows, ahead=nxt)
        else:
            pf(pieces, rows)

    @staticmethod
    def _full_bits(gwin, n: int, words: int) -> np.ndarray | None:
        """The window's mask for every row ([n, words]; unconstrained rows (thinking) all ones), or None."""

        if gwin.bits is None or not gwin.rows:
            return None
        bits = np.full((n, words), -1, dtype=np.int32)
        bits[np.asarray(gwin.rows)] = gwin.bits
        return bits

    # -- views ---------------------------------------------------------------------------------------------------
    def describe(self) -> str:
        busy = sum(1 for p in self.prompts if p is not None)
        return f"{busy} of {len(self.slots)} slots busy; pool {self.pool.describe()}"


def take_rows(cand: Candidates, rows: Sequence[Rows]) -> list[Candidates]:
    """Split a window's candidates per slot window."""

    out, off = [], 0
    for r in rows:
        out.append(cand.rows(off, off + len(r.tokens)))
        off += len(r.tokens)
    return out
