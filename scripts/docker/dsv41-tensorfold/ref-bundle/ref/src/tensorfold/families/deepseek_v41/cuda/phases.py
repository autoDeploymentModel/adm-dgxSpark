# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Per-phase step timers for the V4.1 serving path: where every millisecond of a round goes.

``TF_DSV41_PHASES``:

- ``0`` (default): off; ``PH("name")`` is a shared no-op context (one attribute read and a call a phase);
- ``1``: host wall time of each phase (``time.perf_counter``): what the round thread spends, including waits for
  the GPU at the phases that synchronize (the candidates' D2H copy, the drafts' ``.cpu()``);
- ``sync``: ``torch.cuda.synchronize()`` at both ends of every phase, so each phase's time is its own GPU work plus
  its host work, and the phases add up to the round (the A/B of graphs, Engram overlap and exchanges). It removes
  the overlap it measures: use it to attribute, ``1`` to measure throughput;
- ``nvtx``: ``1`` plus an NVTX range a phase (nsys timelines: G4's profile step).

Phases nest (``round`` > ``execute`` > ``window`` > ``forward``); a report gives each name's total ms, count and mean,
and the sum of the top-level phases next to the wall time between ``reset`` and ``report``.

Names used (``batch`` / ``rounds`` / ``decode`` / ``graphs``): round, plan, share, execute, commit, prefill, draft,
draft.pass, draft.depth, grammar, prefetch, window, engram.wait, forward, graph.stage, graph.replay, graph.capture,
candidates, nucleus, sample.
"""

from __future__ import annotations

import os
import time
from contextlib import nullcontext

ENV = "TF_DSV41_PHASES"
_NULL = nullcontext()


class _Timer:
    __slots__ = ("ph", "name", "t0")

    def __init__(self, ph: "Phases", name: str) -> None:
        self.ph, self.name, self.t0 = ph, name, 0.0

    def __enter__(self):
        if self.ph.sync:
            self.ph._sync()
        if self.ph.nvtx:
            self.ph._nvtx(self.name)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> bool:
        if self.ph.sync:
            self.ph._sync()
        if self.ph.nvtx:
            self.ph._nvtx(None)
        self.ph.add(self.name, time.perf_counter() - self.t0)
        return False


class Phases:
    """The timers (one per process: both ranks keep their own)."""

    def __init__(self, mode: str = "0") -> None:
        mode = (mode or "0").strip().lower()
        if mode not in ("0", "1", "sync", "nvtx"):
            raise ValueError(f"{ENV}={mode!r}: expected 0, 1, sync or nvtx")
        self.on = mode != "0"
        self.sync = mode == "sync"
        self.nvtx = mode == "nvtx"
        self.total: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self.t0 = time.perf_counter()

    @classmethod
    def from_env(cls) -> "Phases":
        return cls(os.environ.get(ENV, "0"))

    def __call__(self, name: str):
        return _Timer(self, name) if self.on else _NULL

    def add(self, name: str, seconds: float) -> None:
        self.total[name] = self.total.get(name, 0.0) + seconds
        self.count[name] = self.count.get(name, 0) + 1

    def _nvtx(self, name: str | None) -> None:
        try:
            import torch

            if name is None:
                torch.cuda.nvtx.range_pop()
            else:
                torch.cuda.nvtx.range_push(name)
        except Exception:                               # noqa: BLE001
            pass

    def _sync(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:                               # noqa: BLE001 - a timer must never stop serving
            pass

    def reset(self) -> None:
        self.total.clear()
        self.count.clear()
        self.t0 = time.perf_counter()

    def report(self) -> dict:
        """{name: {ms, n, ms_avg}} plus ``wall_ms`` since the reset and ``mode``."""

        out: dict = {"mode": "sync" if self.sync else ("nvtx" if self.nvtx else ("1" if self.on else "0")),
                     "wall_ms": round((time.perf_counter() - self.t0) * 1e3, 2)}
        for name in sorted(self.total):
            n = self.count[name]
            ms = self.total[name] * 1e3
            out[name] = {"ms": round(ms, 2), "n": n, "ms_avg": round(ms / max(n, 1), 3)}
        return out

    def describe(self) -> str:
        if not self.on:
            return "phases off"
        r = self.report()
        rounds = r.get("round", {}).get("n", 0)
        keys = [k for k in r if isinstance(r[k], dict)]
        per = ", ".join(f"{k} {r[k]['ms'] / max(rounds, 1):.2f}" for k in keys)
        return f"phases ({r['mode']}, ms a round over {rounds} rounds): {per}"


PH = Phases.from_env()


def reload() -> Phases:
    """Re-read TF_DSV41_PHASES (tests, benches that set it after import)."""

    global PH
    new = Phases.from_env()
    PH.on, PH.sync, PH.nvtx = new.on, new.sync, new.nvtx
    PH.reset()
    return PH


__all__ = ["ENV", "PH", "Phases", "reload"]
