"""patches/0530: the RoCE exchange trace (0460's ``GLM53_TF_ROCE_TRACE`` ring) dumped from a running server, so the
per-exchange transport / skew split (``roce.trace_summary``) can be measured in production conditions without nsys
(THEORY-2 idea 6). Off by default.

- ``GLM53_TF_ROCE_TRACE_DUMP=<path prefix>`` (needs ``GLM53_TF_ROCE_TRACE=N``): each rank appends one JSON line to
  ``<prefix>-r<rank>.jsonl`` whenever at least ``GLM53_TF_ROCE_TRACE_EVERY`` exchanges completed since its last dump
  (default 16 x the ring): ``{"t", "rank", "completed", "rows": roce.Runtime.trace_rows()}``. Both ranks number the
  exchanges alike, so a reader pairs the two ranks' rows by ``seq`` (results/THEORY2-SESSION/rocetrace.py).
- Checked once a round (``cpupin.tick``, both ranks, between rounds); a dump reads the ring after the round's work
  (one small device-to-host copy). Reads only: no exchange, no kernel changes.

G14: ``GLM53_TF_ROCE_TRACE_DUMP_S=<seconds>`` (> 0) instead: engines whose round loop never calls ``tick``
(DeepSeek-V4.1) get a daemon thread, started by ``roce.connect``, that dumps every that many seconds. The ring then
lives in pinned host memory (``roce.Settings.trace_host``), so the thread makes NO CUDA call: a copy or a stream
synchronize from a second thread would be a prohibited call while the engine captures a graph in global mode (and
would invalidate the capture). Its lines carry the stamps as base64 int64 [n, 4] for seqs ``first .. completed - 1``
(``completed`` itself may still be writing its end stamp), at most half a ring a dump (a lagging dump skips ops
rather than read slots being overwritten): ``{"t", "rank", "completed", "first", "n", "ring", "stamps"}``.
``rows_of`` decodes a line into ``Runtime.trace_rows``' dicts.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time

_S = {"on": None, "path": None, "every": 0, "last": 0, "errors": 0}


def _setup() -> bool:
    raw = os.environ.get("GLM53_TF_ROCE_TRACE_DUMP", "").strip()
    _S["on"] = False
    if not raw:
        return False
    from . import roce

    rt = _runtime()
    if rt is None or getattr(rt, "trace_buf", None) is None:
        return False                            # NCCL, no trace ring, or G14's host ring (its thread dumps it)
    ring = int(rt.s.trace)
    every = int(os.environ.get("GLM53_TF_ROCE_TRACE_EVERY", "") or 16 * ring)
    _S.update(on=True, path=f"{raw}-r{rt.rank}.jsonl", every=max(1, every), last=0)
    print(f"[tensorfold] RoCE trace dump (patches/0530): every {_S['every']} exchanges -> {_S['path']} "
          f"(ring {ring}, {roce.__name__})", file=sys.stderr, flush=True)
    return True


def _runtime():
    from . import roce

    comms = getattr(roce, "COMMS", None)
    return comms[-1].rt if comms else None


def tick() -> None:
    """Once a round: a dump when due (cheap otherwise: one host read of the completed counter)."""

    if _S["on"] is False:
        return
    if _S["on"] is None and not _setup():
        if _runtime() is None:
            _S["on"] = None                     # the communicator is made after the first ticks: look again
        return
    rt = _runtime()
    try:
        from .roce import CTRL_COMPLETED

        done = int(rt.ctrl[CTRL_COMPLETED])
        if done - _S["last"] < _S["every"]:
            return
        rows = rt.trace_rows()
        with open(_S["path"], "a") as f:
            f.write(json.dumps({"t": time.time(), "rank": rt.rank, "completed": done, "rows": rows}) + "\n")
        _S["last"] = done
    except Exception as exc:                    # noqa: BLE001 - a measurement must never stop serving
        _S["errors"] += 1
        if _S["errors"] <= 3:
            print(f"[tensorfold] RoCE trace dump failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        if _S["errors"] >= 3:
            _S["on"] = False


# -- G14: the dump thread ----------------------------------------------------------------------------------------------
_THREADS: list = []


def start_thread(rt) -> threading.Thread | None:
    """``GLM53_TF_ROCE_TRACE_DUMP_S`` > 0 with ``_TRACE_DUMP`` and a host trace ring: a daemon thread appending one line
    to ``<prefix>-r<rank>.jsonl`` every period while ops completed. None (nothing started) otherwise."""

    from . import roce

    period = roce._dump_period()
    raw = os.environ.get("GLM53_TF_ROCE_TRACE_DUMP", "").strip()
    if period <= 0 or not raw or getattr(rt, "trace_host", None) is None:
        return None
    _S["on"] = False                            # one writer: GLM's tick stays off
    rt._trace_dumped = True                     # Runtime._free keeps the ring the thread reads
    path = f"{raw}-r{rt.rank}.jsonl"
    th = threading.Thread(target=_loop, args=(rt, path, period), name="tf-rocedump", daemon=True)
    th.start()
    _THREADS.append(th)
    print(f"[tensorfold] RoCE trace dump thread (G14): every {period:g} s -> {path} (ring {rt.s.trace}, host)",
          file=sys.stderr, flush=True)
    return th


def snapshot(rt, last: int) -> dict | None:
    """One dump line's dict from ``rt``'s host ring: seqs after ``last`` up to ``completed - 1`` (at most half a ring);
    None when no op completed since ``last``. Host memory reads only."""

    import numpy as np

    from .roce import CTRL_COMPLETED

    host = getattr(rt, "trace_host", None)
    if host is None:
        return None
    ring = int(rt.s.trace)
    done = int(rt.ctrl[CTRL_COMPLETED])
    hi = done - 1                                # ``done``'s end stamp may land after its completion word
    lo = max(int(last) + 1, hi - ring // 2 + 1, 1)
    if hi < lo:
        return None
    seqs = np.arange(lo, hi + 1, dtype=np.int64)
    k = host.reshape(ring, 4)[seqs & (ring - 1)].astype("<i8")
    return {"t": time.time(), "rank": int(rt.rank), "completed": done, "first": int(lo), "n": int(len(seqs)),
            "ring": ring, "stamps": base64.b64encode(k.tobytes()).decode()}


def rows_of(line: dict) -> list[dict]:
    """A G14 dump line -> ``[{"seq", "start", "bell", "flag", "end"}]`` (``Runtime.trace_rows``' keys)."""

    import numpy as np

    k = np.frombuffer(base64.b64decode(line["stamps"]), dtype="<i8").reshape(-1, 4)
    return [{"seq": int(line["first"]) + i, "start": int(a), "bell": int(b), "flag": int(c), "end": int(d)}
            for i, (a, b, c, d) in enumerate(k.tolist())]


def _loop(rt, path: str, period: float) -> None:
    last, errors = 0, 0
    while True:
        time.sleep(period)
        if getattr(rt, "trace_host", None) is None:  # closed (``Runtime._free`` drops the view)
            return
        try:
            line = snapshot(rt, last)
            if line is None:
                continue
            with open(path, "a") as f:
                f.write(json.dumps(line) + "\n")
            last = line["first"] + line["n"] - 1
        except Exception as exc:                # noqa: BLE001 - a measurement must never stop serving
            errors += 1
            if errors <= 3:
                print(f"[tensorfold] RoCE trace dump thread failed ({type(exc).__name__}: {exc})", file=sys.stderr,
                      flush=True)
            if errors >= 3:
                return
