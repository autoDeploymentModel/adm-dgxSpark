# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""A round stall watchdog on both ranks (G12, bug 2).

G10's first diagnostic stress (``7d940f0``) hung 19 minutes: both GPUs at 92-96% utilization and 17-19 W (spinning),
four requests in flight, nothing logged. What can wait like that without a word: an NCCL all-gather (every prefill
exchange over ``GLM53_TF_ROCE_MAX_KB``; NCCL is called through ctypes with no async-error poll and no abort), a RoCE
wait whose clock check is defeated, a host thread waiting on a flag, an event, a future or a socket. A round is
seconds at most (a 2,048-row prefill segment ~1.3 s, a decode window ~30 ms; a cold first segment that builds an
extension ~2 min), so a round that runs far longer is a stall, and the useful thing is to say where it is.

``Watch`` (one a rank, armed by ``batch.Batcher``: rank 0 around ``step``'s plan / share / execute / sample, rank 1
from a plan's arrival to the end of its execution -- its idle wait for the next plan is not a stall; the executor
names its phases: admit, prefill, finals, window, ...): a daemon thread that, once a round has run
``TF_DSV41_STALL_S`` seconds (300; 0 = off), prints one report to stderr and again every 4x that:

- rank, round, phase, seconds in the round and in the phase, the round's plan (admits / pieces / windows), the busy
  slots;
- the forward's waits, each read without blocking: the CUDA stream's ``query()`` (False: the GPU is still in a
  kernel -- a spinning collective or gate; True: the host is waiting on something else), the Engram gate (its
  control words, worker alive, queue), the prefetcher's reads in flight, the RoCE runtime's ``snapshot()``, NCCL's
  ``ncclCommGetAsyncError``;
- every Python thread's stack (``faulthandler``).

``TF_DSV41_STALL_EXIT_S`` (0 = never): after that long in one round the process exits (code 70) after the report,
so ``serve.sh watch`` restarts both ranks instead of a silent hang that ``/health`` still answers. The peer rank sees
its collective fail or its own watchdog fire.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    v = float(raw) if raw else default
    if v < 0:
        raise ValueError(f"{name}={v}: expected >= 0")
    return v


class Watch:
    """``begin(round)`` / ``phase(name)`` / ``end()`` from the round thread (plain attribute stores); a daemon thread
    reports a round past ``limit_s`` and exits the process past ``exit_s``."""

    def __init__(self, rank: int, *, limit_s: float | None = None, exit_s: float | None = None, info=None, out=None,
                 exit_fn=None, poll_s: float = 1.0) -> None:
        self.rank = int(rank)
        self.limit_s = _env_float("TF_DSV41_STALL_S", 300.0) if limit_s is None else float(limit_s)
        self.exit_s = _env_float("TF_DSV41_STALL_EXIT_S", 0.0) if exit_s is None else float(exit_s)
        self.info = info                        # () -> list[str]: what the batcher / forward can say
        self.out = out
        self.exit_fn = exit_fn or os._exit
        self.poll_s = float(poll_s)
        self.round = -1
        self.name = "idle"
        self.t_round = self.t_phase = 0.0
        self.armed = False
        self.reports = 0
        self._next = 0.0                        # monotonic time of the next report of this round
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def on(self) -> bool:
        return self.limit_s > 0 or self.exit_s > 0

    # -- the round thread ---------------------------------------------------------------------------------------------
    def begin(self, round_no: int, name: str = "round") -> None:
        if not self.on:
            return
        now = time.monotonic()
        self.round, self.name, self.t_round, self.t_phase = int(round_no), name, now, now
        self._next = now + (self.limit_s if self.limit_s > 0 else float("inf"))
        self.armed = True
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name=f"dsv41-stall-r{self.rank}", daemon=True)
            self._thread.start()

    def phase(self, name: str) -> None:
        if self.armed:
            self.name, self.t_phase = name, time.monotonic()

    def end(self) -> None:
        self.armed = False
        self.name = "idle"

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- the watchdog thread ----------------------------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            self.tick()

    def tick(self, now: float | None = None) -> bool:
        """One look (the thread's; tests call it): True when it reported."""

        if not self.armed:
            return False
        now = time.monotonic() if now is None else now
        rnd, t_round = self.round, self.t_round
        late = now - t_round
        reported = False
        if now >= self._next:
            self._next = now + 4 * (self.limit_s if self.limit_s > 0 else self.exit_s)
            self.report(now)
            reported = True
        if self.exit_s > 0 and late >= self.exit_s and self.armed and self.round == rnd:
            if not reported:
                self.report(now)
            self._print(f"[dsv41 stall] r{self.rank}: round {rnd} ran {late:.0f} s >= TF_DSV41_STALL_EXIT_S="
                        f"{self.exit_s:g}: exiting (70) so the watchdog restarts both ranks")
            self.exit_fn(70)
            return True
        return reported

    def _print(self, msg: str) -> None:
        print(msg, file=self.out or sys.stderr, flush=True)

    def report(self, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        self.reports += 1
        lines = [f"[dsv41 stall] r{self.rank}: round {self.round} has run {now - self.t_round:.1f} s (phase "
                 f"{self.name!r} for {now - self.t_phase:.1f} s; TF_DSV41_STALL_S={self.limit_s:g})"]
        if self.info is not None:
            try:
                lines += [f"  {x}" for x in self.info()]
            except Exception as exc:            # noqa: BLE001  (a report must not raise)
                lines.append(f"  (state not readable: {exc!r})")
        text = "\n".join(lines)
        self._print(text)
        out = self.out or sys.stderr
        try:
            faulthandler.dump_traceback(file=out, all_threads=True)
        except (ValueError, OSError, AttributeError):   # a stream without a file descriptor (tests): Python's view
            import traceback

            for tid, frame in sys._current_frames().items():
                print(f"Thread {tid:#x}:\n" + "".join(traceback.format_stack(frame)), file=out, flush=True)
        return text


# -- what the forward can say without blocking ------------------------------------------------------------------------
def forward_info(fw) -> list[str]:
    out = []
    try:
        import torch

        dev = getattr(fw, "device", None)
        if dev is not None and getattr(dev, "type", "") == "cuda" and torch.cuda.is_initialized():
            done = torch.cuda.current_stream(dev).query()
            why = "the host waits on something else" if done else "a kernel still runs: a spinning wait?"
            out.append(f"cuda stream idle: {done} ({why})")
    except Exception as exc:                    # noqa: BLE001
        out.append(f"cuda stream: {exc!r}")
    gate = getattr(fw, "gate", None)
    if gate is not None:
        try:
            ctl = [int(v) for v in gate.ctl[:8].tolist()]
            th = getattr(gate, "thread", None)
            out.append(f"Engram gate: ctl {ctl}, seq {getattr(gate, 'seq', '?')}, worker "
                       f"{'alive' if th is not None and th.is_alive() else 'DEAD'}, queue {gate.q.qsize()}")
        except Exception as exc:                # noqa: BLE001
            out.append(f"Engram gate: {exc!r}")
    pf = getattr(fw, "prefetcher", None)
    if pf is not None:
        try:
            busy = sum(1 for f in pf.bulk.values() if not f.done())
            out.append(f"Engram prefetch: {len(pf.bulk)} bulk reads held ({busy} running), stats {pf.stats}")
        except Exception as exc:                # noqa: BLE001
            out.append(f"Engram prefetch: {exc!r}")
    comm = getattr(fw, "comm", None)
    rt = getattr(comm, "rt", None) if comm is not None else None
    if rt is not None and hasattr(rt, "snapshot"):
        try:
            snap = rt.snapshot()
            snap.pop("flags", None)
            out.append(f"RoCE: {snap}")
        except Exception as exc:                # noqa: BLE001
            out.append(f"RoCE: {exc!r}")
    if comm is not None:
        out.append(f"NCCL async error: {nccl_async_error(comm)}")
    return out


def nccl_async_error(comm) -> str:
    """``ncclCommGetAsyncError`` of the communicator (thread-safe, made to be polled): 0 = ncclSuccess, 7 =
    ncclInProgress; anything else names a failed transport."""

    try:
        import ctypes

        lib, handle = getattr(comm, "lib", None), getattr(comm, "comm", None)
        if lib is None or handle is None:
            return "n/a"
        fn = lib.ncclCommGetAsyncError
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        err = ctypes.c_int(-1)
        rc = fn(handle, ctypes.byref(err))
        name = lib.ncclGetErrorString(err.value) if err.value > 0 else b"ok"
        return f"{err.value} ({name.decode() if isinstance(name, bytes) else name}; call rc {rc})"
    except Exception as exc:                    # noqa: BLE001
        return f"? ({exc!r})"


__all__ = ["Watch", "forward_info", "nccl_async_error"]
