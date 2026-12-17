# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""The round plan from rank 0 to rank 1 over a TCP socket instead of the communicator (``TF_DSV41_PLAN_LINK=tcp``).

Why: ``engine._Link`` shares each plan with two all-gathers on the GPU stream (its length, then its ints), each
followed by a ``.tolist()``: ~0.74 ms of rank 0's host a round (G7 C1), and because the gathers queue behind
whatever the stream holds, a plan could never be sent while the GPU still works (the speculative DSpark pass,
``spec.py``). Rank 1's host waits ~12 ms a round inside that gather kernel for rank 0's host work.

How: one TCP connection between the ranks (rank 0 listens on ``TF_DSV41_PLAN_PORT``, default the rendezvous port +
7, rank 1 connects to the master address), ``TCP_NODELAY``, one frame a plan: a 4-byte length, then the plan's ints
as little-endian int64 (``array('q')``: no Python loop). Host only: nothing waits on the GPU, the plan arrives
while both GPUs still run. The plan is the same list of ints as before (``plan.Plan.encode``), so the protocol, its
order and rank 1's decisions are unchanged; a closed connection raises on both sides (rank 1 stops instead of
hanging in a collective).

Knobs: TF_DSV41_PLAN_LINK (nccl: the communicator, default; tcp; rdma), TF_DSV41_PLAN_PORT, TF_DSV41_PLAN_TIMEOUT
(connect / accept seconds, 300).

G14 (``rdma``). In serving, rank 1's first exchange of a window rings ~84-105 us (mean) after rank 0's (G14a traces,
host clocks aligned through the exchanges' proxy stamps): ~55-60 us of it is rank 1 calling the window later (the plan
over TCP: two kernel stacks + waking a thread blocked in ``recv``; plus host-work differences), ~30-45 us is rank 1's
call -> first exchange being slower. ``rdma`` sends the plan through the RoCE runtime's host mailbox
(``glm5_next/spark/roce_msg.h``: chunks RDMA-written by rank 0's proxy on the exchanges' queue pair, a sequence flag
after each, credits acked back) and rank 1 SPINS on the flag in pinned memory (``TF_DSV41_PLAN_SPIN_US``, 5,000) before
napping (``TF_DSV41_PLAN_NAP_US``, 20) between requests. The TCP connection stays open: it carries a handshake and is
polled while rank 1 naps, so a vanished rank 0 still ends rank 1 (ConnectionError). Without a RoCE runtime (NCCL, a
failed setup: a collective decision) both ranks use ``tcp``. Both ranks must set the same TF_DSV41_PLAN_LINK.
``TF_DSV41_PLAN_PIN``: N | auto: the thread that sends (rank 0's round loop) / receives (rank 1's follower) the plans
pins itself to CPU N (auto: the highest ``cpu_capacity`` among the allowed CPUs other than the RoCE proxy's) at its
first plan: GB10's A725 cores are ~30% slower than its X925s, and nothing pins DeepSeek's threads today.
"""

from __future__ import annotations

import os
import socket
import struct
import time
from array import array

ENV = "TF_DSV41_PLAN_LINK"
_LEN = struct.Struct("<I")


def mode() -> str:
    v = (os.environ.get(ENV, "nccl").strip().lower() or "nccl")
    if v not in ("nccl", "tcp", "rdma"):
        raise ValueError(f"{ENV}={v!r}: expected nccl, tcp or rdma")
    return v


def port_for(master_port: int) -> int:
    raw = os.environ.get("TF_DSV41_PLAN_PORT", "").strip()
    return int(raw) if raw else int(master_port) + 7


def keepalive(conn: socket.socket, idle: int = 30, interval: int = 10, count: int = 6) -> None:
    """TCP keepalive: a peer that is gone (host down, cable out, process killed without a FIN) fails ``recv`` /
    ``sendall`` after ~idle + interval x count s (90 s) instead of never. Silently skipped where unsupported."""

    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for name, v in (("TCP_KEEPIDLE", idle), ("TCP_KEEPINTVL", interval), ("TCP_KEEPCNT", count)):
            opt = getattr(socket, name, None)
            if opt is not None:
                conn.setsockopt(socket.IPPROTO_TCP, opt, v)
    except OSError:
        pass


class TcpLink:
    """``protocol.Link`` over one TCP connection: rank 0 ``send``s, rank 1 ``recv``s."""

    def __init__(self, rank: int, host: str, port: int, *, timeout_s: float | None = None) -> None:
        self.rank = int(rank)
        timeout_s = float(os.environ.get("TF_DSV41_PLAN_TIMEOUT", "") or 300) if timeout_s is None else timeout_s
        self.sent = self.received = 0
        if self.rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("", int(port)))
            srv.listen(1)
            srv.settimeout(timeout_s)
            try:
                conn, _ = srv.accept()
            finally:
                srv.close()
        else:
            end = time.monotonic() + timeout_s
            while True:
                try:
                    conn = socket.create_connection((host, int(port)), timeout=5.0)
                    break
                except OSError:
                    if time.monotonic() > end:
                        raise
                    time.sleep(0.05)
        conn.settimeout(None)                   # rank 1 may idle in recv for hours: no read deadline ...
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        keepalive(conn)                         # ... but a dead peer or link ends it (G12 bug 2)
        self.conn = conn

    def send(self, plan) -> None:
        body = array("q", plan).tobytes()
        self.conn.sendall(_LEN.pack(len(body)) + body)
        self.sent += 1

    def _exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.conn.recv_into(view[got:], n - got)
            if not k:
                raise ConnectionError("plan link: rank 0 closed the connection")
            got += k
        return bytes(buf)

    def recv(self) -> list[int]:
        (n,) = _LEN.unpack(self._exact(_LEN.size))
        out = array("q")
        out.frombytes(self._exact(n))
        self.received += 1
        return out.tolist()

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass


RDMA_MAGIC = 0x47314452                  # "RD1G": the rdma link's TCP handshake


def _f(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    v = float(raw) if raw else default
    if not lo <= v <= hi:
        raise ValueError(f"{name}={v}: expected {lo}..{hi}")
    return v


class RoceLink:
    """G14 (TF_DSV41_PLAN_LINK=rdma): ``protocol.Link`` over the RoCE runtime's host mailbox; ``tcp`` (a ``TcpLink``)
    carries the handshake and is rank 1's liveness check while it naps."""

    def __init__(self, rank: int, tcp, box, *, spin_us: float | None = None, nap_us: float | None = None,
                 timeout_s: float | None = None) -> None:
        self.rank, self.tcp, self.box = int(rank), tcp, box
        self.spin_us = _f("TF_DSV41_PLAN_SPIN_US", 5000.0, 0.0, 1e7) if spin_us is None else float(spin_us)
        self.nap_us = _f("TF_DSV41_PLAN_NAP_US", 20.0, 1.0, 1e6) if nap_us is None else float(nap_us)
        self.timeout_s = _f("TF_DSV41_PLAN_TIMEOUT", 300.0, 1.0, 1e6) if timeout_s is None else float(timeout_s)
        self.sent = self.received = 0
        if self.rank == 0:
            tcp.send([RDMA_MAGIC])
        else:
            got = tcp.recv()
            if got != [RDMA_MAGIC]:
                raise RuntimeError(f"plan link: rank 0 is not on {ENV}=rdma (handshake {got[:4]})")

    def send(self, plan) -> None:
        if not self.box.send(array("q", plan).tobytes(), self.timeout_s):
            raise ConnectionError(f"plan link: rank 1 consumed no plan in {self.timeout_s:g} s (mailbox credits)")
        self.sent += 1

    def recv(self) -> list[int]:
        try:
            raw = self.box.recv(0, self.spin_us, self.nap_us, self.tcp.conn.fileno(), 0.0)
        except RuntimeError as exc:
            if "closed the connection" in str(exc):
                raise ConnectionError(str(exc)) from None
            raise
        out = array("q")
        out.frombytes(raw)
        self.received += 1
        return out.tolist()

    def close(self) -> None:
        self.tcp.close()


def _capacity(cpu: int) -> int:
    try:
        return int(open(f"/sys/devices/system/cpu/cpu{cpu}/cpu_capacity").read().strip())
    except (OSError, ValueError):
        return 0


def pin_cpu(raw: str | None = None) -> int | None:
    """TF_DSV41_PLAN_PIN: None (unset / -1 / off), an explicit CPU, or ``auto``: the highest ``cpu_capacity`` allowed CPU other
    than the RoCE proxy's (GLM53_TF_ROCE_CPU), the highest id on ties."""

    v = (os.environ.get("TF_DSV41_PLAN_PIN", "") if raw is None else raw).strip().lower()
    if v in ("", "-1", "off", "none"):                  # GLM53_TF_ROCE_CPU's convention: -1 = not pinned
        return None
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    if v != "auto":
        cpu = int(v)
        if allowed and cpu not in allowed:
            raise ValueError(f"TF_DSV41_PLAN_PIN={cpu}: not an allowed CPU ({allowed[0]}..{allowed[-1]})")
        return cpu
    proxy = os.environ.get("GLM53_TF_ROCE_CPU", "").strip()
    cands = [c for c in allowed if str(c) != proxy] or allowed
    return max(cands, key=lambda c: (_capacity(c), c)) if cands else None


class Pinned:
    """A link whose sending / receiving thread pins itself to ``cpu`` at its first plan (TF_DSV41_PLAN_PIN)."""

    def __init__(self, link, cpu: int) -> None:
        self.link, self.cpu, self._done = link, int(cpu), set()

    def _pin(self) -> None:
        import threading

        tid = threading.get_ident()
        if tid not in self._done:
            self._done.add(tid)
            try:
                os.sched_setaffinity(0, {self.cpu})         # 0: the calling thread
                print(f"[dsv41] plan link: thread {tid} pinned to cpu {self.cpu}", flush=True)
            except OSError as exc:
                print(f"[dsv41] plan link: could not pin to cpu {self.cpu} ({exc})", flush=True)

    def send(self, plan) -> None:
        self._pin()
        self.link.send(plan)

    def recv(self) -> list[int]:
        self._pin()
        return self.link.recv()

    def __getattr__(self, name):
        return getattr(self.link, name)


def _runtime(engine_link):
    """The engine's RoCE runtime (proxy, not a test loop), or None (NCCL, or no engine behind the link)."""

    comm = getattr(getattr(engine_link, "engine", None), "comm", None)
    rt = getattr(comm, "rt", None)
    return rt if rt is not None and getattr(rt, "proxy", None) is not None else None


def make(engine_link, rank: int, master: str, master_port: int):
    """The batcher's link: ``engine_link`` (the communicator's) unless TF_DSV41_PLAN_LINK=tcp / rdma (G14); wrapped by
    ``Pinned`` under TF_DSV41_PLAN_PIN."""

    m = mode()
    if m == "nccl":
        link = engine_link
    elif m == "tcp":
        link = TcpLink(rank, master, port_for(master_port))
    else:
        rt = _runtime(engine_link)
        tcp = TcpLink(rank, master, port_for(master_port))
        if rt is None:                          # NCCL on both ranks (the RoCE setup is collective): plain tcp
            print(f"[dsv41] plan link: {ENV}=rdma without a RoCE runtime: tcp", flush=True)
            link = tcp
        else:
            link = RoceLink(rank, tcp, rt.mailbox())
            print(f"[dsv41] plan link: rdma (RoCE mailbox; spin {link.spin_us:g} us, nap {link.nap_us:g} us)",
                  flush=True)
    cpu = pin_cpu()
    return Pinned(link, cpu) if cpu is not None else link


__all__ = ["ENV", "Pinned", "RoceLink", "TcpLink", "make", "mode", "pin_cpu", "port_for"]
