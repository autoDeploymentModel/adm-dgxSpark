"""One-shot RoCE all-gather for the decode-sized exchanges of GLM-5.3-Flash's two-Spark tensor parallelism
(patches/0230, ``GLM53_TF_COMM_BACKEND=roce``).

Why
---
Every forward exchanges 90 fp32 partials (16 KiB a row a rank; ``docs/COMM-ANALYSIS.md``). NCCL's all-gather
captured in a CUDA graph costs about 27 us however small the payload: its kernel hands the send to NCCL's network
proxy thread, and the one-row step spends ~2.4 ms of its ~30 ms there, all latency. This transport is b12x's
"RoCEnante" (https://github.com/local-inference-lab/b12x, ``b12x/comm/roce``, Apache-2.0; adapted in
``roce.cpp`` / ``roce.cu``, see their headers): each rank owns a pinned host region that the ConnectX-7 RDMA-writes
into and the GB10 reads in place (no GPUDirect RDMA needed); one kernel stages the shard, rings a doorbell that a
busy-spinning C++ proxy thread turns into RDMA writes (payload, then a 4-byte sequence flag on the same RC queue
pair, striped over both CX7 PCIe functions), waits for the peer's flags with system-scope loads and copies the shards
out in rank order. The epoch lives on the device, so a replayed CUDA graph continues the sequence.

Exactness: an all-gather moves bytes. The output is every rank's shard in rank order, exactly NCCL's layout and
bits; the consumers (``glue.hc_post``, the MTP head's residual add, the drafter's row sum, the samplers) are
unchanged, so both ranks still add the same partials rank 0 first and hold identical bits.

What goes over RoCE
-------------------
Only the model's own exchanges, through ``comm.fast_gather``: ``forward.gather`` (every block's partials; decode,
verify, MTP, batched rounds and prefill chunks that fit), the samplers' candidate exchanges, the DFlash2 drafter's
rows and candidates, and 0084's pipelined prefill exchanges -- each only when one rank's shard is at most
``GLM53_TF_ROCE_MAX_KB`` (default 256 KiB: a 16-row fp32 window; larger ones stay on NCCL). Everything else stays
on NCCL: the engine's control exchanges (settings checks, request headers and prompts sent to rank 1, calibration),
in particular the follower's idle wait for the next request, which must be able to wait forever.

Knobs (both ranks must agree on all but the CPU; checked at load)
-----------------------------------------------------------------
``GLM53_TF_COMM_BACKEND``   ``nccl`` (default) | ``roce``
``GLM53_TF_ROCE_MAX_KB``    largest shard (KiB a rank) sent over RoCE; also the slot size (pinned: 6 slots). 256
``GLM53_TF_ROCE_TIMEOUT_S`` a wait for the peer's flag gives up after this many seconds (fail-stop, below). 120
``GLM53_TF_ROCE_HCA``       ``name[:gid],...`` RDMA devices (and optionally RoCE v2 GID indices); default: every
                            ACTIVE Ethernet port, GID auto-detected
``GLM53_TF_ROCE_HCAS``      stripe over at most this many HCAs (1 or 2). 2
``GLM53_TF_ROCE_BLOCKS`` / ``_THREADS``   largest kernel grid (power of two) / threads a block. 8 / 512
``GLM53_TF_ROCE_TC``        RoCE traffic class (DSCP/ECN byte); default ``NCCL_IB_TC`` or 0
``GLM53_TF_ROCE_CPU``       pin the proxy thread to this CPU (default: not pinned; the thread busy-spins one core)
``GLM53_TF_ROCE_FALLBACK``  ``nccl`` (default): a failed setup or load-time probe on either rank -> both ranks
                            serve on NCCL, with a log line; ``error``: refuse to start
``GLM53_TF_ROCE_MARK``      file written when a RoCE collective fails at run time; while it exists (on either rank)
                            both ranks start on NCCL. Default ``/cache/roce-failed`` when ``/cache`` exists; empty:
                            none. Delete it to try RoCE again.

patches/0460 (latency of one exchange; every one off by default = 0350's path, docs/PREFETCH-COMM.md):
``GLM53_TF_ROCE_STRIPE_KB`` shards (16-byte padded) below this many KiB travel on ONE HCA (sequence % HCAs: one post,
                            one flag, no max over two paths) instead of striped over both. 0 = always striped.
                            Both ranks must agree (checked at load)
``GLM53_TF_ROCE_INLINE``    stripes of at most this many bytes are posted inline (the proxy copies the staged bytes
                            into the work request; no NIC read of the send slot). Capped by what the queue pairs
                            grant (mlx5: ~200-900 B); 0 = off
``GLM53_TF_ROCE_LAZY_CQ``   1: the proxy reaps completions in its idle loop, not right after every post
``GLM53_TF_ROCE_LEAN``      1: the kernel's doorbell and tail use release / acquire operations instead of
                            sequentially consistent fences (the same happens-before edges; one fewer system fence)
``GLM53_TF_ROCE_TRACE``     N (a power of two): a ring of the last N ops' timestamps (kernel: start, doorbell, flags
                            seen, end; proxy: doorbell seen, posted) for ``Runtime.trace_rows`` / bench_roce ``--trace``

G14 (one exchange's fixed cost inside the kernel; off by default = the kernels above; the development tree's
(unpublished) G14 comm window). Local knobs: the wire protocol is unchanged, so the ranks may differ:
``GLM53_TF_ROCE_FAST``      1: ``roce.cu``'s ``gather_fast_kernel``: one prologue round trip, lean order, the local shard
                            copied while the peer's payload travels, a block's own wait gates its copy (no re-read of
                            the poison word), no system-scope read in the tail. The same bytes (it only moves them)
``GLM53_TF_ROCE_POLLERS``   fast only: threads polling each peer flag, 1..8 (default 1), start-staggered by
``GLM53_TF_ROCE_STAGGER_NS`` (default 150): the flag is seen up to ~half a host round trip sooner
``GLM53_TF_ROCE_TRACE_DUMP_S``  with ``GLM53_TF_ROCE_TRACE`` and ``GLM53_TF_ROCE_TRACE_DUMP``: a daemon thread dumps the
                            ring every this many seconds (``rocedump.start_thread``) for engines whose round loop does
                            not call ``rocedump.tick`` (DeepSeek-V4.1); 0 (default): GLM's tick only

GIDs: RoCE v2 GID indices move on reboot and differ per port, so they are never hard-coded: for each ACTIVE port
the lowest index whose type is ``RoCE v2`` and whose GID is IPv4-mapped (``::ffff:a.b.c.d``) is used (the same rule
as the vLLM kit's ``detect-gids.sh``). The ranks' HCAs are paired by IPv4 subnet (e.g. rocep1s0f1 <-> 198.51.100.x,
roceP2p1s0f1 <-> 203.0.113.x), so names and order may differ between the nodes.

Failure model (b12x issues #313 / PR #438, sparkring #278)
-----------------------------------------------------------
Setup (HCA detection, queue pairs, a probe gather compared with NCCL's result) is collective: any failure on any
rank makes both ranks fall back to NCCL (or both refuse, with ``GLM53_TF_ROCE_FALLBACK=error``). At run time a wait
that times out records the peer, HCA and sequence in the host-visible control record, sets a wrap-safe failure word
and poisons the runtime (later launches do nothing, so a wedged peer costs one timeout, not one per exchange). The
engine checks after every sampler exchange (each step has one, after the step's graphs) and raises a clear error
that says whether the peer's flag had reached this host's memory (lost in the GPU's view, sparkring #278's
signature) or never arrived, and what this rank's proxy had posted; the marker file makes the restarted pair use
NCCL. A timed-out step's data are not trusted: nothing derived from it is returned.

patches/0350: "had reached this host's memory" is decided at the moment of the failure, not at the check. The
kernel records its last read of the flag (``CTRL_ERR_SEEN``); the proxy thread notices the failure word within
microseconds and records the flag as host memory holds it then, and how long after the failure it arrived, if it
did (``roce_watch.h``). ``classify`` turns that into one of: ``not_seen`` (in host memory at the failure while the
GPU read a stale value: a visibility problem), ``late`` (arrived after the timeout: a late or absent peer, e.g. a
single process that ran one rank's collectives alone -- the W2 loopback), ``never`` (not arrived), ``unknown`` (no
watch: only the check-time value). The W2 loopback failure was ``late`` (tests/test_roce_protocol_model.py).
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

BACKEND_ENV = "GLM53_TF_COMM_BACKEND"
BACKENDS = ("nccl", "roce")
PACK = 16
SLOT_ALIGN = 4096
SYSFS = "/sys/class/infiniband"
PROBE_TIMEOUT_S = 15.0
DEFAULT_MARK = "/cache/roce-failed"
# control record words (roce_common.h)
CTRL_SEQ, CTRL_NBYTES, CTRL_ERR_SEQ, CTRL_ERR_PEER, CTRL_SLOT_NBYTES, CTRL_ERR_HCA, CTRL_FAILED, CTRL_COMPLETED = \
    0, 1, 2, 3, 4, 6, 7, 8
CTRL_ERR_SEEN = 9                     # patches/0350: the failed wait's last read of the flag
CTRL_WORDS = 10
MAX_HCAS = 2


class RoceError(RuntimeError):
    """A RoCE collective failed at run time (timeout or proxy error); the runtime is poisoned."""


class SetupError(RuntimeError):
    """RoCE setup failed on some rank (every rank raises it, with every rank's reason)."""


def _log(msg: str) -> None:
    print(f"[tensorfold] roce: {msg}", file=sys.stderr, flush=True)


# -- knobs ------------------------------------------------------------------------------------------------------------
def backend(raw: str | None = None) -> str:
    v = (os.environ.get(BACKEND_ENV, "") if raw is None else raw).strip().lower() or "nccl"
    if v not in BACKENDS:
        raise ValueError(f"{BACKEND_ENV}={v!r}: expected nccl or roce")
    return v


@dataclass(frozen=True)
class Settings:
    max_bytes: int = 256 * 1024
    timeout_s: float = 120.0
    hcas: int = 2
    blocks: int = 8
    threads: int = 512
    traffic_class: int = 0
    fallback: str = "nccl"
    cpu: int = -1
    hca_spec: str = ""
    stripe_kb: int = 0                    # patches/0460 (agreed): shards below this travel on one HCA
    inline_bytes: int = 0                 # patches/0460 (local): inline posts up to this many bytes
    lazy_cq: bool = False                 # patches/0460 (local)
    lean: bool = False                    # patches/0460 (local): release / acquire kernel ordering
    trace: int = 0                        # patches/0460 (local): timestamp ring entries (0: off)
    fast: bool = False                    # G14 (local): gather_fast_kernel
    pollers: int = 1                      # G14 (local): pollers a flag (fast only)
    stagger_ns: int = 150                 # G14 (local): their start stagger
    trace_host: bool = False              # G14 (local): the trace ring in pinned host memory (GLM53_TF_ROCE_TRACE_DUMP_S)

    def agreed(self) -> list[int]:
        """The integers both ranks must share (everything but the proxy's CPU and the device names)."""

        return [self.max_bytes, int(round(self.timeout_s * 1000)), self.hcas, self.blocks, self.threads,
                self.traffic_class, int(self.fallback == "error"), self.stripe_kb]


def _int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw, 0)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected an integer") from None
    if not lo <= v <= hi:
        raise ValueError(f"{name}={v}: expected {lo}..{hi}")
    return v


def settings() -> Settings:
    kb = _int("GLM53_TF_ROCE_MAX_KB", 256, 1, 65536)
    raw_t = os.environ.get("GLM53_TF_ROCE_TIMEOUT_S", "").strip()
    try:
        timeout = float(raw_t) if raw_t else 120.0
    except ValueError:
        raise ValueError(f"GLM53_TF_ROCE_TIMEOUT_S={raw_t!r}: expected seconds") from None
    if not 0.01 <= timeout <= 86400:
        raise ValueError(f"GLM53_TF_ROCE_TIMEOUT_S={timeout}: expected 0.01..86400")
    blocks = _int("GLM53_TF_ROCE_BLOCKS", 8, 1, 64)
    if blocks & (blocks - 1):
        raise ValueError(f"GLM53_TF_ROCE_BLOCKS={blocks}: expected a power of two")   # the arrival counters' modulus
    threads = _int("GLM53_TF_ROCE_THREADS", 512, 32, 1024)
    if threads % 32:
        raise ValueError(f"GLM53_TF_ROCE_THREADS={threads}: expected a multiple of 32")
    tc_name = "GLM53_TF_ROCE_TC" if os.environ.get("GLM53_TF_ROCE_TC", "").strip() else "NCCL_IB_TC"
    fallback = os.environ.get("GLM53_TF_ROCE_FALLBACK", "").strip().lower() or "nccl"
    if fallback not in ("nccl", "error"):
        raise ValueError(f"GLM53_TF_ROCE_FALLBACK={fallback!r}: expected nccl or error")
    trace = _int("GLM53_TF_ROCE_TRACE", 0, 0, 1 << 20)
    if trace & (trace - 1):
        raise ValueError(f"GLM53_TF_ROCE_TRACE={trace}: expected 0 or a power of two")
    return Settings(max_bytes=kb * 1024, timeout_s=timeout, hcas=_int("GLM53_TF_ROCE_HCAS", 2, 1, MAX_HCAS),
                    blocks=blocks, threads=threads, traffic_class=_int(tc_name, 0, 0, 255), fallback=fallback,
                    cpu=_int("GLM53_TF_ROCE_CPU", -1, -1, 4095), hca_spec=os.environ.get("GLM53_TF_ROCE_HCA", ""),
                    stripe_kb=_int("GLM53_TF_ROCE_STRIPE_KB", 0, 0, 65536),
                    inline_bytes=_int("GLM53_TF_ROCE_INLINE", 0, 0, 4096),
                    lazy_cq=bool(_int("GLM53_TF_ROCE_LAZY_CQ", 0, 0, 1)), lean=bool(_int("GLM53_TF_ROCE_LEAN", 0, 0, 1)),
                    trace=trace, fast=bool(_int("GLM53_TF_ROCE_FAST", 0, 0, 1)),
                    pollers=_int("GLM53_TF_ROCE_POLLERS", 1, 1, 8),
                    stagger_ns=_int("GLM53_TF_ROCE_STAGGER_NS", 150, 0, 100000),
                    trace_host=bool(trace) and _dump_period() > 0)


def _dump_period() -> float:
    """G14: ``GLM53_TF_ROCE_TRACE_DUMP_S`` (seconds; 0 = no dump thread) when ``GLM53_TF_ROCE_TRACE_DUMP`` is set."""

    if not os.environ.get("GLM53_TF_ROCE_TRACE_DUMP", "").strip():
        return 0.0
    raw = os.environ.get("GLM53_TF_ROCE_TRACE_DUMP_S", "").strip()
    try:
        v = float(raw) if raw else 0.0
    except ValueError:
        raise ValueError(f"GLM53_TF_ROCE_TRACE_DUMP_S={raw!r}: expected seconds") from None
    if v < 0 or v > 3600:
        raise ValueError(f"GLM53_TF_ROCE_TRACE_DUMP_S={v}: expected 0..3600")
    return v


def marker() -> Path | None:
    raw = os.environ.get("GLM53_TF_ROCE_MARK")
    if raw is None:
        return Path(DEFAULT_MARK) if Path(DEFAULT_MARK).parent.is_dir() else None
    return Path(raw) if raw.strip() else None


# -- HCAs and GIDs ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hca:
    name: str
    gid_index: int
    ipv4: str | None = None
    prefix: int = 24
    netdev: str | None = None

    def key(self) -> tuple:
        """What pairs this port with a peer's: its IPv4 subnet (else its name)."""

        if self.ipv4 is None:
            return ("name", self.name)
        ip = int.from_bytes(socket.inet_aton(self.ipv4), "big")
        mask = (0xFFFFFFFF << (32 - self.prefix)) & 0xFFFFFFFF
        return ("net", ip & mask, self.prefix)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def ipv4_of_gid(gid: str) -> str | None:
    """``0000:...:ffff:c633:640a`` -> ``198.51.100.10``; None for a GID that is not IPv4-mapped."""

    h = gid.replace(":", "").lower()
    if len(h) != 32 or h[:20] != "0" * 20 or h[20:24] != "ffff":
        return None
    return ".".join(str(int(h[24 + 2 * i:26 + 2 * i], 16)) for i in range(4))


def _prefix(netdev: str | None) -> int:
    """The IPv4 prefix length of ``netdev`` (SIOCGIFNETMASK), 24 when unknown."""

    if not netdev:
        return 24
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            res = fcntl.ioctl(s.fileno(), 0x891B, struct.pack("256s", netdev.encode()[:15]))
        return bin(int.from_bytes(res[20:24], "big")).count("1")
    except OSError:
        return 24


def parse_hca_spec(spec: str) -> list[tuple[str, int | None]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, gid = item.partition(":")
        try:
            out.append((name.strip(), int(gid) if gid.strip() else None))
        except ValueError:
            raise ValueError(f"GLM53_TF_ROCE_HCA: {item!r}: expected name or name:gid_index") from None
    return out


def detect(spec: str = "", root: str | None = None) -> list[Hca]:
    """Active RoCE ports with their RoCE v2 GID index (the lowest IPv4-mapped one; ``name:gid`` in ``spec`` forces
    it). ``spec`` (``GLM53_TF_ROCE_HCA``) restricts to the named devices, in its order."""

    wanted = parse_hca_spec(spec)
    base = Path(root or SYSFS)
    names = [n for n, _ in wanted] if wanted else sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    forced = dict(wanted)
    out = []
    for name in names:
        port = base / name / "ports" / "1"
        state = _read(port / "state")
        if state is None or "ACTIVE" not in state:
            if wanted:
                raise ValueError(f"GLM53_TF_ROCE_HCA: {name} port 1 is {state or 'missing'}, not ACTIVE")
            continue
        link = _read(port / "link_layer")
        if link is not None and link != "Ethernet":
            continue
        try:
            indices = sorted(int(x) for x in os.listdir(port / "gids"))
        except OSError:
            indices = []
        chosen = None
        for i in indices:
            gid = _read(port / "gids" / str(i))
            if gid is None:
                continue
            if forced.get(name) is not None and i != forced[name]:
                continue
            if forced.get(name) is None and _read(port / "gid_attrs" / "types" / str(i)) != "RoCE v2":
                continue
            ip = ipv4_of_gid(gid)
            if ip is None and forced.get(name) is None:
                continue
            netdev = _read(port / "gid_attrs" / "ndevs" / str(i))
            chosen = Hca(name, i, ip, _prefix(netdev) if ip else 24, netdev)
            break
        if chosen is None and forced.get(name) is not None:
            chosen = Hca(name, int(forced[name]))
        if chosen is None:
            if wanted:
                raise ValueError(f"GLM53_TF_ROCE_HCA: {name} has no IPv4-mapped RoCE v2 GID")
            continue
        out.append(chosen)
    return out


def pair(lists: list[list[Hca]], most: int) -> list[list[int]]:
    """Per rank, the indices of the HCAs to use, HCA h of every rank on one subnet (rank 0's order); at most
    ``most``. The same answer on every rank (a function of every rank's list)."""

    chosen: list[list[int]] = [[] for _ in lists]
    for i, h0 in enumerate(lists[0]):
        if len(chosen[0]) >= most:
            break
        picks = [i]
        for r in range(1, len(lists)):
            j = next((j for j, h in enumerate(lists[r]) if j not in chosen[r] and h.key() == h0.key()), None)
            if j is None:
                break
            picks.append(j)
        if len(picks) == len(lists):
            for r, j in enumerate(picks):
                chosen[r].append(j)
    return chosen


# -- the extension ----------------------------------------------------------------------------------------------------
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from tensorfold.cuda.build import load

        here = Path(__file__).parent
        _EXT = load(name="tensorfold_glm_roce_v4", sources=[str(here / "roce.cpp"), str(here / "roce.cu")],  # G14: v4
                    extra_cflags=["-O2"], extra_cuda_cflags=["-O3"], extra_ldflags=["-libverbs"], verbose=False)
    return _EXT


def _align(v: int, a: int) -> int:
    return (int(v) + a - 1) // a * a


def grid_blocks(nbytes: int, threads: int, most: int) -> int:
    """A power-of-two grid with about two 16-byte packs a thread (b12x's choice), at most ``most`` blocks."""

    packs = max(1, (int(nbytes) + PACK - 1) // PACK)
    need = max(1, (packs + 2 * threads - 1) // (2 * threads))
    return min(1 << (need - 1).bit_length(), most)


class Runtime:
    """This rank's pinned region, device counters, kernel launcher and RDMA proxy (``hcas``), or, for tests on one
    GPU, a loop-back thread that plays the peers (``loop_xor``: every peer's shard = this rank's XOR the key)."""

    def __init__(self, *, rank: int, world: int, hcas: list[Hca], s: Settings, loop_xor: int | None = None,
                 loop_stall_after: int = -1, n_hca: int | None = None, loop_late: bool = False) -> None:
        ext = _ext()
        self.ext, self.rank, self.world, self.s = ext, rank, world, s
        self.hcas = list(hcas)
        self.n_hca = len(self.hcas) if n_hca is None else int(n_hca)
        if not 1 <= self.n_hca <= MAX_HCAS:
            raise ValueError(f"roce: {self.n_hca} HCAs")
        self.slot_bytes = _align(max(s.max_bytes, PACK), SLOT_ALIGN)
        (self.recv_off, self.flag_off, self.send_off, self.ctrl_off, self.total, self.flag_stride,
         self.slots) = (int(v) for v in ext.layout(world, self.slot_bytes))
        self.host, self.dev = (int(v) for v in ext.alloc_pinned(self.total))
        self._freed = False
        self.proxy = None
        self.loop = None
        self.classes = s.blocks.bit_length()
        # epoch, stage arrivals per grid size, tail arrivals per grid size, poison
        self.counters = torch.zeros(2 + 2 * self.classes, dtype=torch.int32, device="cuda")
        base = self.counters.data_ptr()
        self._epoch_addr, self._poison_addr = base, base + 4 * (1 + 2 * self.classes)
        words = (ctypes.c_uint32 * CTRL_WORDS).from_address(self.host + self.ctrl_off)
        self.ctrl = np.frombuffer(words, dtype=np.uint32)
        nflag = world * self.slots * MAX_HCAS * self.flag_stride // 4
        self.flags = np.frombuffer((ctypes.c_uint32 * nflag).from_address(self.host + self.flag_off), dtype=np.uint32)
        d = self.dev
        self.stripe_min = stripe_min(s)                   # patches/0460
        self.trace_buf = torch.zeros(4 * s.trace, dtype=torch.int64, device="cuda") \
            if s.trace and not s.trace_host else None
        self.trace_host, self._trace_pin, trace_dev = None, None, 0       # G14: a host ring (rocedump's thread)
        if s.trace and s.trace_host:
            th, trace_dev = (int(v) for v in ext.alloc_pinned(32 * s.trace))
            self._trace_pin = th
            self.trace_host = np.frombuffer((ctypes.c_int64 * (4 * s.trace)).from_address(th), dtype=np.int64)
        elif self.trace_buf is not None:
            trace_dev = self.trace_buf.data_ptr()
        self.launcher = ext.Launcher(d + self.recv_off, d + self.flag_off, d + self.send_off, d + self.ctrl_off,
                                     self.slot_bytes, self._epoch_addr, self._poison_addr, world, rank, self.n_hca,
                                     self.flag_stride, self.slots, s.threads, self.stripe_min, bool(s.lean),
                                     trace_dev, int(s.trace), bool(s.fast), int(s.pollers),   # G14
                                     int(s.stagger_ns), bool(self.trace_host is not None))
        self.timeout_ns = int(s.timeout_s * 1e9)
        self.lock = threading.Lock()
        self.event = torch.cuda.Event()
        self._last: tuple | None = None           # (stream, capture id) of the last collective
        self._mbox = None                          # G14: the host mailbox (``mailbox``)
        self.ops = 0
        self._reported = False
        self.marking = True                        # a run-time failure leaves the marker (not the load-time probe)
        try:
            if loop_xor is not None:
                self.loop = ext.Loop(self.host, self.recv_off, self.flag_off, self.send_off, self.ctrl_off,
                                     self.slot_bytes, world, rank, self.n_hca, self.flag_stride, self.slots,
                                     int(loop_xor) & 0xFF, int(loop_stall_after), bool(loop_late), self.stripe_min)
            else:
                self.proxy = ext.Proxy(world, rank, [h.name for h in self.hcas], [h.gid_index for h in self.hcas],
                                       s.traffic_class, self.host, self.total, self.slot_bytes, self.stripe_min,
                                       int(s.inline_bytes), bool(s.lazy_cq), int(s.trace))
        except Exception:
            self._free()
            raise

    # -- setup
    def blob(self) -> bytes:
        return bytes(self.proxy.local_blob())

    def connect(self, blobs: list[bytes]) -> None:
        self.proxy.connect(b"".join(blobs))
        self.proxy.start(self.s.cpu)

    # -- the collective
    def _counter_addrs(self, blocks: int) -> tuple[int, int]:
        c = blocks.bit_length() - 1
        return self._epoch_addr + 4 * (1 + c), self._epoch_addr + 4 * (1 + self.classes + c)

    def _order(self) -> None:
        """One epoch, one doorbell, two slots: collectives must run in launch order even across streams. Eager, or
        both in one capture: a switch of stream waits for the previous stream (an event recorded there now covers
        the last collective). A capture starts after a device sync, so its first collective needs no edge."""

        cur = torch.cuda.current_stream()
        cid = int(self.ext.capture_id()) if torch.cuda.is_current_stream_capturing() else 0
        last = self._last
        if last is not None and last[0] != cur and last[1] == cid:
            self.event.record(last[0])
            cur.wait_event(self.event)
        self._last = (cur, cid)

    def gather(self, send: torch.Tensor, recv: torch.Tensor, timeout_ns: int | None = None) -> None:
        """recv [world x n] <- every rank's send [n], rank order (NCCL's all-gather), on the current stream."""

        nbytes = send.numel() * send.element_size()
        if recv.numel() * recv.element_size() != self.world * nbytes or recv.dtype != send.dtype:
            raise ValueError("roce all_gather: recv must hold world x send of the same dtype")
        if not (send.is_contiguous() and recv.is_contiguous() and send.is_cuda and recv.is_cuda):
            raise ValueError("roce all_gather: contiguous CUDA tensors only")
        if nbytes == 0:
            return
        with self.lock:
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                self.check()
            self._order()
            blocks = grid_blocks(nbytes, self.s.threads, self.s.blocks)
            stage, tail = self._counter_addrs(blocks)
            self.launcher.run(send.data_ptr(), recv.data_ptr(), nbytes, blocks, stage, tail,
                              self.timeout_ns if timeout_ns is None else int(timeout_ns))
            self.ops += 1

    # -- G14: the host mailbox (roce_msg.h; TF_DSV41_PLAN_LINK=rdma)
    def mailbox(self):
        """``ext.Mailbox`` over this runtime's pinned region: ``send(bytes, timeout_s) -> bool`` (one sender rank) and
        ``recv(src, spin_us, nap_us, fd, timeout_s) -> bytes``; the proxy (or the test loop) delivers the chunks."""

        if self._mbox is None:
            lay = [int(v) for v in self.ext.msg_layout(self.world, self.slot_bytes)]
            self._mbox = self.ext.Mailbox(self.host, self.ctrl_off, lay[5], self.world, self.rank)
        return self._mbox

    # -- health
    @property
    def failed(self) -> bool:
        return bool(self.ctrl[CTRL_FAILED]) or (self.proxy is not None and self.proxy.failed())

    def check(self) -> None:
        """Raise ``RoceError`` if a wait timed out or the proxy stopped on an error (two host memory reads). Reads no
        device memory and never synchronizes, so it is safe while a kernel is still running."""

        proxy_failed = self.proxy is not None and self.proxy.failed()
        if not self.ctrl[CTRL_FAILED] and not proxy_failed:
            return
        if getattr(self, "aborted", None):         # fail-fast's host poison (``abort``): not a transport failure
            raise RoceError(self.aborted)
        msg = self.diagnose()
        if not self._reported:
            self._reported = True
            _log(msg)
            mark = marker() if self.marking else None
            if mark is not None:
                try:
                    mark.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} rank {self.rank}: {msg}\n")
                except OSError:
                    pass
        raise RoceError(msg)

    def abort(self, reason: str, hold_s: float = 0.0) -> None:
        """Poison this runtime from the host because the PEER failed (DeepSeek-V4.1's ``failfast.py``): the failure
        word is set (``check`` and every later eager ``gather`` raise ``RoceError(reason)`` at once, no marker file:
        the transport is fine), and every peer flag of the newest staged sequence (the doorbell) is written to that
        sequence, so a kernel spinning on a peer that will never write returns now instead of after
        ``GLM53_TF_ROCE_TIMEOUT_S`` (120 s). Its output is garbage and is never used: the host raises on its next
        check. For ``hold_s`` seconds the flags keep following the doorbell (the fast kernel publishes the epoch
        without reading the failure word, so a graph replay launches the next sequence), then it returns. Host
        stores only (pinned memory): safe while a kernel runs, from any thread."""

        self.aborted = f"RoCE runtime aborted on rank {self.rank}: {reason}"
        self.marking = False
        self.ctrl[CTRL_FAILED] = 1
        end = time.monotonic() + max(0.0, float(hold_s))
        while True:
            seq = int(self.ctrl[CTRL_SEQ])
            for p in range(self.world):
                if p == self.rank:
                    continue
                for h in range(self.n_hca):
                    self.flags[self._flag_word(p, seq & 1, h)] = seq
            if time.monotonic() >= end:
                return
            time.sleep(0.001)

    def snapshot(self) -> dict:
        """The control record, every flag word per (peer, slot, HCA) and the proxy's counters, from host memory."""

        flags = {}
        for p in range(self.world):
            if p == self.rank:
                continue
            for slot in range(self.slots):
                for h in range(self.n_hca):
                    flags[f"{p}/{slot}/{h}"] = int(self.flags[self._flag_word(p, slot, h)])
        out = {"doorbell": int(self.ctrl[CTRL_SEQ]), "completed": int(self.ctrl[CTRL_COMPLETED]),
               "failed": int(self.ctrl[CTRL_FAILED]), "err_seq": int(self.ctrl[CTRL_ERR_SEQ]),
               "err_peer": int(self.ctrl[CTRL_ERR_PEER]), "err_hca": int(self.ctrl[CTRL_ERR_HCA]),
               "gpu_seen": int(self.ctrl[CTRL_ERR_SEEN]), "flags": flags, "ops": self.ops}
        watcher = self.proxy if self.proxy is not None else self.loop            # patches/0350
        if watcher is not None and hasattr(watcher, "watch"):
            w = [int(v) for v in watcher.watch()]
            out["watch"] = {"state": w[0], "seq": w[1], "peer": w[2], "hca": w[3], "host_at_fail": w[4],
                            "gpu_seen": w[5], "late_ms": round(w[6] / 1e6, 3)}
        if self.proxy is not None:
            st = [int(v) for v in self.proxy.stats()]
            out.update(ops_posted=st[0], writes_completed=st[1], proxy_last_seq=st[2],
                       per_hca=[{"writes": st[3 + 2 * h], "bytes": st[4 + 2 * h]} for h in range(self.n_hca)],
                       proxy_error=self.proxy.error())
            if hasattr(self.proxy, "stats2"):             # patches/0460
                s2 = [int(v) for v in self.proxy.stats2()]
                out.update(inline_posts=s2[0], single_hca_ops=s2[1], inline_cap=s2[2:])
        return out

    def _flag_word(self, peer: int, slot: int, hca: int) -> int:
        return ((peer * self.slots + slot) * self.n_hca + hca) * self.flag_stride // 4

    def diagnose(self) -> str:
        snap = self.snapshot()
        if self.proxy is not None and self.proxy.failed():
            return (f"RoCE proxy on rank {self.rank} stopped: {snap.get('proxy_error')} (doorbell "
                    f"{snap['doorbell']}, completed {snap['completed']}); the runtime is unusable")
        seq, peer, h = snap["err_seq"], snap["err_peer"], snap["err_hca"]
        seen = int(self.flags[self._flag_word(peer, seq & 1, h)]) if peer < self.world and h < self.n_hca else -1
        name = self.hcas[h].name if h < len(self.hcas) else f"HCA {h}"
        where = classify(seq, snap["gpu_seen"], seen, snap.get("watch"))[1]      # patches/0350
        posted = f", this rank's proxy posted up to {snap['proxy_last_seq']}" if "proxy_last_seq" in snap else ""
        return (f"RoCE all-gather on rank {self.rank} timed out after {self.s.timeout_s:g} s waiting for rank "
                f"{peer} on {name} at sequence {seq}: {where}; doorbell {snap['doorbell']}, completed "
                f"{snap['completed']}{posted}. The runtime is poisoned (later exchanges do nothing) and this step's "
                f"data are not trusted: restart both ranks (GLM53_TF_COMM_BACKEND=nccl avoids RoCE; "
                f"{marker() or 'GLM53_TF_ROCE_MARK'} makes the next start use NCCL)")

    # -- patches/0460: timestamps
    def trace_rows(self, seqs=None) -> list[dict]:
        """The trace ring after a synchronize: per op still in it, the kernel's globaltimer stamps (ns) and the proxy's
        CLOCK_REALTIME stamps (``trace_summary`` turns them into components)."""

        if self.trace_buf is None and self.trace_host is None:
            return []
        ring = self.s.trace
        if self.trace_host is not None:                 # G14: pinned host memory, no CUDA call
            k = self.trace_host.reshape(ring, 4).tolist()
        else:
            k = self.trace_buf.view(ring, 4).cpu().tolist()
        last = int(self.ctrl[CTRL_COMPLETED])
        seqs = range(max(1, last - ring + 1), last + 1) if seqs is None else seqs
        out = []
        for q in seqs:
            t0, bell, flag, end = k[q & (ring - 1)]
            row = {"seq": int(q), "start": t0, "bell": bell, "flag": flag, "end": end}
            if self.proxy is not None and hasattr(self.proxy, "trace"):
                row["seen"], row["posted"] = (int(v) for v in self.proxy.trace(int(q)))
            out.append(row)
        return out

    # -- teardown
    def _free(self) -> None:
        if not self._freed:
            self._freed = True
            self.ext.free_pinned(self.host)
            if self._trace_pin is not None:           # G14: a dump thread may be reading it: then it stays (128 KiB)
                self.trace_host = None
                if not getattr(self, "_trace_dumped", False):
                    self.ext.free_pinned(self._trace_pin)
                self._trace_pin = None

    def close(self, free: bool = True) -> None:
        """Stop the proxy (or loop) and release the queue pairs; ``free``: also the pinned region (only when no
        kernel can still use it: after a device sync)."""

        for x in (self.proxy, self.loop):
            if x is not None:
                x.destroy()
        self.proxy = self.loop = None
        if free:
            self._free()


def stripe_min(s: Settings) -> int:
    """patches/0460: the kernel's / proxy's ``stripe_min`` in (16-byte padded) bytes; 0 = always striped."""

    return int(s.stripe_kb) * 1024


def one_hca(padded: int, stripe_min_bytes: int, n_hca: int) -> bool:
    """roce_common.h's rule, for tests and the protocol model: does an op of ``padded`` bytes use one HCA?"""

    return stripe_min_bytes != 0 and padded < stripe_min_bytes and n_hca > 1


def _pct(v: list, q: float) -> float:
    if not v:
        return 0.0
    v = sorted(v)
    return float(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))])


def trace_summary(rows: list[dict], peer_rows: list[dict] | None = None) -> dict:
    """patches/0460: per component, median / p90 in microseconds over the traced ops of one rank:

    - ``stage``  kernel start -> doorbell (staging copy + fences);
    - ``wait``   doorbell -> the peer's flags seen (the peer's lateness + proxy + wire + NIC write + visibility);
    - ``copy``   flags seen -> kernel end (copy-out + tail);
    - ``total``  start -> end;
    - ``notice`` doorbell (GPU globaltimer) -> the proxy saw it (CPU CLOCK_REALTIME): meaningful only if the two
      clocks agree (on GB10 the driver keeps globaltimer on the host's clock; check that ``notice`` is small and
      positive), ``post`` the proxy's ibv_post_send calls.
    With ``peer_rows`` (the other rank's rows, same seqs): per op the smaller of the two ranks' waits is the
    transport (neither rank was waiting for a late peer), the difference is the skew (``transport`` / ``skew``)."""

    comp: dict[str, list] = {k: [] for k in ("stage", "wait", "copy", "total", "notice", "post")}
    by_seq = {}
    for r in rows:
        if not (r["start"] and r["bell"] and r["flag"] and r["end"]):
            continue
        comp["stage"].append((r["bell"] - r["start"]) / 1e3)
        comp["wait"].append((r["flag"] - r["bell"]) / 1e3)
        comp["copy"].append((r["end"] - r["flag"]) / 1e3)
        comp["total"].append((r["end"] - r["start"]) / 1e3)
        by_seq[r["seq"]] = (r["flag"] - r["bell"]) / 1e3
        if r.get("seen") and r.get("posted"):
            comp["notice"].append((r["seen"] - r["bell"]) / 1e3)
            comp["post"].append((r["posted"] - r["seen"]) / 1e3)
    if peer_rows is not None:
        comp["transport"], comp["skew"] = [], []
        for r in peer_rows:
            if r["seq"] in by_seq and r["bell"] and r["flag"]:
                a, b = by_seq[r["seq"]], (r["flag"] - r["bell"]) / 1e3
                comp["transport"].append(min(a, b))
                comp["skew"].append(abs(a - b))
    return {k: {"n": len(v), "p50_us": round(_pct(v, 0.5), 2), "p90_us": round(_pct(v, 0.9), 2)}
            for k, v in comp.items() if v}


def classify(seq: int, gpu_seen: int, host_now: int, watch: dict | None) -> tuple[str, str]:
    """patches/0350: (kind, sentence) for a wait that timed out at ``seq``: ``gpu_seen`` the kernel's last read of the
    flag, ``host_now`` the flag in host memory at the check, ``watch`` the proxy's record (``roce_watch.h``; None or
    state 0 when there is none). Kinds: not_seen, late, never, unknown (see the module doc)."""

    if watch and watch.get("state") and watch.get("seq") == seq:
        at = watch["host_at_fail"]
        if at == seq and gpu_seen != seq:
            return "not_seen", (f"the flag WAS in this host's memory when the wait failed while the GPU's last read "
                                f"returned {gpu_seen}: a GPU-visibility failure (sparkring #278's signature)")
        if watch["state"] == 2:
            return "late", (f"the flag arrived {watch['late_ms']:g} ms AFTER the wait failed (the GPU's last read "
                            f"{gpu_seen}, host memory {at} then): the peer was late or had not launched this "
                            f"collective, not a visibility problem")
        if at == seq:
            return "unknown", (f"the flag was in host memory at the failure and the GPU's last read also returned it "
                               f"({gpu_seen}): the wait gave up at its last look")
        return "never", (f"the flag never arrived (host memory held {at} at the failure, {host_now} now; the GPU's "
                         f"last read {gpu_seen})")
    if host_now == seq:
        return "unknown", (f"the flag is in this host's memory NOW (the GPU's last read returned {gpu_seen}); "
                           f"whether it arrived before the timeout is not known (no watch record)")
    return "never", f"the flag never arrived (host memory holds {host_now})"


COMMS: list = []                                # patches/0530: every RoceComm made in this process


class RoceComm:
    """The engine's communicator with the RoCE runtime beside NCCL: ``all_gather`` (control exchanges) stays on
    ``base``; ``all_gather_fast`` (the model's exchanges) goes over RoCE when one rank's shard is at most
    ``max_bytes`` (a decision of the size alone, so both ranks take the same path)."""

    def __init__(self, base, rt, max_bytes: int) -> None:
        self.base, self.rt, self.max_bytes = base, rt, int(max_bytes)
        self.rank, self.world = base.rank, base.world
        self.fast_ops = self.slow_ops = 0
        COMMS.append(self)                      # patches/0530: rocedump finds the runtime here

    def __getattr__(self, name):                   # store, lib, comm, ... of the NCCL communicator
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def all_gather(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        self.base.all_gather(send, recv)

    def all_gather_fast(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        n = send.numel() * send.element_size()
        if 0 < n <= self.max_bytes and send.is_contiguous() and recv.is_contiguous():
            self.rt.gather(send, recv)
            self.fast_ops += 1
        else:
            self.base.all_gather(send, recv)
            self.slow_ops += 1

    def barrier(self) -> None:
        self.base.barrier()
        self.rt.check()

    def check(self) -> None:
        self.rt.check()


# -- collective setup -------------------------------------------------------------------------------------------------
def _dev(base) -> str:
    return getattr(base, "device", "cuda")      # host-only tests pass a communicator on the CPU


def _gather_ints(base, values: list[int]) -> list[list[int]]:
    mine = torch.tensor(values, dtype=torch.int64, device=_dev(base))
    got = torch.empty((base.world * len(values),), dtype=torch.int64, device=_dev(base))
    base.all_gather(mine, got)
    flat = got.tolist()
    return [flat[r * len(values):(r + 1) * len(values)] for r in range(base.world)]


def exchange(base, obj) -> list:
    """Every rank's JSON-able ``obj`` in rank order, over ``base``'s all-gather."""

    data = json.dumps(obj).encode()
    lens = [v[0] for v in _gather_ints(base, [len(data)])]
    width = max(1, (max(lens) + 3) // 4)
    buf = np.zeros((width * 4,), dtype=np.uint8)
    buf[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    mine = torch.from_numpy(buf.view(np.int32).copy()).to(_dev(base))
    got = torch.empty((base.world * width,), dtype=torch.int32, device=_dev(base))
    base.all_gather(mine, got)
    raw = got.cpu().numpy().tobytes()
    return [json.loads(raw[r * width * 4:r * width * 4 + lens[r]]) for r in range(base.world)]


def _verdict(base, error: str | None, what: str) -> list:
    got = exchange(base, {"error": error})
    bad = [f"rank {r}: {g['error']}" for r, g in enumerate(got) if g.get("error")]
    if bad:
        raise SetupError(f"{what}: " + "; ".join(bad))
    return got


def pattern(rank: int, nbytes: int, salt: int) -> torch.Tensor:
    """Deterministic bytes a rank sends in the probe."""

    i = torch.arange(nbytes, dtype=torch.int64, device="cuda")
    return ((i * 131 + rank * 71 + salt * 29 + (i >> 8) * 7) & 0xFF).to(torch.uint8)


def probe(rt: Runtime, base, sizes=None, timeout_s: float = PROBE_TIMEOUT_S) -> float:
    """Gathers of several sizes (odd, unaligned, the largest slot) compared byte for byte with NCCL's result for the
    same inputs; returns the mean eager latency (us) of 16-KiB gathers. Raises on any difference or timeout."""

    sizes = sizes or [4, 7, 100, 16 * 1024, 16 * 1024 + 4, min(rt.s.max_bytes, 128 * 1024), rt.s.max_bytes]
    timeout_ns = int(timeout_s * 1e9)
    for salt, n in enumerate(sizes):
        off = (4 if n % 16 else 0) if n % 4 == 0 else 1     # unaligned views too (NCCL takes any pointer)
        src = torch.empty((n + off,), dtype=torch.uint8, device="cuda")
        src[off:] = pattern(rt.rank, n, salt)
        send = src[off:]
        mine = torch.empty((rt.world * n,), dtype=torch.uint8, device="cuda")
        ref = torch.empty_like(mine)
        rt.gather(send, mine, timeout_ns)
        base.all_gather(send, ref)
        torch.cuda.synchronize()
        rt.check()
        if not torch.equal(mine, ref):
            bad = int((mine != ref).nonzero()[0].item())
            raise RuntimeError(f"probe of {n} bytes: RoCE result differs from NCCL's at byte {bad}")
    x = pattern(rt.rank, 16 * 1024, 99)
    y = torch.empty((rt.world * x.numel(),), dtype=torch.uint8, device="cuda")
    for _ in range(8):
        rt.gather(x, y, timeout_ns)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(64):
        rt.gather(x, y, timeout_ns)
    torch.cuda.synchronize()
    rt.check()
    return (time.perf_counter() - t) / 64 * 1e6


def connect(base, s: Settings) -> RoceComm:
    """Collective: detect and pair the HCAs, open and connect the queue pairs, start the proxy, probe. Every rank
    raises ``SetupError`` (with every rank's reason) when any rank fails."""

    rank, world = base.rank, base.world
    try:
        mine = [h.__dict__ for h in detect(s.hca_spec)]
        err = None if mine else f"no ACTIVE RoCE port with an IPv4-mapped RoCE v2 GID under {SYSFS}"
    except Exception as exc:  # noqa: BLE001 - reported collectively
        mine, err = [], f"{type(exc).__name__}: {exc}"
    got = exchange(base, {"hcas": mine, "error": err})
    bad = [f"rank {r}: {g['error']}" for r, g in enumerate(got) if g.get("error")]
    if bad:
        raise SetupError("HCA detection: " + "; ".join(bad))
    lists = [[Hca(**h) for h in g["hcas"]] for g in got]
    chosen = pair(lists, s.hcas)
    if not chosen[0]:
        raise SetupError("no pair of RoCE ports on a common subnet: " +
                         "; ".join(f"rank {r}: {[(h.name, h.ipv4) for h in lst]}" for r, lst in enumerate(lists)))
    hcas = [lists[rank][j] for j in chosen[rank]]
    rt, err, blob = None, None, ""
    try:
        rt = Runtime(rank=rank, world=world, hcas=hcas, s=s)
        blob = rt.blob().hex()
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    try:
        got = exchange(base, {"blob": blob, "error": err})
        bad = [f"rank {r}: {g['error']}" for r, g in enumerate(got) if g.get("error")]
        if bad:
            raise SetupError("queue pairs: " + "; ".join(bad))
        err = None
        try:
            rt.connect([bytes.fromhex(g["blob"]) for g in got])
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        _verdict(base, err, "connect")
        err, us = None, 0.0
        rt.marking = False                         # a failed probe falls back now; it need not pin later starts
        try:
            us = probe(rt, base)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        _verdict(base, err, "probe")
        rt.marking = True
    except BaseException:
        if rt is not None:
            torch.cuda.synchronize()
            rt.close()
        raise
    if rank == 0:
        ports = ", ".join(f"{h.name} (GID {h.gid_index}, {h.ipv4})" for h in hcas)
        fast = f"; fast kernel, {s.pollers} poller(s)" if s.fast else ""          # G14
        _log(f"all-gathers of up to {s.max_bytes // 1024} KiB a rank over RoCE on {ports}; timeout "
             f"{s.timeout_s:g} s; probe {us:.1f} us eager at 16 KiB{fast}")
    comm = RoceComm(base, rt, s.max_bytes)
    from . import rocedump                      # G14: GLM53_TF_ROCE_TRACE_DUMP_S (off: nothing happens)

    rocedump.start_thread(rt)
    return comm


def select(base):
    """``GLM53_TF_COMM_BACKEND``: ``base`` (NCCL) or a ``RoceComm`` over it. Collective (both ranks call it at the same
    point); refuses to start when the ranks' settings differ."""

    want = backend()
    s = settings()
    mark = marker()
    marked = mark is not None and mark.exists()
    both = _gather_ints(base, [BACKENDS.index(want)] + s.agreed() + [int(marked)])
    if any(b[:-1] != both[0][:-1] for b in both):
        raise RuntimeError("the two ranks were started with different GLM53_TF_COMM_BACKEND / GLM53_TF_ROCE_* "
                           f"settings: {[b[:-1] for b in both]} (backend, max bytes, timeout ms, HCAs, blocks, "
                           "threads, traffic class, fallback=error)")
    if want == "nccl":
        return base
    if any(b[-1] for b in both):
        who = [r for r, b in enumerate(both) if b[-1]]
        _log(f"a RoCE failure marker is present on rank(s) {who} ({mark}): serving on NCCL; delete it to use RoCE")
        return base
    try:
        return connect(base, s)
    except SetupError as exc:
        if s.fallback == "error":
            raise RuntimeError(f"GLM53_TF_COMM_BACKEND=roce: setup failed ({exc}); GLM53_TF_ROCE_FALLBACK=error") \
                from None
        _log(f"setup failed, serving on NCCL: {exc}")
        return base
