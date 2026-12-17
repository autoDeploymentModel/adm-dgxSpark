# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Cross-op L2 prefetch of the next weight streamer's first bytes during a decode window's latency-bound stretches
(G10, ``TF_DSV41_L2PF``; default off until measured). GLM's patch 0460 (``glm5_next/spark/l2pf.py``), its kernels
reused as they are (``l2pf.cu``: ``cp.async.bulk.prefetch.L2`` a 32 KiB piece, a 1-4 CTA launch that holds no SM
for the transfer).

Why. A 1-row window (G9 nsys, rank 0) spends ~9 ms in kernels that leave DRAM idle (mHC site / finish, the RoCE
gathers and their wait, attention, norms, the router's glue) and ~11.5 ms in dense EXL3 launches that read their
weights cold at 157-201 GB/s against ~230 for a long stream (G9: the x group 5.7 MB in 36 us, o 10.5 MB in 57 us).
Here the next dense group's first bytes stream into the 24 MB L2 while the glue runs, on a side stream forked at the
site (it runs beside the main stream's next kernels, never in front of them; every window joins it before it
returns, so captured graphs hold no open fork):

``x``  after a block's MoE launches, before its exchange: the NEXT block's attention input group (x4 = wq_a + wkv +
       compressor, else x2), then the head of its q group (wq_b [+ the indexer's]). Window: the gather (+ the peer's
       wait) + the next block's mHC boundary, ~45-60 us.
``o``  after a block's q projections, before its attention core (RoPE, KV store, the indexer, ``_chunks`` /
       ``_merge``): wo_a's groups, then the head of wo_b. Window ~30 us (index layers ~120 us).
``f``  after a block's attention launches, before its exchange: the router's gate, then the shared expert's gate and
       up trellis (the routed experts are unknown until the router). Window ~45-60 us.

A site takes whole tensors in the order the next launch's programs read them, up to ``TF_DSV41_L2PF_MB`` (capped at
half the L2), the last one's first bytes.

Exactness: the prefetch kernels only read weights into L2 and write nothing; every model kernel runs with the same
arguments in the same stream order. L2 residency changes timing, never values (tests/cuda/test_dsv41_pdl_gpu.py:
replies with the knob on == off).

Knobs: ``TF_DSV41_L2PF`` 0 (default) | 1 / bulk | lines; ``TF_DSV41_L2PF_MB`` (8; <= 12); ``TF_DSV41_L2PF_SITES``
(x,o,f); ``TF_DSV41_L2PF_ROWS`` (16: wider windows skip every site); ``TF_DSV41_L2PF_CHUNK_KB`` (32).

G14 (the prefetch against the exchange beside it; every default = G10's behaviour). Sites ``x`` and ``f`` are forked
0.1 us before the window's RoCE exchange, and the whole site (12 MiB in prod) is requested at once: G14a measured the
exchange at 26.3 us beside it against 9.0 us without, ~0.2 ms a 1-row window on the critical path.
``TF_DSV41_L2PF_PACE_GBPS``  N > 0: those sites go through ``l2pace.cu``: pieces issued in order at N GB/s from
                             ``TF_DSV41_L2PF_PACE_CTAS`` (2) one-thread CTAs, so ~N x latency bytes are in flight, not the
                             site (bulk mode only). ``TF_DSV41_L2PF_PACE_SITES`` (x,f) names the paced sites
``TF_DSV41_L2PF_DELAY_US``   paced sites start this long after their fork (0): the exchange's stage goes first
``TF_DSV41_L2PF_AT``         before (default) | after: sites x / f fork right AFTER the next model exchange is enqueued
                             (``tensorfold.cuda.comm.AFTER_GATHER``) instead of before it: the prefetch then overlaps the
                             mHC boundary and the next launch, never the exchange (it also loses the exchange's wait)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch

ENV = "TF_DSV41_L2PF"
MODES = ("bulk", "lines")
SITES = ("x", "o", "f")
ALIGN = 16
L2_FALLBACK = 24 * 2**20                  # GB10


@dataclass(frozen=True)
class Settings:
    mode: str | None = None
    mb: float = 8.0
    sites: tuple = SITES
    rows: int = 16
    chunk_kb: int = 32
    pace_gbps: float = 0.0                   # G14: 0 = segments_kernel (all at once)
    pace_ctas: int = 2
    pace_sites: tuple = ("x", "f")
    delay_us: float = 0.0
    at: str = "before"                       # G14: before | after (sites x, f: fork after the next exchange)

    @property
    def on(self) -> bool:
        return self.mode is not None


def _num(env, name, default, lo, hi, kind=float):
    raw = str(env.get(name, "")).strip()
    if not raw:
        return default
    try:
        v = kind(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected a number") from None
    if not lo <= v <= hi:
        raise ValueError(f"{name}={v}: expected {lo}..{hi}")
    return v


def settings(env: dict | None = None) -> Settings:
    env = os.environ if env is None else env
    raw = str(env.get(ENV, "")).strip().lower()
    if raw in ("", "0", "off", "none", "false"):
        return Settings()
    mode = "bulk" if raw in ("1", "on", "true") else raw
    if mode not in MODES:
        raise ValueError(f"{ENV}={raw!r}: expected 0, 1, bulk or lines")
    sites_raw = str(env.get(ENV + "_SITES", "")).strip().lower()
    sites = SITES
    if sites_raw:
        sites = tuple(dict.fromkeys(s.strip() for s in sites_raw.split(",") if s.strip()))
        if not sites or any(s not in SITES for s in sites):
            raise ValueError(f"{ENV}_SITES={sites_raw!r}: expected a comma list of {', '.join(SITES)}")
    pace = float(_num(env, ENV + "_PACE_GBPS", 0.0, 0.0, 2000.0))
    if pace > 0 and mode != "bulk":
        raise ValueError(f"{ENV}_PACE_GBPS needs {ENV}=bulk (1)")
    psites_raw = str(env.get(ENV + "_PACE_SITES", "")).strip().lower()
    psites = ("x", "f")
    if psites_raw:
        psites = tuple(dict.fromkeys(x.strip() for x in psites_raw.split(",") if x.strip()))
        if not psites or any(x not in SITES for x in psites):
            raise ValueError(f"{ENV}_PACE_SITES={psites_raw!r}: expected a comma list of {', '.join(SITES)}")
    at = str(env.get(ENV + "_AT", "")).strip().lower() or "before"
    if at not in ("before", "after"):
        raise ValueError(f"{ENV}_AT={at!r}: expected before or after")
    return Settings(mode, float(_num(env, ENV + "_MB", 8.0, 0.0625, 12.0)), sites,
                    int(_num(env, ENV + "_ROWS", 16, 1, 4096, int)),
                    int(_num(env, ENV + "_CHUNK_KB", 32, 1, 1024, int)), pace,
                    int(_num(env, ENV + "_PACE_CTAS", 2, 1, 64, int)), psites,
                    float(_num(env, ENV + "_DELAY_US", 0.0, 0.0, 1000.0)), at)


# -- plans ------------------------------------------------------------------------------------------------------------
def _span(t, left: int):
    """(address, bytes) of the first ``left`` bytes of tensor t, 16-byte aligned start, a multiple of 16; or None."""

    if not isinstance(t, torch.Tensor) or not t.is_contiguous() or t.numel() == 0:
        return None
    start = t.data_ptr()
    end = start + t.numel() * t.element_size()
    a = -(-start // ALIGN) * ALIGN
    n = min(left, end - a) // ALIGN * ALIGN
    return (a, n) if n > 0 else None


def take(tensors: list, budget: int) -> list[tuple[int, int]]:
    """Spans of ``tensors`` in order (each whole, the last one's head), ``budget`` bytes in all."""

    out, left = [], int(budget)
    for t in tensors:
        if left < ALIGN:
            break
        s = _span(t, left)
        if s is not None:
            out.append(s)
            left -= s[1]
    return out


def _lin_tensors(lins) -> list:
    """An x3seg group's reads in its programs' order: every segment's small vectors first (read by every program),
    then the trellis words segment by segment."""

    lins = [x for x in lins if x is not None]
    return [v for x in lins for v in (x.suh, x.svh)] + [x.words for x in lins]


def site_tensors(blk, nxt, site: str) -> list:
    """What the launches after ``site`` of block ``blk`` read first (``nxt``: the block after it, for ``x``)."""

    from . import fused_proj as FP

    if site == "x":
        g = getattr(nxt, "fused", None) if nxt is not None else None
        if g is None:
            return []
        x = g.x4 if g.x4 is not None else g.x2
        q = g.q.lins if g.q is not None else [FP.lin_of(nxt.attn.wq_b)]
        return _lin_tensors(x.lins) + _lin_tensors(q)
    if site == "o":
        g = getattr(blk, "fused", None)
        o = g.o.lins if g is not None and g.o is not None else [FP.lin_of(w) for w in blk.attn.wo_a]
        return _lin_tensors(o) + _lin_tensors([FP.lin_of(blk.attn.wo_b)])
    if site == "f":
        m = getattr(blk, "moe", None)
        out = [getattr(m, "gate", None)]
        ex = getattr(getattr(m, "block", None), "ex", None)
        keep = getattr(ex, "keep", None)
        if ex is not None and keep and len(keep) == 3 * ex.count:      # prepare(): gate E, up E, down E trellises
            out += [keep[ex.count - 1], keep[2 * ex.count - 1]]      # the shared expert: the last entry
        return out
    raise ValueError(site)


# -- the prefetcher ---------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _ext():
    from tensorfold.cuda.build import load

    glm = Path(__file__).resolve().parents[2] / "glm5_next" / "spark"
    return load(name="tf_dsv41_l2pf_v1", sources=[str(glm / "l2pf.cpp"), str(glm / "l2pf.cu")],
                extra_cflags=["-O2"], extra_cuda_cflags=["-O3"], verbose=False)


@lru_cache(maxsize=1)
def _pace_ext():
    """G14: ``l2pace.cu`` (TF_DSV41_L2PF_PACE_GBPS)."""

    from tensorfold.cuda.build import load

    here = Path(__file__).resolve().parent
    return load(name="tf_dsv41_l2pace_v1", sources=[str(here / "l2pace.cpp"), str(here / "l2pace.cu")],
                extra_cflags=["-O2"], extra_cuda_cflags=["-O3"], verbose=False)


def pace_args(s: Settings, chunk: int) -> tuple[int, int]:
    """(ns between two pieces over all CTAs, start delay ns) of a paced site: chunk bytes at pace_gbps (1 GB/s = 1
    byte a ns)."""

    return max(1, int(round(chunk / s.pace_gbps))), int(round(s.delay_us * 1e3))


AFTER_SITES = ("x", "f")                 # G14: the sites forked just before an exchange


@dataclass
class Stats:
    launches: int = 0
    paced: int = 0                                   # G14: launches through l2pace.cu
    deferred: int = 0                                # G14: TF_DSV41_L2PF_AT=after forks fired by an exchange
    dropped: int = 0                                 # G14: deferred sites no exchange followed before the join
    skipped_rows: int = 0
    by_site: dict = field(default_factory=dict)      # planned bytes a site kind, all blocks


class Prefetcher:
    THREADS = 128

    def __init__(self, blocks: list, device, s: Settings) -> None:
        props = torch.cuda.get_device_properties(device)
        l2 = int(getattr(props, "L2_cache_size", 0) or 0) or L2_FALLBACK
        self.s, self.sms, self.chunk = s, int(props.multi_processor_count), s.chunk_kb * 1024
        self.budget = min(int(s.mb * 2**20), l2 // 2)
        self.stats = Stats()
        self.tables: dict = {}
        self.bytes: dict = {}
        for i, blk in enumerate(blocks):
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            for site in s.sites:
                spans = take(site_tensors(blk, nxt, site), self.budget)
                if spans:
                    self.tables[(id(blk), site)] = torch.tensor(spans, dtype=torch.int64, device=device).view(-1, 2)
                    nb = sum(b for _, b in spans)
                    self.bytes[(id(blk), site)] = nb
                    self.stats.by_site[site] = self.stats.by_site.get(site, 0) + nb
        self.ext = _ext()
        self.pace = _pace_ext() if s.pace_gbps > 0 else None          # G14
        self.side = torch.cuda.Stream(device=device)
        self.pending = False
        self._cap = False
        self.deferred = None                                          # G14: (blk, site) waiting for the next exchange
        if s.at == "after":
            import weakref

            from tensorfold.cuda import comm as C

            ref = weakref.WeakMethod(self.fire_deferred)
            C.AFTER_GATHER.append(lambda: (lambda m: m() if m is not None else None)(ref()))

    def mark(self, blk, site: str, rows: int) -> None:
        """Site ``site`` of ``blk`` reached with ``rows`` rows: fork the side stream here and prefetch its plan."""

        table = self.tables.get((id(blk), site))
        if table is None:
            return
        if rows > self.s.rows:
            self.stats.skipped_rows += 1
            return
        if self.s.at == "after" and site in AFTER_SITES:
            if self.deferred is not None:
                self.stats.dropped += 1
            self.deferred = (blk, site)                  # forked by the next exchange (fire_deferred)
            return
        self._launch(blk, site, table)

    def fire_deferred(self) -> None:
        """G14 (TF_DSV41_L2PF_AT=after): a model exchange was just enqueued on the current stream: fork the deferred
        site here, so the side stream starts after the exchange kernel in stream order."""

        if self.deferred is None:
            return
        blk, site = self.deferred
        self.deferred = None
        self.stats.deferred += 1
        self._launch(blk, site, self.tables[(id(blk), site)])

    def _launch(self, blk, site: str, table) -> None:
        cur = torch.cuda.current_stream()
        cap = torch.cuda.is_current_stream_capturing()
        if self.pending and cap != self._cap:
            self.pending = False                          # an eager fork never joins a capture (and vice versa)
        self.side.wait_stream(cur)
        self._cap, self.pending = cap, True
        if self.pace is not None and site in self.s.pace_sites:            # G14
            ns, delay = pace_args(self.s, self.chunk)
            with torch.cuda.stream(self.side):
                self.pace.paced(table, self.s.pace_ctas, self.chunk, ns, delay)
            self.stats.paced += 1
            self.stats.launches += 1
            return
        pieces = -(-self.bytes[(id(blk), site)] // (self.chunk if self.s.mode == "bulk" else 128))
        grid = max(1, min(self.sms, -(-pieces // self.THREADS)))
        with torch.cuda.stream(self.side):
            self.ext.segments(table, grid, self.THREADS, self.chunk, self.s.mode == "bulk")
        self.stats.launches += 1

    def join(self) -> None:
        if self.deferred is not None:                    # G14: no exchange came: the prefetch would be too late
            self.deferred = None
            self.stats.dropped += 1
        if self.pending:
            if torch.cuda.is_current_stream_capturing() == self._cap:
                torch.cuda.current_stream().wait_stream(self.side)
            self.pending = False


def install(blocks: list, device) -> Prefetcher | None:
    """At forward build (before any capture): a prefetcher on every block (``blk.l2pf``) when ``TF_DSV41_L2PF`` is on
    and the device is CUDA; else None and nothing changes."""

    s = settings()
    dev = torch.device(device)
    if not s.on or dev.type != "cuda" or not torch.cuda.is_available():
        return None
    pf = Prefetcher(blocks, dev, s)
    for blk in blocks:
        blk.l2pf = pf
    kinds = ", ".join(f"{k} {v / 2**20:.1f} MiB" for k, v in sorted(pf.stats.by_site.items()))
    g14 = ""
    if s.pace_gbps > 0:
        g14 += f"; sites {','.join(s.pace_sites)} paced at {s.pace_gbps:g} GB/s over {s.pace_ctas} CTA(s), delay {s.delay_us:g} us"
    if s.at == "after":
        g14 += "; sites x,f fork after the next exchange"
    print(f"[dsv41] l2pf: {s.mode}, {pf.budget / 2**20:g} MiB a site, sites {','.join(s.sites)} ({kinds}); windows "
          f"<= {s.rows} rows{g14}", flush=True)
    return pf


def mark(blk, site: str, rows: int) -> None:
    """The forward's hook (off: one attribute lookup)."""

    pf = getattr(blk, "l2pf", None)
    if pf is not None:
        pf.mark(blk, site, rows)


def join(blocks: list) -> None:
    pf = getattr(blocks[0], "l2pf", None) if blocks else None
    if pf is not None:
        pf.join()


__all__ = ["ENV", "SITES", "Prefetcher", "Settings", "install", "join", "mark", "settings", "site_tensors", "take"]
