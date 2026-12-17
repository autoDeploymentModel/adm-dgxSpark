# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""G16 ``TF_DSV41_PF_XOVL``: a prefill segment's two exchanges a block overlapped with compute, by row halves.

Today, per block of a 2,048-row segment: ``wo_b`` (all rows) -> all-gather (21 MB a rank bf16; 42 MB fp32 under the
strict receipt) -> the mHC boundary (all rows) -> the MoE (all rows) -> all-gather -> the next boundary. Nothing runs
while an exchange is on the wire: G5's nsys has ~1.0-1.5 ms a 21 MB gather, ~2.2 ms a 42 MB one, 80 a full-prefill
segment (~88 ms of ~2.1 s with bf16 partials, ~180 ms strict).

Here the rows of every prefill exchange go in two halves on a side stream:

- attention: ``wo_b`` over rows [0, h) -> its gather starts (side stream) while ``wo_b`` runs over [h, n) -> the
  second gather starts; the boundary runs over [0, h) as soon as the first gather lands (it overlaps the second),
  then over [h, n);
- MoE: the partial (all rows: the routed experts read every expert once a segment, so they never split) is sent in
  two halves the same way; the next block's boundary (or the Engram post, or the final post) runs its rows [0, h)
  under the second half's gather.

Exact: ``wo_b`` (``exl3.prefill`` GEMM: tiles fixed by the shape, rows independent), the mHC boundary / post / final
(rows independent, any row range: tested), and the exchange (a copy) give each row the same bits whatever the split;
the ranks issue the same gathers in the same order (one side stream, in program order), so the collectives stay
paired. On the CPU (the TP thread tests) the halves run in order without streams: the same values.

The NCCL kernel of a 21 MB RING_LL all-gather is 64 CTAs with ~98 KB of shared memory each (G5's trace): beside
compute it would hold whole SMs, so the window runs this with ``NCCL_MAX_NCHANNELS=4 NCCL_PROTO=Simple``
(g16prefill.sh ``xovl``; ``nccl4`` measures those words alone).

Expected (one rank, 2,048 rows): an exchange hides behind ``wo_b``'s second half (~0.7 ms) and the boundary's first
half (~0.7-1.5 ms): ~-0.8 to -1.0 ms an exchange with bf16 partials (-60 to -80 ms a full segment, +3-4%), ~-1.5 to
-1.8 ms strict (-120 to -140 ms, +6-7%), before SM contention. Knobs: ``TF_DSV41_PF_XOVL`` (0 / 1),
``TF_DSV41_PF_XOVL_ROWS`` (512: the fewest rows a segment splits).
"""

from __future__ import annotations

import copy
import os

import torch


def enabled() -> bool:
    return (os.environ.get("TF_DSV41_PF_XOVL", "").strip() or "0") not in ("0", "off", "no", "false")


def min_rows() -> int:
    n = int(os.environ.get("TF_DSV41_PF_XOVL_ROWS", "").strip() or 512)
    if n < 32:
        raise ValueError(f"TF_DSV41_PF_XOVL_ROWS={n}: at least 32")
    return n


def active(fw, n: int) -> bool:
    """A prefill segment of the forward ``fw`` (``n`` rows) that splits its exchanges."""

    from . import prefill_mm as PM

    # each half stays a prefill exchange (> ``chunk`` rows): a decode-sized one would reuse the forward's two
    # persistent receive buffers, which a side-stream gather must not share with the main stream
    return enabled() and fw.world > 1 and (n // 2) // 16 * 16 > fw.chunk and n >= min_rows() and PM.active()


def spans(n: int) -> list[tuple[int, int]]:
    """Two row halves, the first a multiple of 16 rows (whole tiles for the 16 / 64 / 128-row kernels)."""

    h = max(16, (n // 2) // 16 * 16)
    return [(0, h), (h, n)]


_SIDE: dict = {}


def _side(device) -> torch.cuda.Stream:
    key = str(device)
    s = _SIDE.get(key)
    if s is None:
        s = _SIDE[key] = torch.cuda.Stream(device=device)
    return s


class Split:
    """One exchange's halves: ``send(a, b, part)`` gathers rows [a, b) (on the side stream on CUDA), ``wait(i)``
    makes the current stream wait for half i; ``parts[i]`` is half i's gathered [W, b - a, D]."""

    def __init__(self, fw, n: int) -> None:
        self.fw, self.n = fw, n
        self.spans: list[tuple[int, int]] = []
        self.parts: list[torch.Tensor] = []
        self.done: list = []

    @staticmethod
    def spans_of(n: int) -> list[tuple[int, int]]:
        return spans(n)

    def send(self, a: int, b: int, part: torch.Tensor) -> None:
        if part.shape[0] != b - a:
            raise ValueError(f"xovl: a [{a}, {b}) half with {part.shape[0]} rows")
        if not part.is_cuda:
            self.spans.append((a, b))
            self.parts.append(self.fw.gather_partials(part))
            self.done.append(None)
            return
        cur = torch.cuda.current_stream(part.device)
        side = _side(part.device)
        ready = torch.cuda.Event()
        ready.record(cur)
        with torch.cuda.stream(side):
            side.wait_event(ready)
            got = self.fw.gather_partials(part)
            fin = torch.cuda.Event()
            fin.record(side)
        part.record_stream(side)            # the caching allocator: part lives until the side stream used it
        got.record_stream(cur)              # and the gathered rows until the main stream has read them
        self.spans.append((a, b))
        self.parts.append(got)
        self.done.append(fin)

    def wait(self, i: int) -> None:
        if self.done[i] is not None:
            torch.cuda.current_stream(self.parts[i].device).wait_event(self.done[i])


def coefs_view(c, a: int, b: int):
    """The coefficient sets of rows [a, b) (views: the boundary writes the caller's rows)."""

    return type(c)(b - a, c.pre.device, pre=c.pre[a:b], post=c.post[a:b], comb=c.comb[a:b])


def scratch_view(s, a: int, b: int):
    v = copy.copy(s)
    v.rows = b - a
    if hasattr(s, "part"):
        v.part = s.part[a:b]
    v.c = s.c[a:b]
    return v


def _rows(t, a: int, b: int):
    return None if t is None else t[a:b]


def boundary(ops, x, xout, sp: Split, prev, hc, norm_w, out, coefs, scratch, tap=None) -> None:
    """``ops.boundary`` half by half, each after its gather landed."""

    for i, (a, b) in enumerate(sp.spans):
        sp.wait(i)
        ops.boundary(x[a:b], xout[a:b], sp.parts[i], coefs_view(prev, a, b), hc, norm_w, out[a:b],
                     coefs_view(coefs, a, b), scratch_view(scratch, a, b), _rows(tap, a, b))


def post_only(ops, x, xout, sp: Split, prev, tap=None) -> None:
    for i, (a, b) in enumerate(sp.spans):
        sp.wait(i)
        ops.post_only(x[a:b], xout[a:b], sp.parts[i], coefs_view(prev, a, b), _rows(tap, a, b))


def final(ops, x, xout, sp: Split, prev, norm_w, out, scratch, tap=None) -> None:
    for i, (a, b) in enumerate(sp.spans):
        sp.wait(i)
        ops.final(x[a:b], xout[a:b], sp.parts[i], coefs_view(prev, a, b), norm_w, out[a:b],
                  scratch_view(scratch, a, b), _rows(tap, a, b))


__all__ = ["Split", "active", "boundary", "coefs_view", "enabled", "final", "min_rows", "post_only",
           "scratch_view", "spans"]
