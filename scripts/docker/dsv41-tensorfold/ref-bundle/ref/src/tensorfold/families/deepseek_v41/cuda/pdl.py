# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Programmatic dependent launch in the decode path (G10, ``TF_DSV41_PDL``; default off until measured).

Why. A 1-row verify window replays ~1,600 kernels (G9 nsys, rank 0). Each pays a launch / ramp / drain whatever its
work: the floor of a 1-CTA kernel is ~0.8 us, ~0.13 us more between kernels, and a weight streamer's first bytes
arrive a DRAM round trip after its CTAs start (the dense EXL3 launches fit ``~10 us + bytes / ~220 GB/s``).
With PDL (sm_90+; GB10 is sm_121) a kernel launched with ``cudaLaunchAttributeProgrammaticStreamSerialization``
may start while its predecessor runs: its CTAs run up to ``griddepcontrol.wait`` (which returns once every
prerequisite grid has completed and flushed its memory), so its prologue -- for a weight streamer its first weight
tiles -- overlaps the predecessor's tail. A primary's ``griddepcontrol.launch_dependents`` lets the dependent launch
before the primary's CTAs exit (the dependent launches once every primary CTA triggered or exited, so it can never
take the SM slots of a primary CTA that has not started).

Exactness: PDL only moves time. Every kernel computes the same values from the same inputs: before its wait a
dependent reads only weights (constant for the life of the engine) and kernel parameters, and writes nothing; after
the wait it sees every earlier kernel's writes. The rules every PDL kernel here keeps:

1. **Wait before any dependent access**, in every CTA (or at least one CTA, so the grid cannot complete before its
   predecessor: the chain stays transitive). Nothing is stored before the wait.
2. **Trigger only after the wait**: so a dependent's pre-wait reads (weights) never overlap a kernel two back that has
   not completed, and a dependent never starts before its grand-predecessor completed.
3. Off (``TF_DSV41_PDL=0``) the launches carry no attribute and the Triton kernels compile without the wait (a
   ``PDL`` constexpr): today's binaries and graphs. ``griddepcontrol.wait`` without the attribute is a no-op anyway.
4. x3ld (``expert_loads``) reads the grouping (written by upstream's ``group`` kernel) before its wait: safe because
   the launch right before each grouped launch is upstream's plain ``rot_in`` / ``gateup_epilogue`` (which completes
   only after ``group``). Those two must stay plain launches.

All of it is graph-capturable (CUDA 12.3+ records programmatic edges); a memcpy / event node between two kernels
simply makes the edge a full one.

Knob ``TF_DSV41_PDL``: ``0`` (default) | ``1`` / ``all`` | a comma list of parts:

``seg``      x3seg's ``seg_rot_in`` / ``seg_linear`` (the fused x / q / o groups): the first k step of weight words
             before the wait, the trigger after the k loop (the reduction / epilogue overlaps the next launch's ramp)
``single``   the unfused EXL3 linears (wo_b, wq_b of non-index layers, the head, Engram's wkv, the indexer's wk, the
             drafter) as 1-segment x3seg launches (upstream's programs, upstream's bits) so they get ``seg``'s PDL
``experts``  x3ld's grouped launches (= ``TF_DSV41_EXPERT_LOADS_PDL=1``: its prologue before the wait)
``triton``   the Triton glue on our side of the window (norms, RoPE, attention, compressor stores, Engram fuse, the
             indexer's float64 projection): wait + trigger at the top of every program

``TF_DSV41_PDL`` is read at each launch (graphs capture what was on at capture time), so tests can capture an on and
an off graph in one process.

**Not with ``TF_DSV41_DENSE_V3=1``** (G14). The engine's windows with PDL on are not bit for bit those with PDL off
once DENSE_V3 is on (``test_engine_windows_pdl_l2pf_on_equals_off``: PDL alone with DENSE_V3 fails, L2PF alone with
all of prod's levers passes; it fails on prod's 767ad9f too). Production runs PDL=0 (G10: no gain), so the boot
refuses the pair (``check``, called by the engine and the forward before anything is built) rather than serve
replies that differ from serial decoding. Any non-zero ``TF_DSV41_PDL`` counts: which part breaks is not known yet.
"""

from __future__ import annotations

import os
from functools import cache, lru_cache

ENV = "TF_DSV41_PDL"
DENSE_V3 = "TF_DSV41_DENSE_V3"          # dense3.ENV (not imported here: dense3 pulls in torch and the EXL3 extension)
PARTS = ("seg", "single", "experts", "triton")
OFF = ("", "0", "off", "false", "no", "none")


@lru_cache(maxsize=16)
def parse(raw: str | None) -> frozenset:
    """The parts a ``TF_DSV41_PDL`` value turns on; a bad value refuses to start rather than running something else."""

    v = (raw or "").strip().lower()
    if v in OFF:
        return frozenset()
    if v in ("1", "all", "on", "true", "yes"):
        return frozenset(PARTS)
    parts = [p.strip() for p in v.split(",") if p.strip()]
    bad = [p for p in parts if p not in PARTS]
    if bad or not parts:
        raise ValueError(f"{ENV}={raw!r}: expected 0, 1 / all or a comma list of {', '.join(PARTS)}")
    return frozenset(parts)


def parts(env: dict | None = None) -> frozenset:
    return parse((os.environ if env is None else env).get(ENV))


def check(env: dict | None = None) -> frozenset:
    """At boot: the parts on (``parse``), refusing ``TF_DSV41_PDL`` != 0 together with ``TF_DSV41_DENSE_V3=1``
    (not bit-exact, G14: see the module notes)."""

    env = os.environ if env is None else env
    on = parse(env.get(ENV))
    if on and str(env.get(DENSE_V3, "0")).strip() == "1":
        raise ValueError(f"{ENV}={env.get(ENV)!r} with {DENSE_V3}=1: programmatic dependent launch is not bit-exact "
                         f"with the dense v3 linears (G14: the engine's windows differ from PDL=0's), so this pair "
                         f"refuses to start. Production runs {ENV}=0; set {ENV}=0 (or {DENSE_V3}=0 to study PDL).")
    return on


@cache
def capable(device: int = 0) -> bool:
    """sm_90+ (programmatic dependent launch and ``griddepcontrol``)."""

    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 9


def on(part: str, device: int | None = None, env: dict | None = None) -> bool:
    """Whether ``part`` launches as programmatic dependents now (knob and device)."""

    if part not in PARTS:
        raise ValueError(f"pdl.on: unknown part {part!r}")
    if part not in parts(env):
        return False
    import torch

    return capable(torch.cuda.current_device() if device is None else int(device))


@lru_cache(maxsize=1)
def triton_ok() -> bool:
    """This Triton has ``launch_pdl`` (a CUDA launch option) and ``gdc_wait`` / ``gdc_launch_dependents``."""

    try:
        from triton.backends.nvidia.compiler import CUDAOptions
        from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait  # noqa: F401
    except ImportError:
        return False
    return "launch_pdl" in getattr(CUDAOptions, "__dataclass_fields__", {})


def triton_kw(device: int | None = None) -> dict:
    """Launch keywords of a PDL-aware Triton kernel: ``PDL`` (its constexpr: wait + trigger compiled in) and
    ``launch_pdl`` (the attribute), both on or both off. Off: ``{"PDL": False}``, the kernel's off binary."""

    if os.environ.get("TRITON_INTERPRET") == "1" or not triton_ok() or not on("triton", device):
        return {"PDL": False}
    return {"PDL": True, "launch_pdl": True}


def prebuild(roots: list, depth: int = 4) -> int:
    """With the part ``single`` on: build ``fused_proj.single`` for every EXL3 linear reachable from ``roots`` (blocks,
    the head) now, eagerly, so no 1-segment launch is first built inside a graph capture (``single`` refuses to build
    there and the matrix keeps upstream's launch in that graph). Returns how many were built."""

    if "single" not in parts():
        return 0
    from . import fused_proj as FP

    seen, built = set(), 0

    def walk(o, d):
        nonlocal built
        if o is None or id(o) in seen or d < 0 or isinstance(o, (str, bytes, int, float)):
            return
        seen.add(id(o))
        lin = getattr(o, "lin", None)
        if lin is not None and hasattr(lin, "words"):
            built += FP.single(lin) is not None
            return
        if isinstance(o, (list, tuple)):
            for x in o:
                walk(x, d - 1)
        elif hasattr(o, "__dict__") and not hasattr(o, "data_ptr"):
            for x in vars(o).values():
                walk(x, d - 1)

    for r in roots:
        walk(r, depth)
    return built


try:                                    # the Triton device functions (no-ops when the kernel is not a PDL launch)
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
except ImportError:                     # pragma: no cover - an older Triton: PDL never on (triton_ok() is False)
    gdc_wait = gdc_launch_dependents = None


__all__ = ["DENSE_V3", "ENV", "PARTS", "capable", "check", "gdc_launch_dependents", "gdc_wait", "on", "parse", "parts", "prebuild",
           "triton_kw", "triton_ok"]
