# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Dynamic routed-expert pruning (G9 lever ``prune``): after the router's top-k, drop the routed experts that carry
little of a row's weight, so a verify window reads fewer expert bytes. Decode is bound by those bytes (G9: a second
verify row brings ~5-6 new experts a layer, ~5 ms; experts are 59% of a 2-stream joint window).

A row's routed weights w_0..w_{K-1} (the router's fp32 ``1.5 s_i / sum s``, slot = pick order) give fractions
f_i = w_i / sum_j w_j. By f descending (ties: the lower slot first) a row keeps the shortest prefix that

- reaches the cumulative mass ``TOPP`` (a slot is kept while the mass before it is < TOPP), and
- holds only fractions >= ``MIN_W`` (a fraction of the routed mass, not of the x 1.5 weights),

but never fewer than ``MIN_K`` slots. If every slot is kept the row is untouched (bit for bit the router's).
Otherwise the kept weights are either left at their router values (``TF_DSV41_EXPERT_RENORM=orig``, the default:
normalized by the ORIGINAL top-6 mass, so the output shrinks by the dropped mass instead of inflating the survivors;
Training-Free Halving, arXiv 2609.04575: top-8 -> 4 costs 0.35 MMLU this way vs 4.65 rescaled) or renormalized the
router's way (``kept``: w_i' = 1.5 (w_i / sum_kept w), the sum in slot order), and a dropped slot gets weight 0 and an id that groups to nothing:

- decode / verify windows and exact prefill (``experts.routed``): the table size ``ex.count`` (past the shared
  expert). Upstream's ``group`` kernel counts only ids < E, so the expert is never a group member: no trellis read by
  ``grouped_kernel`` / x3ld / x3pf (their grids exit at ``u >= ucount``), no rot_in / epilogue program for the pair.
  ``down_combine`` then adds 0 x the pair's stale ``y`` (the scratch's own buffer, finite values only: upstream's
  prefill_moe already relies on this for its masked shared slot);
- fast prefill (``prefill_moe``: x3gm / x3tc read ``suh`` at the pick unguarded and alias ``y`` into raw scratch):
  ``dup``: the row's top kept expert, weight 0. That expert is read for the row anyway, so no byte is added; its
  extra member row is compute only and contributes exactly 0.

The shared expert's slot (after the K routed slots) is never touched. Row-invariant: a row's kept set and weights
are a function of its own (pick, wts) only, in fixed sequential order (no reduction tree across rows or slots), so
batched == alone, drafted == serial and decode rows == exact-prefill rows (when both prune) hold as before.

Knobs (read at import; a bad value refuses to start):

``TF_DSV41_EXPERT_MIN_W``          fraction floor of the target's routed experts (default off; e.g. 0.08)
``TF_DSV41_EXPERT_TOPP``           cumulative mass of the target's routed experts (default off; e.g. 0.9)
``TF_DSV41_EXPERT_MIN_K``          never fewer routed experts than this (default 3)
``TF_DSV41_EXPERT_RENORM``         orig (default) | kept: how kept weights are normalized (target and DSpark)
``TF_DSV41_EXPERT_PRUNE_PREFILL``  1: prompt rows prune too (default 0: prompts keep all 6; ``gate.py``'s
                                   teacher-forced top-1 runs prompts, so the quality sweep sets it to 1)
``TF_DSV41_DRAFT_EXPERT_MIN_W`` / ``_TOPP`` / ``_MIN_K``   DSpark's blocks (128 experts, top-3; MIN_K default 2):
                                   drafts never change outputs, only acceptance

The step costs one launch a layer (one program a 16 rows; ~3 us) and is skipped entirely when its rule is off.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

ENV_MIN_W, ENV_TOPP, ENV_MIN_K = "TF_DSV41_EXPERT_MIN_W", "TF_DSV41_EXPERT_TOPP", "TF_DSV41_EXPERT_MIN_K"
ENV_PREFILL = "TF_DSV41_EXPERT_PRUNE_PREFILL"
DRAFT = "TF_DSV41_DRAFT_EXPERT_"
OFF = ("", "0", "false", "no", "off")
BR = 16                     # rows a program
KP = 8                      # routed slots padded (top-k <= 8)
TOPP_OFF = 2.0
RENORMS = ("orig", "kept")              # an exclusive prefix mass is never >= 2


@dataclass(frozen=True)
class Rule:
    min_w: float = 0.0      # 0: off
    topp: float = 0.0       # 0 or >= 1: off
    min_k: int = 3
    renorm: str = "orig"    # orig: kept weights keep their top-6 values (x 1.5 of the full top-6 mass) | kept

    @property
    def on(self) -> bool:
        return self.min_w > 0.0 or 0.0 < self.topp < 1.0

    def describe(self) -> str:
        if not self.on:
            return "off"
        parts = ([f"min_w {self.min_w:g}"] if self.min_w > 0 else []) + (
            [f"topp {self.topp:g}"] if 0 < self.topp < 1 else [])
        return ", ".join(parts) + f", min_k {self.min_k}, renorm {self.renorm}"


def _float(env, name: str) -> float:
    raw = env.get(name, "").strip().lower()
    if raw in OFF:
        return 0.0
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: a number in [0, 1]") from None
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name}={raw!r}: a number in [0, 1]")
    return v


def _rule(env, prefix: str, min_k: int) -> Rule:
    raw = env.get(prefix + "MIN_K", "").strip()
    k = int(raw) if raw else min_k
    if not 1 <= k <= KP:
        raise ValueError(f"{prefix}MIN_K={raw!r}: 1..{KP}")
    rn = env.get("TF_DSV41_EXPERT_RENORM", "").strip().lower() or "orig"
    if rn not in RENORMS:
        raise ValueError(f"TF_DSV41_EXPERT_RENORM={rn!r}: one of {RENORMS}")
    return Rule(_float(env, prefix + "MIN_W"), _float(env, prefix + "TOPP"), k, rn)


def parse(env: dict | None = None) -> dict:
    env = os.environ if env is None else env
    return {"target": _rule(env, "TF_DSV41_EXPERT_", 3), "draft": _rule(env, DRAFT, 2),
            "prefill": env.get(ENV_PREFILL, "0").strip().lower() not in OFF}


CFG = parse()
_TL = threading.local()


@contextmanager
def phase(prefill: bool):
    """The forward's prompt rows (``Forward.run(prefill=True)``, CED's replay) vs decode / verify windows."""

    old = getattr(_TL, "prefill", False)
    _TL.prefill = bool(prefill)
    try:
        yield
    finally:
        _TL.prefill = old


def in_prefill() -> bool:
    return getattr(_TL, "prefill", False)


def rule_for(moe, cfg: dict | None = None, prefill: bool | None = None) -> Rule | None:
    """The rule a MoE block's call uses now, or None (off): DSpark's blocks (fewer experts than the target's) take
    the draft rule in any phase; the target's prompt rows prune only with ``TF_DSV41_EXPERT_PRUNE_PREFILL``."""

    from . import experts as X

    cfg = CFG if cfg is None else cfg
    if moe.gate.shape[0] != X.EXPERTS:
        r = cfg["draft"]
    else:
        prefill = in_prefill() if prefill is None else prefill
        r = cfg["target"] if (cfg["prefill"] or not prefill) else None
    return r if r is not None and r.on and r.min_k < moe.topk else None


# -- the rule ------------------------------------------------------------------------------------------------------
def reference(pick: torch.Tensor, wts: torch.Tensor, topk: int, rule: Rule, scale: float, drop: int,
              dup: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's arithmetic in torch fp32, step for step (sequential sums, IEEE divisions): new (pick, wts), the
    shared slots copied. CPU forward and tests."""

    pick, wts = pick.clone(), wts.clone()
    K = int(topk)
    w = wts[:, :K].to(torch.float32)
    R = w.shape[0]
    total = torch.zeros(R, dtype=torch.float32)
    for i in range(K):
        total = total + w[:, i]
    f = w / total[:, None]
    j = torch.arange(K)
    gt = (f[:, None, :] > f[:, :, None]) | ((f[:, None, :] == f[:, :, None]) & (j[None, None, :] < j[None, :, None]))
    rank = gt.sum(-1)                                           # [R, K]: slots ahead of slot i
    excl = torch.zeros_like(f)
    acc = torch.zeros(R, dtype=torch.float32)
    for r in range(K):
        at = rank == r
        excl = torch.where(at, acc[:, None], excl)
        acc = acc + (f * at).sum(-1)                            # one nonzero term: exact
    topp = rule.topp if 0.0 < rule.topp < 1.0 else TOPP_OFF
    keep = ((excl < topp) & (f >= rule.min_w)) | (rank < rule.min_k)
    part = ~keep.all(-1)
    ks = torch.zeros(R, dtype=torch.float32)
    for i in range(K):
        ks = ks + torch.where(keep[:, i], w[:, i], torch.zeros_like(ks))
    if rule.renorm == "kept":
        nw = torch.where(keep, torch.tensor(scale, dtype=torch.float32) * (w / ks[:, None]), torch.zeros_like(w))
    else:                                                       # orig: the router's own weights, dropped ones 0
        nw = torch.where(keep, w, torch.zeros_like(w))
    top = (pick[:, :K] * (rank == 0)).sum(-1, keepdim=True).to(pick.dtype)
    fill = top.expand(R, K) if dup else torch.full_like(pick[:, :K], drop)
    np_ = torch.where(keep, pick[:, :K], fill)
    pick[part, :K] = np_[part].to(pick.dtype)
    wts[part, :K] = nw[part].to(wts.dtype)
    return pick, wts


@triton.jit
def _col(t, j, i):
    return tl.sum(tl.where(j[None, :] == i, t, 0), 1)


@triton.jit
def _prune(PICK, WTS, R, stride, MIN_W, TOPP, SCALE, DROP, MIN_K, K: tl.constexpr, KP: tl.constexpr,
           DUP: tl.constexpr, BR: tl.constexpr, ORIG: tl.constexpr):
    """Program (a block of BR rows): ``reference``'s steps on the K routed slots of each row, in place."""

    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rok = rows < R
    j = tl.arange(0, KP)
    jok = j < K
    m = rok[:, None] & jok[None, :]
    off = rows[:, None].to(tl.int64) * stride + j[None, :]
    w = tl.load(WTS + off, mask=m, other=0.0)
    p = tl.load(PICK + off, mask=m, other=0)
    total = tl.zeros((BR,), tl.float32)
    for i in tl.static_range(K):
        total = total + _col(w, j, i)
    f = tl.math.div_rn(w, total[:, None])
    rank = tl.zeros((BR, KP), tl.int32)
    for i in tl.static_range(K):
        fi = _col(f, j, i)
        ahead = jok[None, :] & ((f > fi[:, None]) | ((f == fi[:, None]) & (j[None, :] < i)))
        rank = tl.where(j[None, :] == i, tl.sum(ahead.to(tl.int32), 1)[:, None], rank)
    excl = tl.zeros((BR, KP), tl.float32)
    acc = tl.zeros((BR,), tl.float32)
    for r in tl.static_range(K):
        at = (rank == r) & jok[None, :]
        excl = tl.where(at, acc[:, None], excl)
        acc = acc + tl.sum(tl.where(at, f, 0.0), 1)
    keep = ((excl < TOPP) & (f >= MIN_W)) | (rank < MIN_K)
    keep = keep & jok[None, :]
    part = tl.sum(keep.to(tl.int32), 1) < K
    ks = tl.zeros((BR,), tl.float32)
    for i in tl.static_range(K):
        ks = ks + _col(tl.where(keep, w, 0.0), j, i)
    if ORIG:
        nw = tl.where(keep, w, 0.0)
    else:
        nw = tl.where(keep, SCALE * tl.math.div_rn(w, ks[:, None]), 0.0)
    if DUP:
        top = tl.sum(tl.where((rank == 0) & jok[None, :], p, 0), 1)
        fill = top[:, None] + tl.zeros((BR, KP), tl.int32)
    else:
        fill = tl.zeros((BR, KP), tl.int32) + DROP
    np_ = tl.where(keep, p, fill)
    sm = m & part[:, None]
    tl.store(WTS + off, nw, mask=sm)
    tl.store(PICK + off, np_, mask=sm)


def apply(pick: torch.Tensor, wts: torch.Tensor, topk: int, rule: Rule, scale: float, drop: int,
          dup: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune (pick int32 [R, slots], wts fp32 [R, slots]) in place (one launch; graph-safe) and return them. CPU
    tensors run ``reference`` (copied back in place)."""

    R = pick.shape[0]
    if R == 0 or not rule.on or rule.min_k >= topk:
        return pick, wts
    if topk > KP or pick.stride(1) != 1 or wts.stride(1) != 1 or pick.stride(0) != wts.stride(0):
        raise ValueError(f"prune: top-k <= {KP}, unit-stride rows of one stride")
    if wts.dtype != torch.float32 or pick.dtype != torch.int32:
        raise ValueError("prune: wts fp32, pick int32 (before kit_weights)")
    topp = rule.topp if 0.0 < rule.topp < 1.0 else TOPP_OFF
    if not pick.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        p2, w2 = reference(pick, wts, topk, rule, scale, drop, dup)
        pick.copy_(p2)
        wts.copy_(w2)
        return pick, wts
    _prune[(triton.cdiv(R, BR),)](pick, wts, R, pick.stride(0), float(rule.min_w), float(topp), float(scale),
                                  int(drop), int(rule.min_k), K=int(topk), KP=KP, DUP=bool(dup), BR=BR,
                                  ORIG=rule.renorm != "kept", num_warps=1)
    return pick, wts


def kept(pick: torch.Tensor, topk: int, drop: int) -> torch.Tensor:
    """Routed experts each row keeps (``drop`` ids and duplicates of an earlier slot do not count)."""

    p = pick[:, :topk].long()
    dupe = torch.zeros_like(p, dtype=torch.bool)
    for i in range(1, topk):
        dupe[:, i] = (p[:, :i] == p[:, i:i + 1]).any(-1)
    return ((p != drop) & ~dupe).sum(-1)


def describe(cfg: dict | None = None) -> str:
    cfg = CFG if cfg is None else cfg
    return (f"expert prune: target {cfg['target'].describe()} (prompts {'on' if cfg['prefill'] else 'off'}), "
            f"draft {cfg['draft'].describe()}")


__all__ = ["CFG", "Rule", "apply", "describe", "in_prefill", "kept", "parse", "phase", "reference", "rule_for"]
