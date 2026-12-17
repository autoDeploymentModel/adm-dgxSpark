# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""G16 4K: 4,096-row prefill windows (``TF_DSV41_PF_4K=1``, or ``TF_DSV41_PREFILL_CHUNK`` / ``_PREFILL_ROWS`` above
2,048), DISABLED by default and REFUSED at boot without ``TF_DSV41_PF_4K_MEMORY_OK=1``.

Why a guard: production already dips under the 5 GiB floor in the worst case (4 long requests near 300K: G15b, G16
d1 worker 3.51 GiB), the release cap and the leak check (docs/G16-RELEASE.md) are not validated yet, and a 4,096-row
window holds about ``extra_gib()`` GiB more on the worker (``terms``: device activations, gathers, Engram host
buffers; x3gm's 4,096-row block costs nothing new: ``moe.arena_scratch``). So 4K boots only when someone says the
memory work signed off. The production config must not set it.

What 4K turns on when acknowledged (nothing else changes; every kernel computes a row from that row alone, so the
bits are the 2,048-row path's: tests/test_dsv41_chunk4k*.py):

- ``forward.prefill_chunk`` = 4,096 (``TF_DSV41_PF_4K=1`` without an explicit ``TF_DSV41_PREFILL_CHUNK``), the
  batcher's round budget ``TF_DSV41_PREFILL_ROWS`` follows it (``batch.py``: max(2,048, pchunk));
- x3gm's row block = the window (``x3gm.config``: one block a 4,096-row segment, so the experts' trellis streams
  once, not twice) with the 4K tiles (``x3gm.TUNE``: 128-member passes), its buffers in the expert scratch's arena
  (``moe.arena_scratch``: the bytes a 1,024-row grouped scratch already holds).

The window: a round's prefill pieces total at most ``TF_DSV41_PREFILL_ROWS`` rows and a segment holds at most
``TF_DSV41_PREFILL_CHUNK``, so a window holds at most the larger of the two (``Forward.prompt``: pchunk alone).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

LIMIT = 2048                            # the largest prefill window that boots without the acknowledgement
TARGET = 4096                           # the only larger window built and measured (G16 4K)
ENV_CHUNK = "TF_DSV41_PREFILL_CHUNK"
ENV_ROWS = "TF_DSV41_PREFILL_ROWS"
ENV_4K = "TF_DSV41_PF_4K"
ENV_OK = "TF_DSV41_PF_4K_MEMORY_OK"
DOCS = "docs/campaign/G16-RELEASE.md (release cap, leak check) and docs/campaign/G16-CHUNK4K.md in deepseek-v41-tensorfold-spark"
GiB = float(1 << 30)


def _int(env, name: str) -> int | None:
    raw = (env.get(name, "") or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: an integer") from None


def on(env=None) -> bool:
    env = os.environ if env is None else env
    raw = (env.get(ENV_4K, "") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV_4K}={raw!r}: 0 or 1")
    return raw == "1"


def acknowledged(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_OK, "") or "").strip() == "1"


def chunk(env=None) -> int:
    """The prefill segment size the environment asks for: ``TF_DSV41_PREFILL_CHUNK``, else 4,096 under
    ``TF_DSV41_PF_4K=1``, else 2,048 (``forward.PCHUNK``)."""

    env = os.environ if env is None else env
    v = _int(env, ENV_CHUNK)
    if on(env):
        if v is not None and v != TARGET:
            raise ValueError(f"{ENV_4K}=1 with {ENV_CHUNK}={v}: 4K means {TARGET}-row segments (unset {ENV_CHUNK})")
        return TARGET
    return LIMIT if v is None else v


def window(env=None, pchunk: int | None = None) -> int:
    """The most rows a prefill window holds: max(segment rows, the round's rows budget)."""

    env = os.environ if env is None else env
    c = chunk(env) if pchunk is None else int(pchunk)
    rows = _int(env, ENV_ROWS)
    if on(env) and rows is not None and rows not in (TARGET,):
        raise ValueError(f"{ENV_4K}=1 with {ENV_ROWS}={rows}: 4K means {TARGET}-row rounds (unset {ENV_ROWS})")
    return max(c, LIMIT if rows is None else rows, LIMIT)


def requested(env=None) -> bool:
    """Does the environment ask for prefill windows above 2,048 rows."""

    env = os.environ if env is None else env
    return on(env) or window(env) > LIMIT


def message(rows: int) -> str:
    t = terms(rows)
    return (f"{rows}-row prefill windows ({ENV_4K}=1 / {ENV_CHUNK} / {ENV_ROWS} above {LIMIT}) need about "
            f"{t.extra_gib:.2f} GiB more worker memory ({t.device_gib:.2f} GiB device activations and gathers + "
            f"{t.host_gib:.2f} GiB Engram host buffers, with 4K's savings; x3gm's block reuses the expert scratch); "
            f"enable only after "
            f"the memory cap/leak work (see {DOCS}) is validated: set {ENV_OK}=1 to acknowledge. The production "
            f"config must not set it.")


def check(env=None, pchunk: int | None = None) -> None:
    """Boot: refuse prefill windows above 2,048 rows unless ``TF_DSV41_PF_4K_MEMORY_OK=1``; above 4,096 always
    (not built or measured). Called by ``engine.Engine`` before any load, ``forward.prefill_chunk`` and the batcher."""

    env = os.environ if env is None else env
    rows = window(env, pchunk)
    if rows <= LIMIT and not on(env):
        return
    if rows > TARGET:
        raise RuntimeError(f"{rows}-row prefill windows: only {TARGET} is built and measured (G16 4K); "
                           f"{message(rows)}")
    if not acknowledged(env):
        raise RuntimeError(message(rows))


def active(env=None) -> bool:
    """4K windows asked for and acknowledged (``check`` passed): x3gm's block and the scratch arena follow."""

    env = os.environ if env is None else env
    try:
        return requested(env) and acknowledged(env) and window(env) <= TARGET
    except ValueError:
        return False


def gm_rows(env=None) -> int:
    """x3gm's default row block: the window under 4K, else 2,048 (G6: one block a 2,048-row segment)."""

    env = os.environ if env is None else env
    return window(env) if active(env) else LIMIT


def gm_arena_bytes(geom, env=None) -> int:
    """Bytes x3gm's ``gm_rows`` block needs in the expert scratch's arena (two rotated inputs: the worst case), or 0
    when 4K is not active (the scratch stays upstream's separate buffers: G6, unchanged)."""

    from . import experts as X
    from . import x3gm

    if geom != X.MODEL or not active(env):
        return 0
    xy, xd = x3gm.need_bytes(gm_rows(env), geom.topk, geom.dims, geom.width, 2)
    return xy + xd


# -- the 4K-only memory savings (same bits; on under 4K, each with a knob to try it alone) --------------------------
STASH_ENV = "TF_DSV41_CED_STASH_TRIM"   # 1: the CED stash keeps a fresh KEEP-row buffer (replay.Stash.extend)
BULK_ENV = "TF_DSV41_ENGRAM_BULK_SUB"   # records an Engram bulk read at most (prefetch.bulk_rows); 0: one read
BULK_SUB = 24576                        # a 2,048-row segment's records on a rank (12 hash heads a layer)


def stash_trim(env=None) -> bool:
    env = os.environ if env is None else env
    raw = (env.get(STASH_ENV, "") or "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{STASH_ENV}={raw!r}: 0 or 1")
    return active(env) if raw == "" else raw == "1"


def bulk_sub(env=None) -> int:
    env = os.environ if env is None else env
    v = _int(env, BULK_ENV)
    if v is None:
        return BULK_SUB if active(env) else 0
    if v < 0:
        raise ValueError(f"{BULK_ENV}={v}: >= 0")
    return v


# -- the memory accounting ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Terms:
    """Bytes a prefill window of ``rows`` rows holds at its peak beyond the same at ``base`` rows, by term (one rank,
    TP=2, the target's shapes): bytes a row of each tensor live at the peak; ``slots``: the CED stash's per-slot
    term (every slot that prefilled keeps its stash until its reset)."""

    rows: int
    base: int
    persistent: dict            # live through the whole run: name -> bytes a row
    attention: dict             # the attention sublayer's tensors live at once (blocks.attention's locals at _out)
    exchange: dict              # an exchange: the partial, its bf16 copy, the receive buffer
    moe: dict                   # the MoE sublayer (fast prefill: the shared expert's GEMMs, the routed sum)
    slots: dict                 # per slot x the slots: the CED stash's retained rows
    host: dict                  # host: Engram bulk reads (O_DIRECT buffers), kept fp32 row buffers
    gm_naive: int               # x3gm's 4K buffers as fresh allocations (avoided: the arena), bytes
    saved: dict                 # what the 4K savings take off (bytes a row of window growth), by saving

    @property
    def device_row(self) -> int:
        return (sum(self.persistent.values()) + sum(self.slots.values())
                + max(sum(self.attention.values()), sum(self.exchange.values()), sum(self.moe.values())))

    @property
    def device_gib(self) -> float:
        return (self.rows - self.base) * self.device_row / GiB

    @property
    def host_gib(self) -> float:
        return (self.rows - self.base) * sum(self.host.values()) / GiB

    @property
    def extra_gib(self) -> float:
        return self.device_gib + self.host_gib

    def table(self) -> str:
        d = self.rows - self.base
        lines = [f"| term | bytes a row | +{d} rows (MiB) |", "| --- | ---: | ---: |"]
        for name, part in (("persistent", self.persistent), ("attention", self.attention),
                           ("exchange", self.exchange), ("moe", self.moe), ("slots", self.slots),
                           ("host", self.host)):
            for k, v in part.items():
                lines.append(f"| {name}: {k} | {v:,} | {d * v / 2**20:.1f} |")
        lines.append(f"| device peak (persistent + slots + max(attention, exchange, moe)) | {self.device_row:,} | "
                     f"{d * self.device_row / 2**20:.1f} |")
        lines.append(f"| host | {sum(self.host.values()):,} | {d * sum(self.host.values()) / 2**20:.1f} |")
        lines.append(f"| **total** | | **{self.extra_gib * 1024:.1f}** ({self.extra_gib:.2f} GiB) |")
        for k, v in self.saved.items():
            lines.append(f"| saved: {k} | {v:,} | -{d * v / 2**20:.1f} |")
        lines.append(f"| saved: x3gm's 4,096-row block in the expert scratch's arena (fresh: Y + Xd) | | "
                     f"-{self.gm_naive / 2**20:.1f} |")
        return "\n".join(lines)


def terms(rows: int = TARGET, base: int = LIMIT, cfg=None, *, world: int = 2, copies: bool = False,
          ahead: bool = True, sector: int = 4096, slots: int = 4, keep: int = 6, trim: bool = True,
          sub: bool = True) -> Terms:
    """The extra peak bytes of ``rows``-row prefill windows over ``base``-row ones, by tensor (the production
    prefill: replay encoder pass, fast kernels, bf16 exchanges and gathers, rope in place, Engram prefetch ahead,
    ``slots`` = --parallel 4). ``copies``: G16 TF_DSV41_PF_COPIES (the fp32 partials never stored); ``sector``: bytes
    an Engram record's O_DIRECT read costs (one 4 KiB sector: rows of a long prompt are sparse in a 384M-row
    table); ``keep``: TF_DSV41_HOST_BUFFERS (fp32 row buffers kept a size); ``trim`` / ``sub``: the 4K savings
    (``stash_trim``, ``bulk_sub``: on under 4K) -- off, their terms grow with the window too."""

    from .config import Config

    c = cfg or Config()
    D, hd, H = c.hidden_size, c.head_dim, c.num_attention_heads // world
    bf, f4 = 2, 4
    heads_e = (c.engram_max_ngram_size - 1) * c.engram_n_heads              # hash heads a layer (all ranks)
    eng_cols = heads_e * c.engram_head_dim
    layers_e = len(c.engram_layer_ids)
    I_r = c.moe_intermediate_size // world
    persistent = {
        "streams x [n, 4D] bf16": c.hc_mult * D * bf,
        "sublayer input out [n, D] bf16": D * bf,
        "mHC scratch part [n, 4, 40, 32] fp32 + c [n, D] bf16": c.hc_mult * 40 * 32 * f4 + D * bf,
        "mHC coefs x2 [n, 24] fp32": 2 * (4 + 4 + 16) * f4,
        "gathered partials of the last sublayer [W, n, D] bf16": world * D * bf,
        "Engram gathered rows, every layer [n, heads x 256] bf16": layers_e * eng_cols * bf,
        "the previous run's hidden (scratch.c view) [n, D] bf16": D * bf,
        "prefill GEMM workspace xh [M, K] fp16 (K = Engram wkv's)": eng_cols * bf,
        "candidates [n, 2048] int32 (ctx.cand, layer 20 on)": c.candidate_topk_blocks * f4,
        "selection [n, topk] int32 + counts (ctx.sel)": c.index_topk * f4 + f4,
    }
    attention = {
        "qa [n, q_lora] bf16 + qr": 2 * c.q_lora_rank * bf,
        "kva [n, hd] bf16 + kv": 2 * hd * bf,
        "q [n, H/W, hd] bf16 (rope in place)": H * hd * bf,
        "qi [n, index heads, 128] bf16": c.index_n_heads * c.index_head_dim * bf,
        "w [n, index heads] fp32 (+ bf16)": c.index_n_heads * (f4 + bf),
        "compressor projection [n, 2 hd] fp32 (ratio 2)": 2 * hd * f4,
        "o [n, H/W, hd] bf16": H * hd * bf,
        "z [n, groups/W x o_lora] bf16": (c.o_groups // world) * c.o_lora_rank * bf,
        "wo_b partial [n, D] fp32" if not copies else "wo_b partial [n, D] bf16": D * (bf if copies else f4),
    }
    exchange = {
        "partial [n, D] fp32" if not copies else "partial [n, D] bf16": D * (bf if copies else f4),
        **({} if copies else {"its bf16 copy [n, D]": D * bf}),
        "receive [W, n, D] bf16": world * D * bf,
    }
    nslot = c.num_experts_per_tok + c.n_shared_experts
    moe = {
        "router logits [n, 512] fp32": 512 * f4,
        "picks / weights (+ clones) [n, 7] int32 / fp32 x4": 4 * nslot * f4,
        "routed sum [n, D] fp32": D * f4,
        "shared gate / up / act [n, I/W] fp32 x3": 3 * I_r * f4,
        "shared down [n, D] fp32": D * f4,
    }
    stash_row = c.hc_mult * D * bf + D * bf + (4 + 4 + 16) * f4               # x, out, pre / post / comb
    rec = heads_e // world                                                    # records a row a layer (this rank)
    jobs = layers_e * (2 if ahead else 1)                                     # bulk reads in flight
    read = jobs * rec * sector
    stash = slots * stash_row
    saved = {}
    per_slot = {}
    if trim:
        saved[f"CED stash trimmed to its KEEP rows (x{slots} slots)"] = stash
    else:
        per_slot[f"CED stash cat buffer [KEEP + n] x / out / coefs (x{slots} slots)"] = stash
    host = {f"Engram fp32 row buffers kept (x{max(keep, jobs)})": max(keep, jobs) * rec * c.engram_head_dim * f4}
    if sub:
        saved[f"Engram O_DIRECT reads of <= {BULK_SUB} records (x{jobs} in flight)"] = read
    else:
        host[f"Engram O_DIRECT read buffers, a sector a record (x{jobs} in flight)"] = read
    from . import x3gm

    xy, xd = x3gm.need_bytes(rows, c.num_experts_per_tok, D, I_r, 2)
    return Terms(rows, base, persistent, attention, exchange, moe, per_slot, host, xy + xd, saved)


def extra_gib(rows: int = TARGET, **kw) -> float:
    return terms(rows, **kw).extra_gib


__all__ = ["BULK_ENV", "ENV_4K", "ENV_OK", "LIMIT", "STASH_ENV", "TARGET", "Terms", "acknowledged", "active",
           "bulk_sub", "check", "chunk", "extra_gib", "gm_arena_bytes", "gm_rows", "message", "on", "requested",
           "stash_trim", "terms", "window"]
