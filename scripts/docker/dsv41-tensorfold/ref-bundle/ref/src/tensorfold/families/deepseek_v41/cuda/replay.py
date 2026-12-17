# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""CED bounded replay prefill (``TF_DSV41_PREFILL=replay``, docs/ENGINE-PLAN.md section 8): the design's prefill.

A prompt of n tokens (prefilled over [0, n - 1); its last token is the first verify row):

- **encoder pass** (``encode``): every prefill segment runs the encoder layers (0 .. D - 1, D = the decoder's first
  layer: 20) and, of layer D, only its attention site and its compressor: layer D's projection of H_19 is the whole
  decoder's global KV and index keys (layers D .. 39 read kv source D), stored for every prompt position. Layers
  D .. 39 do not run, so a prompt row costs about half a full row;
- **stash**: the rows entering layer D (the streams after layer D - 1, layer D's site coefficients and normed input)
  of a slot's last ``REPLAY - 1`` positions, kept across segments and rounds (and in prompt snapshots);
- **decoder replay** (``finish``, ``Forward.finish_prompt``): layers D .. 39 over the prompt's last
  min(n, 128) - 1 rows [R0, n - 1) from the stash, every row's SWA window starting at R0 (``csa2.attn``'s ``lo``);
  layer D's compressor is skipped (the encoder pass stored those rows). The DSpark taps of those rows feed the
  drafter. The last token then runs as a full 40-layer verify row (window [R0, n - 1]), and so does every reply row.

Exactness rules (ENGINE-PLAN section 8; ``sessions`` / ``rounds``):

1. approximate by design against ``full`` (the model was trained for it): its own session tag (Tag.ced);
2. always replay: every prompt rebuilds the decoder state from its own tail, so the decode start state is a
   function of the token sequence alone: resumed == fresh (prompt snapshots carry the encoder rings, carries,
   lookback and the stash; no turn snapshots in replay mode: a turn's end has decoder rows a fresh prompt would
   replay differently), batched == alone (row-invariant kernels, one replay a slot), drafted == serial (decode rows
   are full rows);
3. the encoder state is exact (the full forward's for those layers);
4. every prefill replays, whatever its size; for n <= 128 replay equals ``full`` bit for bit (R0 = 0: the decoder
   sees every row with untruncated windows) -- ``tests/test_dsv41_replay.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import blocks as B
from .forward import Seg, Streams

REPLAY = 128                    # protocol.REPLAY: the decoder's rows over a prompt's end, its last token included
KEEP = REPLAY - 1               # stash rows a slot keeps (the prefilled part of the tail)


def decoder_start(cfg) -> int:
    """The decoder's first layer: the first ratio-1 layer (20); it must be a kv source (its compressor is the
    decoder's global KV)."""

    d = min((i for i in range(cfg.num_hidden_layers) if cfg.compress_ratio(i) == 1), default=cfg.num_hidden_layers)
    if d < cfg.num_hidden_layers and not cfg.is_kv_source(d):
        raise ValueError(f"CED: the decoder's first layer {d} is not a kv source")
    return d


@dataclass
class Stash:
    """A slot's rows entering the decoder for positions [lo, lo + len): streams [m, 4 D] bf16, normed input [m, D]
    bf16, layer D's site coefficients (pre / post [m, 4], comb [m, 16] fp32), the token ids."""

    lo: int
    x: torch.Tensor
    out: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    ids: list

    @property
    def hi(self) -> int:
        return self.lo + len(self.ids)

    def extend(self, other: "Stash") -> "Stash":
        """This stash followed by ``other`` (which starts where this one ends), the last ``KEEP`` rows kept.

        ``torch.cat(...)[cut:].contiguous()`` is a view of the whole concatenation (a row slice of a contiguous
        tensor is contiguous), so the stash holds KEEP + segment rows of storage (~51 KB a row: 4,223 rows = 207 MiB
        a slot at 4,096-row segments, until the slot's reset). ``trim`` (G16 4K, ``pf4k.stash_trim``): concatenate
        only the kept rows, a fresh KEEP-row buffer; the same values."""

        if other.lo != self.hi:
            raise RuntimeError(f"CED stash: rows at {other.lo} after rows ending at {self.hi}")
        cut = max(0, len(self.ids) + len(other.ids) - KEEP)
        from . import pf4k

        if pf4k.stash_trim():
            i, j = min(cut, len(self.ids)), max(0, cut - len(self.ids))
            cat = (lambda a, b: torch.cat([a[i:], b[j:]]))                                 # noqa: E731
        else:
            cat = (lambda a, b: torch.cat([a, b])[cut:].contiguous())                     # noqa: E731
        return Stash(self.lo + cut, cat(self.x, other.x), cat(self.out, other.out), cat(self.pre, other.pre),
                     cat(self.post, other.post), cat(self.comb, other.comb), (self.ids + other.ids)[cut:])

    def rows(self, a: int, b: int) -> "Stash":
        i, j = a - self.lo, b - self.lo
        return Stash(a, self.x[i:j], self.out[i:j], self.pre[i:j], self.post[i:j], self.comb[i:j], self.ids[i:j])

    # -- snapshots -----------------------------------------------------------------------------------------------
    def arrays(self) -> dict[str, np.ndarray]:
        f = (lambda t: t.view(torch.int16).cpu().numpy() if t.dtype == torch.bfloat16 else t.cpu().numpy())  # noqa
        return {"ced_lo": np.asarray([self.lo], dtype=np.int64), "ced_ids": np.asarray(self.ids, dtype=np.int64),
                "ced_x": f(self.x), "ced_out": f(self.out), "ced_pre": f(self.pre), "ced_post": f(self.post),
                "ced_comb": f(self.comb)}

    @classmethod
    def from_arrays(cls, a: dict, device, act: torch.dtype) -> "Stash | None":
        if "ced_lo" not in a:
            return None

        def t(name, dtype=None):
            v = torch.from_numpy(np.ascontiguousarray(a[name]))
            if dtype == torch.bfloat16 and v.dtype == torch.int16:
                v = v.view(torch.bfloat16)
            return v.to(device)

        return cls(int(a["ced_lo"][0]), t("ced_x", torch.bfloat16).to(act), t("ced_out", torch.bfloat16).to(act),
                   t("ced_pre"), t("ced_post"), t("ced_comb"), [int(v) for v in a["ced_ids"].tolist()])


def empty(fw, pos: int) -> Stash:
    from . import numerics as N

    D, dev, act = fw.cfg.hidden_size, fw.device, N.ACT
    z = (lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dev))             # noqa: E731
    return Stash(pos, z(0, fw.cfg.hc_mult * D, dt=act), z(0, D, dt=act), z(0, 4), z(0, 4), z(0, 16), [])


def encode(fw, runs) -> None:
    """The encoder pass over a round's prefill runs (``slots.prefill_runs``), every segment kept; each slot's stash
    gets the segment's rows entering the decoder."""

    d = decoder_start(fw.cfg)
    for run in runs:
        segs = [Seg(*sg) for sg in run]
        st = fw.run(segs, logits=False, prefill=True, upto=d)
        coefs = st.coefs[st.cur]                    # layer D's site coefficients (its attention post's)
        a = 0
        for sg in segs:
            n = len(sg.ids)
            got = Stash(sg.start, st.x[a:a + n], st.out[a:a + n], coefs.pre[a:a + n], coefs.post[a:a + n],
                        coefs.comb[a:a + n], list(sg.ids))
            have = fw.stash.get(sg.slot)
            if have is None or have.hi != sg.start:
                have = empty(fw, sg.start)
            fw.stash[sg.slot] = have.extend(got)
            fw.keep(sg.slot, n - 1)
            a += n


def finish(fw, slot: int, end: int, tail) -> dict:
    """The decoder replay over the prompt's prefilled tail [end - len(tail), end); returns its DSpark taps."""

    m = len(tail)
    if m == 0:
        return {}
    r0 = end - m
    sh = fw.stash.get(slot)
    if sh is None or sh.hi != end or sh.lo > r0:
        have = "none" if sh is None else f"[{sh.lo}, {sh.hi})"
        raise RuntimeError(f"slot {slot}: CED replay of [{r0}, {end}) but the stash holds {have}")
    rows = sh.rows(r0, end)
    if rows.ids != [int(t) for t in tail]:
        raise RuntimeError(f"slot {slot}: the CED stash's ids differ from the prompt's tail")
    cfg, ops, dev = fw.cfg, fw.hc, fw.device
    st = Streams(rows.x.clone(), rows.out.clone(), ops.Scratch(m, dev, cfg.hidden_size),
                 [ops.Coefs(m, dev, pre=rows.pre.clone(), post=rows.post.clone(), comb=rows.comb.clone()),
                  ops.Coefs(m, dev)],
                 image=_image(rows.ids, dev))
    from .csa2.backend import Win

    win = Win.make(r0, m, dev)
    ctx = B.Context(win, fw.tables, fw.csa2, fw.ring, fw.slots[slot], 0, fw.staging(m))
    ctx.lo = torch.full((m,), r0, dtype=torch.int32, device=dev)        # every window starts at R0
    ctx.comp_done = True
    d = decoder_start(cfg)
    first = next(i for i, blk in enumerate(fw.blocks) if blk.index == d)
    from . import prefill_mm as PM
    from . import prune as PR

    with PM.fast(fw.fast_prefill), PR.phase(True):
        fw._layers(st, [ctx], None, first=first, entered=True)
        fw._finish(st, logits=False)
    taps = {L: t for L, t in st.taps.items()}
    fw.slots[slot].taps = taps
    return taps


def _image(ids, dev):
    """The replayed tail's image positions (their MoE rows route with ``bias_vl``), or None."""

    from .vision_prep import VBASE

    if not any(int(t) >= VBASE for t in ids):
        return None
    from . import vision as V

    return V.window([int(t) for t in ids], dev)


__all__ = ["KEEP", "REPLAY", "Stash", "decoder_start", "encode", "finish"]
