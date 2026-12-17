# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""DSpark (checkpoint ``mtp.0-2``) on the multi-slot forward: the drafter's weights, its per-slot context rings fed
from the target's mHC taps, and one drafting pass over several slots (docs/ENGINE-PLAN.md section 7; the glue and
kernels are ``dspark.py``; engine/reference/model.py ``DSpark`` is the math).

- **Taps** (``forward.run`` with ``taps=True``): the mean of the 4 streams entering layers 37, 38, 39, written by
  the mHC boundary kernels; ``forward.keep`` keeps the committed rows' taps and ``ingest`` turns them into each
  block's context rows: ``main_x = bf16(rms(main_proj(taps), main_norm))``, then per block
  ``rope(bf16(rms(wkv(main_x), kv_norm)))`` into the slot's ring for that block (``ring`` >= window + block, a
  power of two). Only the last ``window`` rows of a run are written (older ones are never read).
- **A pass** (``propose``): block ids [anchor, noise x (N - 1)] at positions P .. P + N - 1 for every slot at once;
  the blocks run like backbone blocks (mHC sites / boundaries, attention, the 128-expert top-3 MoE) with the
  attention of ``dspark.attention_meta``: every draft row sees the context rows max(P - window, 0) .. P - 1 (ring
  slots as the "compressed" list) plus the whole block (the SWA chunk lo = P, hi = P + N - 1), vLLM's non-causal
  DSpark window; then ``mhc.final`` with DSpark's norm, the target's head (vocabulary halves), each rank's best K
  candidates gathered (one exchange), and the chain (Markov head, keyed draft noise, confidence head): on CUDA the
  ``dspark.chain`` kernel, elsewhere ``chain_host`` (the same rule in numpy / ``exact_sampling.choose``).

Pass rows (``TF_DSV41_DRAFT_ROWS``, 1 .. block, default the block, 5): the rows a pass drafts. vLLM runs
``num_speculative_steps`` rows (the kit at k = 3: [anchor, noise, noise]), we run the whole trained block. Fewer rows
read fewer of the blocks' routed experts (top-3 a row) and attend fewer noise rows, so they change the drafts and
their confidences (an acceptance A/B for prose, where depth rarely passes 2) and cap the depth at the rows.

The pass (``propose``) runs on static inputs (``draft_graphs.DraftInputs``: one set per (slots padded to a power of
two, rows, head variant), staged with two copies) and replays that key's CUDA graph when
``decode.DecodeForward.boot`` made ``draft_graphs.DraftGraphs`` (else eagerly, the same kernels). G8: the slots'
rings of a block are one stacked store (``stacked``; a slot's ring is a view), so on the Triton kernels the pass is
row mode: one ring store and one attention launch a block over every slot's rows (``rowmode``), any slots. The
head is ``TF_DSV41_DRAFT_HEAD`` (``draft_head``: the target's EXL3 head, a 4-bit copy, or a 4-bit copy of a listed
vocabulary with a full-head fallback); a trimmed head's columns map to token ids before the candidates' exchange,
so the keyed draft noise is the target's.

Both ranks run every pass with the same inputs, so both get the same drafts and confidences. Drafts never change a
reply (verification is exact: ``dspark.accept``); rows of the block written into the ring at P .. P + N - 1 lie past
the context and are overwritten by the commit's taps before any pass reads them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import os

import numpy as np
import torch

from . import blocks as B
from . import numerics as N
from .csa2.backend import Win
from .draft_graphs import DraftInputs
from .draft_head import DraftHead
from .forward import next_pow2
from .lookup import sampling_of

F32, BF16 = torch.float32, torch.bfloat16


@dataclass
class DraftW:
    layers: list                 # weights.LayerW of mtp.0 .. mtp.{n - 1}
    main_proj: object            # X3 [3 D -> D]
    main_norm: torch.Tensor
    norm: torch.Tensor
    w1: torch.Tensor             # bf16 [V, r] markov_head.embed
    w2: torch.Tensor             # bf16 [V, r] markov_head.head
    conf: torch.Tensor | None    # fp32 [D + r] confidence_head.proj


def _find(src, cfg, suffix: str) -> str | None:
    for i in reversed(range(cfg.num_nextn_predict_layers)):
        n = f"mtp.{i}.{suffix}"
        if n in src or f"{n}.trellis" in src or f"{n}.weight" in src:
            return n
    return None


def present(src, cfg) -> bool:
    """The checkpoint holds DSpark (its blocks and heads)."""

    return cfg.num_nextn_predict_layers > 0 and all(_find(src, cfg, s) for s in (
        "main_proj", "main_norm", "norm", "markov_head.embed", "markov_head.head"))


def load(loader) -> DraftW:
    """This rank's DSpark weights (``weights.Loader``): the blocks split like backbone blocks, the rest whole."""

    cfg, src = loader.cfg, loader.src
    nh = cfg.num_hidden_layers
    layers = [loader.layer(nh + i) for i in range(cfg.num_nextn_predict_layers)]
    f = lambda s: _find(src, cfg, s)
    conf = f("confidence_head.proj")
    w = DraftW(layers, loader.x3(f("main_proj")), loader.native(f"{f('main_norm')}.weight"),
               loader.native(f"{f('norm')}.weight"),
               loader.native(f"{f('markov_head.embed')}.weight", BF16, bf16_param=True),
               loader.native(f"{f('markov_head.head')}.weight", BF16, bf16_param=True),
               None if conf is None else loader.native(f"{conf}.weight").reshape(-1).contiguous())
    return heads_override(w)


def heads_override(w: DraftW, path: str | None = None) -> DraftW:
    """TF_DSV41_DSPARK_HEADS=<file.safetensors>: refit Markov / confidence heads (``drafttrain.export``) replace the
    checkpoint's (same shapes; both ranks load the same file). Drafts only propose: replies stay serial."""

    path = os.environ.get("TF_DSV41_DSPARK_HEADS", "").strip() if path is None else path
    if not path:
        return w
    from safetensors import safe_open

    with safe_open(path, "pt") as fh:
        for k in fh.keys():
            t = fh.get_tensor(k)
            if k.endswith("markov_head.embed.weight") or k.endswith("markov_head.head.weight"):
                old = w.w1 if "embed" in k else w.w2
                if tuple(t.shape) != tuple(old.shape):
                    raise ValueError(f"TF_DSV41_DSPARK_HEADS: {k} {tuple(t.shape)}, expected {tuple(old.shape)}")
                new = t.to(BF16).to(old.device).contiguous()
                if "embed" in k:
                    w.w1 = new
                else:
                    w.w2 = new
            elif k.endswith("confidence_head.proj.weight") and w.conf is not None:
                t = t.reshape(-1)
                if t.numel() != w.conf.numel():
                    raise ValueError(f"TF_DSV41_DSPARK_HEADS: {k} has {t.numel()} values, expected {w.conf.numel()}")
                w.conf = t.to(w.conf.dtype).to(w.conf.device).contiguous()
    return w


def context_meta(p: int, n: int, ring: int, window: int, valid: int = 0, device="cpu"):
    """``dspark.attention_meta`` with a lower bound: context rows max(p - window, valid, 0) .. p - 1 (``valid``: the
    first position whose ring row is this slot's, after a restore without DSpark rows)."""

    a = max(p - window, valid, 0)
    ctx = torch.arange(a, p, dtype=torch.int64) % ring
    tokens = torch.full((n, window), -1, dtype=torch.int32)
    tokens[:, :ctx.numel()] = ctx.to(torch.int32)
    counts = torch.full((n,), ctx.numel(), dtype=torch.int32)
    lo = torch.full((n,), p, dtype=torch.int32)
    hi = torch.full((n,), p + n - 1, dtype=torch.int32)
    return tokens.to(device), counts.to(device), lo.to(device), hi.to(device)


def topk_host(logits: torch.Tensor, k: int, id0: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``dspark.candidates`` in torch (any device): the best ``k`` of each row by (value desc, id asc)."""

    v, i = torch.sort(-logits.float(), dim=1, stable=True)
    return (i[:, :k] + id0).to(torch.int32), (-v[:, :k]).contiguous()


def chain_host(cand: np.ndarray, cval: np.ndarray, w1: torch.Tensor, w2: torch.Tensor, anchors: Sequence[int],
               samplings: Sequence, pos0: Sequence[int], hid: torch.Tensor | None, cw: torch.Tensor | None):
    """The chain's rule on the host: z_i = base_i + w2[c] . w1[prev_i] over each row's candidates, the token by
    (z desc, id asc) at T = 0 or ``exact_sampling.choose`` keyed at pos0 + i; conf_i = sigmoid(cw . [h_i; me_i])."""

    from tensorfold.engine.exact_sampling import choose

    S, Nn, _ = cand.shape
    drafts = np.zeros((S, Nn), dtype=np.int64)
    conf = np.zeros((S, Nn), dtype=np.float32)
    D = hid.shape[-1] if hid is not None else 0
    for s in range(S):
        prev = int(anchors[s])
        for i in range(Nn):
            ids = cand[s, i]
            live = ids >= 0
            ids = ids[live].astype(np.int64)
            me = w1[prev].float()
            z = cval[s, i][live].astype(np.float32) + (w2[torch.from_numpy(ids)].float() @ me).numpy()
            if samplings[s] is None:
                tok = int(ids[np.lexsort((ids, -z))[0]])
            else:
                tok = choose(z, ids, int(pos0[s]) + i, samplings[s])
            if cw is not None and hid is not None:
                x = float(hid[s, i].float() @ cw[:D].float() + me @ cw[D:].float())
                conf[s, i] = 1.0 / (1.0 + np.exp(-x))
            drafts[s, i] = tok
            prev = tok
    return drafts, conf


def _keep(inp, cand: torch.Tensor, cval: torch.Tensor, hid: torch.Tensor | None = None) -> None:
    """The pass's gathered candidates and base logits (and the head hidden, ``hid``: TF_DSV41_DRAFT_LOG_HID) into
    ``inp``'s static copies (made on the first, eager, call: a graph captured later writes the same buffers)."""

    c = getattr(inp, "tree_cand", None)
    if c is None or c.shape != cand.shape:
        inp.tree_cand, inp.tree_base = torch.empty_like(cand), torch.empty_like(cval, dtype=F32)
    inp.tree_cand.copy_(cand)
    inp.tree_base.copy_(cval)
    if hid is not None:
        h = getattr(inp, "tree_hid", None)
        if h is None or h.shape != hid.shape:
            inp.tree_hid = torch.empty_like(hid)
        inp.tree_hid.copy_(hid)


def pass_rows(block: int) -> int:
    """TF_DSV41_DRAFT_ROWS: the rows of a DSpark pass, 1 .. ``block`` (default ``block``)."""

    raw = os.environ.get("TF_DSV41_DRAFT_ROWS", "").strip()
    n = int(raw) if raw else block
    if not 1 <= n <= block:
        raise ValueError(f"TF_DSV41_DRAFT_ROWS={n}: expected 1 to {block}")
    return n


class Drafter:
    """DSpark on ``fw`` (``forward.Forward``): ``ingest`` after each commit, ``propose`` for a round's slots."""

    def __init__(self, fw, w: DraftW, *, k: int = 64) -> None:
        cfg = fw.cfg
        self.fw, self.cfg, self.dev = fw, cfg, fw.device
        self.n = int(cfg.dspark_block_size)
        self.rows = pass_rows(self.n)
        self.noise = int(cfg.dspark_noise_token_id)
        self.window = int(cfg.sliding_window)
        self.ring = next_pow2(self.window + self.n)
        self.k = max(1, min(int(k), 128 // fw.world))
        self.blocks = [B.Block(cfg, lw, fw.device, fw.world) for lw in w.layers]
        w.layers = []
        self.main_proj = B.materialize(w.main_proj, fw.device)
        self.main_norm, self.norm = w.main_norm, w.norm
        self.w1, self.w2, self.cw = w.w1, w.w2, w.conf
        self.rings: list[list] = []                 # slot -> a view a block of ``stacked``
        self.stacked: list = []                     # block -> every slot's ring (slot x ``ring`` rows)
        self.valid: list[int] = []
        self.cuda = torch.device(fw.device).type == "cuda"
        self.rowmode = getattr(fw.csa2, "name", "") == "triton"   # one launch a block over every slot (G8)
        self.last_conf: list[list[float]] = []
        self.head = DraftHead(fw)                   # TF_DSV41_DRAFT_HEAD (``draft_head``)
        self.graphs = None                          # ``draft_graphs.DraftGraphs`` (``decode.DecodeForward.boot``)
        self._inputs: dict = {}
        self.keep_tree = False                      # ``tree.py``: keep each pass's candidates and base logits
        self.last_tree: list | None = None          # [(cand int32 [N, C], base fp32 [N, C])] a slot, caller order
        self.keep_hid = False                       # ``draftlog``: keep the head hidden too (TF_DSV41_DRAFT_LOG_HID)
        self.last_hid: list | None = None           # [bf16 [N, D]] a slot, caller order (with ``keep_hid``)
        self.on_ingest = None                       # ``draftlog`` (TF_DSV41_DRAFT_LOG_TAPS): (slot, start, taps [n, 3 D])
        from . import dsparkdelta

        self.delta = dsparkdelta.maybe_apply(self, int(fw.rank), int(fw.world))     # TF_DSV41_DSPARK_DELTA (off)

    # -- per slot --------------------------------------------------------------------------------------------------
    def _slot(self, slot: int) -> list:
        if len(self.rings) <= slot:                 # restacked for more slots (contents kept; draft graphs drop)
            from . import rowmode

            S = max(slot + 1, len(self.fw.slots))
            rings = [[None] * len(self.blocks) for _ in range(S)]
            stacked = []
            for b in range(len(self.blocks)):
                big, views = rowmode.stack_rings(self.fw.csa2, [r[b] for r in self.rings], self.ring,
                                                 self.cfg.head_dim, self.dev, S)
                stacked.append(big)
                for s in range(S):
                    rings[s][b] = views[s]
            self.rings, self.stacked = rings, stacked
            self.valid += [0] * (S - len(self.valid))
        return self.rings[slot]

    def reset(self, slot: int) -> None:
        self._slot(slot)
        self.valid[slot] = 0
        self.head.reset(slot)

    def observe(self, slot: int, ids) -> None:
        """Committed token ids of the slot (prompt and replies): the trimmed head's fallback rule."""

        self.head.observe(slot, ids)

    def ingest(self, slot: int, start: int, taps: dict) -> None:
        """The committed rows' taps ({layer: [n, D]} at positions start ..) into the slot's context rings."""

        aux = self.cfg.aux_layer_ids
        if not taps or any(L not in taps for L in aux):
            return
        rings = self._slot(slot)
        t = torch.cat([taps[L] for L in aux], -1)
        if self.on_ingest is not None:
            self.on_ingest(slot, start, t)
        skip = max(0, t.shape[0] - self.window)
        t = t[skip:].contiguous()
        if not t.shape[0]:
            return
        eps = self.cfg.rms_norm_eps
        mx = B.rms(self.main_proj(t, N.ACT), self.main_norm, eps)
        win = Win.make(start + skip, t.shape[0], self.dev)
        table = self.fw.tables[0]
        for blk, ring in zip(self.blocks, rings):
            A = blk.attn
            kv = B.rms(A.wkv(mx, N.ACT), A.kv_norm, eps)
            self.fw.csa2.kv_store(kv, table, ring, win, 0, self.ring)

    # -- snapshots (the bounded state's DSpark part) ---------------------------------------------------------------
    def snapshot(self, slot: int, pos: int) -> dict:
        rows = torch.arange(max(0, pos - self.window, self.valid[slot] if slot < len(self.valid) else 0), pos,
                            dtype=torch.long) % self.ring
        out = {}
        if len(rows):
            raws = [r.raw(rows) for r in self._slot(slot)]
            for name in raws[0]:
                out[f"dspark_{name}"] = np.stack([r[name] for r in raws])
        return out

    def restore(self, slot: int, pos: int, arrays: dict) -> None:
        rings = self._slot(slot)
        names = [k[len("dspark_"):] for k in arrays if k.startswith("dspark_")]
        n = arrays[f"dspark_{names[0]}"].shape[1] if names else 0
        self.head.reset(slot)
        if not names or len(rings) != arrays[f"dspark_{names[0]}"].shape[0]:
            self.valid[slot] = pos                  # no rows: the context restarts at the restored position
            return
        rows = torch.arange(pos - n, pos, dtype=torch.long) % self.ring
        for b, ring in enumerate(rings):
            ring.put_raw(rows, {nm: np.ascontiguousarray(arrays[f"dspark_{nm}"][b]) for nm in names})
        self.valid[slot] = pos - n

    # -- one pass --------------------------------------------------------------------------------------------------
    def inputs(self, key) -> DraftInputs:
        """The static inputs of ``key`` = (sorted slots, rows, head variant), made once."""

        inp = self._inputs.get(key)
        if inp is None:
            inp = self._inputs[key] = DraftInputs(self, key)
        return inp

    def _attention(self, blk, x: torch.Tensor, slots, inp: DraftInputs) -> torch.Tensor:
        cfg, A, fw = self.cfg, blk.attn, self.fw
        eps, n, act, acc = cfg.rms_norm_eps, x.shape[0], N.ACT, N.ACC
        table = fw.tables[0]
        fz = None
        if getattr(blk, "fused", None) is not None:     # one launch a shared input (``fused_proj``), the same bits
            from . import fused_proj as FP

            fz = FP.active(blk)
        if fz is not None:
            qa, kva, _ = fz.x(x, False)
        else:
            qa, kva = A.wq_a(x, act), A.wkv(x, act)
        qr = B.rms(qa, A.q_norm, eps)
        kv = B.rms(kva, A.kv_norm, eps)
        q = A.wq_b(qr, act).view(n, -1, cfg.head_dim)
        q = table.apply(q.to(acc), inp.positions, dtype=act)    # no per-head q norm in V4.1 (as blocks.attention)
        b_i = self.blocks.index(blk)
        if inp.rowwin is not None:                  # every slot's rows at once over the stacked rings (G8)
            ring = self.stacked[b_i]
            fw.csa2.kv_store(kv, table, ring, inp.rowwin, 0, self.ring)
            o = fw.csa2.attention(q.contiguous(), ring, inp.tok_all, inp.cnt_all, ring, inp.lo_all, inp.rowwin,
                                  A.sink, table, self.ring, hi=inp.hi_all)
            return self._out(fz, A, o, n)
        o = None if len(slots) == 1 else torch.empty((n, q.shape[1], cfg.head_dim), dtype=act, device=x.device)
        for i, (slot, win, (tok, cnt, lo, hi)) in enumerate(zip(slots, inp.wins, inp.metas)):
            a, b = i * self.rows, (i + 1) * self.rows
            ring = self.rings[slot][b_i]
            fw.csa2.kv_store(kv[a:b], table, ring, win, 0, self.ring)
            oi = fw.csa2.attention(q[a:b].contiguous(), ring, tok, cnt, ring, lo, win, A.sink, table, self.ring,
                                   hi=hi)
            if o is None:
                o = oi
            else:
                o[a:b] = oi
        return self._out(fz, A, o, n)

    @staticmethod
    def _out(fz, A, o, n):
        act, acc = N.ACT, N.ACC
        if fz is not None and getattr(fz, "o", None) is not None:
            z = fz.oproj(o.reshape(n, -1))
        else:
            gl = len(A.wo_a)
            og = o.reshape(n, gl, -1)
            z = torch.cat([A.wo_a[g](og[:, g].contiguous(), act) for g in range(gl)], 1)
        return A.wo_b(z, acc)

    def _device_pass(self, inp: DraftInputs, variant: str):
        """The blocks, the head and the gathered candidates of a staged pass: (cand int32, cval fp32 [R, W K], hid)."""

        fw, cfg, dev = self.fw, self.cfg, self.dev
        slots, R = inp.slots, inp.S * inp.n
        D, hcm, ops = cfg.hidden_size, cfg.hc_mult, fw.hc
        x = fw.embed_rows(inp.ids).repeat(1, hcm).contiguous()
        out = torch.empty((R, D), dtype=N.ACT, device=dev)
        scratch = ops.Scratch(R, dev, D)
        coefs = [ops.Coefs(R, dev), ops.Coefs(R, dev)]
        cur, gathered = 0, None
        for blk in self.blocks:
            ha = ops.Hc(blk.hc_attn.fn, blk.hc_attn.base, blk.hc_attn.scale)
            if gathered is None:
                ops.site(x, ha, blk.attn_norm, out, coefs[1 - cur], scratch, None)
            else:
                ops.boundary(x, x, gathered, coefs[cur], ha, blk.attn_norm, out, coefs[1 - cur], scratch)
            cur = 1 - cur
            gathered = fw.gather_partials(self._attention(blk, out, slots, inp))
            hf = ops.Hc(blk.hc_ffn.fn, blk.hc_ffn.base, blk.hc_ffn.scale)
            ops.boundary(x, x, gathered, coefs[cur], hf, blk.ffn_norm, out, coefs[1 - cur], scratch)
            cur = 1 - cur
            gathered = fw.gather_partials(blk.moe(out))
        ops.final(x, x, gathered, coefs[cur], self.norm, out, scratch, None)
        logits, idmap, id0 = self.head.logits(out, variant)
        cand, cval = self._candidates(logits, idmap, id0)
        return cand, cval, scratch.c[:R]

    def pass_fn(self, inp: DraftInputs, variant: str):
        """The whole pass on the device (blocks, head, candidates, chain into ``inp.out``): what a graph captures."""

        from . import dspark

        S, Nn, D = inp.S, inp.n, self.cfg.hidden_size
        conf = inp.conf if self.cw is not None else None

        def fn():
            cand, cval, hid = self._device_pass(inp, variant)
            if self.keep_tree:                      # before ``chain`` overwrites cval (static buffers: graphs too)
                _keep(inp, cand, cval, hid if self.keep_hid else None)
            dspark.chain(cand.view(S, Nn, -1).contiguous(), cval.view(S, Nn, -1).contiguous(), self.w1, self.w2,
                         inp.anchor, inp.ipar, inp.fpar, inp.draft,
                         hid=hid.reshape(S, Nn, D).contiguous() if conf is not None else None, cw=self.cw, conf=conf,
                         scr=inp.scr)
        return fn

    def propose(self, slots: Sequence[int], anchors: Sequence[int], starts: Sequence[int],
                noises: Sequence | None = None) -> tuple[list[list[int]], list[list[float]]]:
        """Each slot's N drafts after its anchor (the pending token at ``starts[i]``) and their confidences."""

        S, Nn = len(slots), self.rows
        if not S:
            return [], []
        order = sorted(range(S), key=lambda i: int(slots[i]))      # one key a set of slots (graphs)
        sl = tuple(int(slots[i]) for i in order)
        for s in sl:
            self._slot(s)
        noises = noises or [None] * S
        samplings = [sampling_of(noises[i]) if noises[i] else None for i in order]
        from .draft_graphs import pad_slots

        key = ((pad_slots(S) if self.rowmode else sl), Nn, self.head.variant(sl))   # row mode: any slots
        inp = self.inputs(key)
        inp.stage([anchors[i] for i in order], [starts[i] for i in order], [self.valid[s] for s in sl], samplings,
                  self.noise, self.ring, slots=sl)
        if self.cuda and self.w1.shape[1] & (self.w1.shape[1] - 1) == 0:
            fn = self.pass_fn(inp, key[2])
            if self.graphs is not None:
                self.graphs.run(inp, fn)
            else:
                fn()
            drafts, conf = inp.result(self.cw is not None)
        else:
            cand, cval, hid = self._device_pass(inp, key[2])
            if self.keep_tree:
                _keep(inp, cand, cval, hid if self.keep_hid else None)
            D, P = self.cfg.hidden_size, inp.S             # P: the slots padded (row mode); the first S are real
            d, c = chain_host(cand.view(P, Nn, -1)[:S].cpu().numpy(), cval.view(P, Nn, -1)[:S].cpu().numpy(), self.w1,
                              self.w2, [anchors[i] for i in order], samplings, [int(starts[i]) + 1 for i in order],
                              hid.view(P, Nn, D)[:S].cpu() if self.cw is not None else None,
                              None if self.cw is None else self.cw.cpu())
            drafts, conf = d.tolist(), c.tolist()
        if self.cw is None or conf is None:
            conf = [[0.5] * Nn for _ in range(S)]
        back = [0] * S
        for j, i in enumerate(order):
            back[i] = j
        self.tree_of(inp, back)
        drafts = [[int(t) for t in drafts[back[i]]] for i in range(S)]
        conf = [[float(q) for q in conf[back[i]]] for i in range(S)]
        self.last_conf = conf
        return drafts, conf

    def tree_of(self, inp, back: Sequence[int]) -> None:
        """``last_tree``: the pass's (candidates, base logits) [N, C] a slot in the caller's order (``back[i]``: the
        caller's slot i's row in ``inp``), when ``keep_tree`` (``tree.py``); else None."""

        self.last_tree = self.last_hid = None
        if self.keep_tree and getattr(inp, "tree_cand", None) is not None:
            S, Nn = len(back), inp.n
            c = inp.tree_cand.view(inp.S, Nn, -1)[:S].cpu().numpy()
            v = inp.tree_base.view(inp.S, Nn, -1)[:S].cpu().numpy()
            self.last_tree = [(c[back[i]], v[back[i]]) for i in range(S)]
            if self.keep_hid and getattr(inp, "tree_hid", None) is not None:
                h = inp.tree_hid.view(inp.S, Nn, -1)[:S].cpu()
                self.last_hid = [h[back[i]] for i in range(S)]

    def _candidates(self, logits: torch.Tensor, idmap: torch.Tensor | None = None,
                    id0: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Every rank's best K of its head's columns, as token ids (``idmap``: a trimmed head's listed ids, else
        column + ``id0``), gathered (rank order) -> ids int32 / values fp32 [R, W K]."""

        fw = self.fw
        id0 = fw.vocab_lo if id0 is None else id0
        k = min(self.k, logits.shape[1])
        if self.cuda:
            from . import dspark

            ids, vals = dspark.candidates(logits, k, id0)
        else:
            ids, vals = topk_host(logits, k, id0)
        if idmap is not None:
            ids = idmap[ids.long()]
        packed = torch.cat([vals.float(), ids.view(F32)], 1).contiguous()
        g = fw.gather_cols(packed).view(packed.shape[0], fw.world, 2 * k)
        cval = g[:, :, :k].reshape(packed.shape[0], -1).contiguous()
        cand = g[:, :, k:].contiguous().view(torch.int32).reshape(packed.shape[0], -1).contiguous()
        return cand, cval

    def describe(self) -> str:
        return self.head.describe() + ("; " + self.graphs.describe() if self.graphs is not None else "")


__all__ = ["DraftW", "Drafter", "chain_host", "context_meta", "heads_override", "load", "pass_rows", "present",
           "topk_host"]
