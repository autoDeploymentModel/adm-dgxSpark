# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""The MoE block of fast prefill runs (``prefill_mm``: ``TF_DSV41_PREFILL_KERNELS=fast``; never decode or verify).

Per segment (R rows, this rank's half of every expert's width):

- router: ``router.route`` in ``TF_DSV41_PREFILL_ROUTER`` mode (split: 2x fused's speed at 2,048 rows, G6), the kit's
  fp16 weights;
- shared expert: three ``exl3.prefill.matmul`` GEMMs over all R rows (W_q decoded once a call instead of once every
  16 rows in the grouped launch), the kit's fp32 SwiGLU clamped at ``limit`` between them;
- routed experts: ``TF_DSV41_FAST_EXPERTS=grouped`` upstream's grouped kernels with the shared slot masked
  (its pick past the table: upstream skips it, its weight 0), or ``tc``: ``x3tc``'s Triton kernels (each expert's
  trellis tile decoded once a k step for up to 64 member rows, full K a program, no split-K partials), or ``gm``:
  ``x3gm``'s CUDA kernels (default since G6; the tile decoded from a cp.async ring straight into the mma A fragment, 64-member passes,
  one 2,048-row block a segment; the grouped kernels for widths it does not cover);
- the sum: the routed slots' weighted sum (in slot order), then + the shared output, fp32.

Row-independent: the router, the grouped kernels and the GEMMs compute a row from that row alone (fixed tiles, fixed
K order), and the sums are elementwise in a fixed order. New arithmetic against the decode path (the shared expert's
sums, the slot order of the combine), hence the fast session tag (``prefill_mm.tag_grid``).
"""

from __future__ import annotations

import torch

from . import pick as P
from . import prefill_mm as PM

F32 = torch.float32


def shared_linears(moe) -> tuple | None:
    """(gate, up, down) of this rank's shared expert as upstream ``Exl3Linear``s on the stored trellis (no copy), or
    None (no shared expert)."""

    got = getattr(moe, "_fast_shared", False)
    if got is not False:
        return got
    from tensorfold.cuda.exl3.linear import Exl3Linear

    m = moe.block.keep[0] if moe.block.keep else None
    shared = getattr(m, "shared", None)
    out = None
    if shared:
        w1, w2, w3 = shared[0]
        mk = (lambda t: Exl3Linear.from_tensors(t.trellis, t.suh, t.svh, t.codebook, device=t.trellis.device,
                                                layout="stored"))
        out = (mk(w1), mk(w3), mk(w2))
    moe._fast_shared = out
    return out


def shared_expert(lins, x: torch.Tensor, limit: float) -> torch.Tensor:
    """fp32 [R, D]: down(silu(min(gate x, limit)) * clamp(up x, +-limit)) through the prefill GEMMs."""

    gate, up, down = lins
    g = PM.matmul(gate, x, F32).clamp_(max=limit)
    u = PM.matmul(up, x, F32).clamp_(min=-limit, max=limit)
    act = torch.nn.functional.silu(g).mul_(u)
    return PM.matmul(down, act, F32)


def forward(moe, x: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """``moe.GpuMoE.__call__`` for a fast prefill run: this rank's partial fp32 [R, D]. ``out_dtype`` (G16
    ``TF_DSV41_PF_COPIES``, bf16): the partial as ONE ``torch.add(routed, shared, out=bf16)`` kernel: the fp32 add of
    ``out += shared`` and the RNE of the ``.to(bf16)`` after it, without the fp32 partial's store and reload."""

    from . import experts as X
    from . import router
    from .moe import row_blocks

    R = x.shape[0]
    x = x.contiguous()
    moe.ensure(R)
    pick, wts = router.route(x, moe.gate, moe.bias, topk=moe.topk, shared=True, scale=moe.scale,
                             mode=router.PREFILL_MODE)
    from . import prune as PR

    rule = PR.rule_for(moe, prefill=True)       # TF_DSV41_EXPERT_PRUNE_PREFILL: dropped slots duplicate the row's
    if rule is not None:                        # top kept expert at weight 0 (x3gm / x3tc read suh at every pick)
        PR.apply(pick, wts, moe.topk, rule, moe.scale, moe.block.ex.count, dup=True)
    wts = P.kit_weights(wts)
    moe.last_pick = pick
    lins = shared_linears(moe)
    if lins is not None:                        # the shared slot leaves the grouped launch: past the table, weight 0
        pick = pick.clone()
        wts = wts.clone()
        pick[:, moe.topk:] = moe.block.ex.count
        wts[:, moe.topk:] = 0.0
    variant = PM.experts_variant()
    out = None
    if variant == 1:
        from . import x3tc

        out = x3tc.routed(moe, x, pick[:, :moe.topk].contiguous(), wts[:, :moe.topk].contiguous(), moe.limit)
    elif variant == 2:                          # x3gm; None: a width / shape it does not cover (the grouped kernels)
        from . import x3gm

        out = x3gm.routed(moe, x, pick[:, :moe.topk].contiguous(), wts[:, :moe.topk].contiguous(), moe.limit)
    if out is None:
        out = torch.empty((R, x.shape[1]), dtype=F32, device=x.device)
        for a, b in row_blocks(R, moe.scratch.rows):
            X.routed(x[a:b], pick[a:b], wts[a:b], moe.block, moe.scratch, out[a:b], b - a, limit=moe.limit)
    if lins is not None:
        shared = shared_expert(lins, x, moe.limit)
        if out_dtype is not None and out_dtype != F32:
            part = torch.empty((R, x.shape[1]), dtype=out_dtype, device=x.device)
            return torch.add(out, shared, out=part)
        out += shared
    return out if out_dtype is None else out.to(out_dtype)


__all__ = ["forward", "shared_expert", "shared_linears"]
