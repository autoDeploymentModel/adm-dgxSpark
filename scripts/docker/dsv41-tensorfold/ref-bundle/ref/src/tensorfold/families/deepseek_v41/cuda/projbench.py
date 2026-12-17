# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Window G7's dense-projection bench on one GPU (``fused_proj``, TF_DSV41_FUSED_PROJ): every attention EXL3
projection of this rank's layers, from the checkpoint, at verify widths R:

- bitwise, for every plan (TF_DSV41_PROJ_PLAN values): each layer's outputs (wq_a, wkv, compressor [kv | score],
  wq_b, indexer wq_b, wo_a's groups, wo_b) fused == unfused, every R; row 0 of an R-row window == the row alone; a
  CUDA graph of the fused layers replayed on new inputs == eager (the split-K counters are left at zero); the drift
  of each plan's outputs from upstream's plan (max |diff| / max |value|);
- speed: ms of a layer's dense projections and of all layers (the window's dense time), unfused vs fused, eager
  and graph-replayed (decode runs graphs), + the launches a window (cost model: docs/DECODE-ROOFLINE.md section 5);
- ``--nvtx``: the measurement inside cudaProfilerStart / Stop, an NVTX range a (mode, R, eager / graph), for
  ``nsys profile --capture-range=cudaProfilerApi``.

    python -m tensorfold.families.deepseek_v41.cuda.projbench --model DIR [--rank 0] [--layers all|0,2,20]
           [--rows 1,2,4,8,16] [--iters 50] [--out projbench.json] [--nvtx] [--plans upstream,long]
    (--plans: TF_DSV41_PROJ_PLAN values, upstream first; with explicit specs separate plans by ";")
    ... projbench --gbps --model DIR [--layers 1,2,20] [--head]    G8 dense: GB/s a shape, x3dn vs upstream vs x3ld

Inputs are random (bf16 x of RMS ~1, the q latent, the attention output): the kernels' time does not depend on
values, and the bits are compared per element.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROWS = (1, 2, 4, 8, 16)
SHOWN = (0, 2, 3, 20, 24)       # 6-bit wq_a / wkv, ratio-2 kv source, reuse, ratio-1 kv source, reindex


def attn_of(cfg, ld, layer: int, device):
    """A ``blocks.Attn`` of upstream ``Exl3Linear`` objects for one layer (the decode path's, no prefill wrapper)."""

    from . import blocks as B
    from . import linear as LN

    a = ld.attn(layer, f"layers.{layer}")
    mk = (lambda x: None if x is None else B.materialize(x, device))
    return B.Attn(mk(a.wq_a), mk(a.wkv), mk(a.wq_b), [mk(w) for w in a.wo_a], mk(a.wo_b), a.q_norm, a.kv_norm,
                  a.sink, mk(a.comp_wkv), mk(a.comp_wgate), a.comp_norm, mk(a.ix_wq_b),
                  None if a.ix_wp is None else LN.Plain(a.ix_wp), mk(a.ix_wk), a.ix_knorm)


def dense(A, G, x, qr, o, fused: bool):
    """The layer's dense EXL3 outputs as ``blocks.attention`` computes them (comp: a kv source's first pass)."""

    import torch

    from . import numerics as N

    act, acc = N.ACT, N.ACC
    comp, ix = A.comp_wkv is not None, A.ix_wq_b is not None
    if fused and G is not None and (G.x4 is not None or not comp):
        qa, kva, proj = G.x(x, comp)
    else:
        qa, kva = A.wq_a(x, act), A.wkv(x, act)
        proj = None
        if comp:
            proj = A.comp_wkv(x, act).to(acc)
            if A.comp_wgate is not None:
                proj = torch.cat([proj, A.comp_wgate(x, act).to(acc)], 1)
    if fused and G is not None and ix and G.q is not None:
        q, qi = G.qproj(qr)
    else:
        q, qi = A.wq_b(qr, act), (A.ix_wq_b(qr, act) if ix else None)
    n, gl = o.shape[0], len(A.wo_a)
    if fused and G is not None and G.o is not None:
        z = G.oproj(o)
    else:
        og = o.reshape(n, gl, -1)
        z = torch.cat([A.wo_a[g](og[:, g].contiguous(), act) for g in range(gl)], 1)
    out = A.wo_b(z, acc)
    return [t for t in (qa, kva, proj, q, qi, z, out) if t is not None]


def launches(A, G, fused: bool) -> int:
    """linear launches of a layer (rot_in launches: the same count)."""

    comp, ix = A.comp_wkv is not None, A.ix_wq_b is not None
    if not fused or G is None:
        return 2 + comp + (A.comp_wgate is not None) + 1 + ix + len(A.wo_a) + 1
    return 1 + 1 + (G.q is None and ix) + (1 if G.o is not None else len(A.wo_a)) + 1


def _graph(fn):
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def _ms(fn, iters: int) -> float:
    import torch

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def bench(model: str, rank: int, layers, rows, iters: int, nvtx: bool, plans=("upstream", "long")) -> dict:
    import torch

    from . import weights as W
    from .config import Config

    torch.cuda.set_device(0)
    cfg = Config.from_file(Path(model) / "config.json")
    ld = W.Loader(cfg, W.Shards(model), rank, 2, "cuda")
    t0 = time.time()
    attns = [(L, attn_of(cfg, ld, L, "cuda")) for L in layers]
    rep: dict = {"rank": rank, "layers": list(layers), "load_s": round(time.time() - t0, 1), "plans": {},
                 "bitwise": True, "row_invariant": True}
    gen = torch.Generator(device="cuda").manual_seed(rank)
    bf = torch.bfloat16
    inputs = {}
    for R in rows:
        inputs[R] = (torch.randn((R, cfg.hidden_size), generator=gen, device="cuda").to(bf),
                     torch.randn((R, cfg.q_lora_rank), generator=gen, device="cuda").to(bf),
                     (torch.randn((R, (cfg.num_attention_heads // 2) * cfg.head_dim), generator=gen,
                                  device="cuda") * 0.3).to(bf))
    if nvtx:                                                    # nsys --capture-range=cudaProfilerApi: the rows
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
    base: dict = {}
    for plan in plans:
        built = set_plan(attns, plan)
        pr = rep["plans"][plan] = {"rows": {}, "launches": {
            "unfused": sum(launches(A, G, False) for _, A, G in built),
            "fused": sum(launches(A, G, True) for _, A, G in built)},
            "not_fused": [L for L, _, G in built if G is None]}
        print(f"[projbench] plan {plan}: {len(built)} layers (loaded in {rep['load_s']} s); linear launches a "
              f"window {pr['launches']['unfused']} -> {pr['launches']['fused']} (rot_in the same)", flush=True)
        for R in rows:
            pr["rows"][R] = measure(rep, built, plan, R, *(t.clone() for t in inputs[R]), iters, base)
    if nvtx:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print(f"[projbench] bitwise (fused == unfused, graph == eager) {rep['bitwise']}; row invariant "
          f"{rep['row_invariant']}", flush=True)
    return rep


def set_plan(attns, plan: str):
    """Every layer's linears at ``plan`` (upstream: ``plan(K, N)``; else TF_DSV41_PROJ_PLAN's syntax), groups
    rebuilt."""

    from tensorfold.cuda.exl3.linear import plan as upstream_plan

    from . import fused_proj as FP

    out = []
    for L, A in attns:
        lins = [FP.lin_of(x) for x in (A.wq_a, A.wkv, A.comp_wkv, A.comp_wgate, A.wq_b, A.ix_wq_b, A.wo_b, *A.wo_a)
                if x is not None]
        for lin in lins:
            lin.split = upstream_plan(lin.k, lin.n)
        if plan != "upstream":
            FP.apply_plan(A, FP.plan_spec({FP.PLAN_ENV: plan}))
        out.append((L, A, FP.build(A)))
    return out


def measure(rep: dict, built, plan: str, R: int, x, qr, o, iters: int, base: dict) -> dict:
    """One plan at R rows: bits (fused == unfused, a row alone == in the window, graph == eager), drift from
    upstream's plan, ms of the window's dense projections (eager / graphed) and of a layer of each kind."""

    import torch

    bf = torch.bfloat16
    row: dict = {"layers": {}}
    drift = 0.0
    for L, A, G in built:
        ref = dense(A, G, x, qr, o, False)
        got = dense(A, G, x, qr, o, True)
        same = len(ref) == len(got) and all(torch.equal(a, b) for a, b in zip(ref, got))
        one = dense(A, G, x[:1], qr[:1], o[:1], True)
        inv = all(torch.equal(a[:1], b) for a, b in zip(got, one))
        rep["bitwise"] &= same
        rep["row_invariant"] &= inv
        if not (same and inv):
            print(f"[projbench] MISMATCH plan {plan} layer {L} R={R}: fused == unfused {same}, row {inv}", flush=True)
        if plan == "upstream":
            base[(L, R)] = [t.float() for t in got]
        elif (L, R) in base:
            for a, b in zip(got, base[(L, R)]):
                drift = max(drift, ((a.float() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item())
    row["drift_vs_upstream"] = drift

    def sweep(fz: bool):
        return [dense(A, G, x, qr, o, fz) for _, A, G in built]

    for mode in ("unfused", "fused"):
        fz = mode == "fused"
        torch.cuda.nvtx.range_push(f"projbench {plan} {mode} R={R} eager")
        eager = _ms(lambda fz=fz: sweep(fz), iters)
        torch.cuda.nvtx.range_pop()
        g, outs = _graph(lambda fz=fz: sweep(fz))
        if fz:                                                  # replays on new inputs == eager, counters at zero
            for t, new in ((x, torch.randn_like(x, dtype=torch.float32).to(bf)), (o, (o * 1.5).to(bf))):
                t.copy_(new)
            g.replay()
            torch.cuda.synchronize()
            want = sweep(True)
            ok = all(torch.equal(a, b) for wl, gl in zip(want, outs) for a, b in zip(wl, gl))
            ok &= all(not (s.counters != 0).any().item() for _, _, G in built if G is not None
                      for s in (G.x2, G.x4, G.q, G.o) if s is not None)
            rep["bitwise"] &= ok
            row["graph_replay_bitwise"] = ok
        torch.cuda.nvtx.range_push(f"projbench {plan} {mode} R={R} graph")
        graphed = _ms(g.replay, iters)
        torch.cuda.nvtx.range_pop()
        row[mode] = {"eager_ms": round(eager, 3), "graph_ms": round(graphed, 3)}
        del g
    kinds = [b for b in built if b[0] in SHOWN] or built[:4]
    for L, A, G in kinds:                                       # a layer of each kind alone (graph), us
        per = {}
        for mode in ("unfused", "fused"):
            g, _ = _graph(lambda A=A, G=G, fz=mode == "fused": dense(A, G, x, qr, o, fz))
            per[mode] = round(_ms(g.replay, iters) * 1e3, 1)
            del g
        row["layers"][L] = per
    u, f = row["unfused"], row["fused"]
    print(f"[projbench] plan {plan} R={R}: dense ms ({len(built)} layers) graph {u['graph_ms']} -> {f['graph_ms']} "
          f"({u['graph_ms'] - f['graph_ms']:+.3f} saved), eager {u['eager_ms']} -> {f['eager_ms']}; drift vs "
          f"upstream {drift:.2e}; us a layer {row['layers']}", flush=True)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="projbench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--rows", default=",".join(map(str, ROWS)))
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="projbench.json")
    ap.add_argument("--nvtx", action="store_true")
    ap.add_argument("--plans", default="upstream,long", help="TF_DSV41_PROJ_PLAN values, upstream first (drift)")
    ap.add_argument("--gbps", action="store_true", help="G8 dense: GB/s a shape, upstream vs x3dn vs x3ld")
    ap.add_argument("--x3ld-layer", type=int, default=3, help="--gbps: the expert layer of x3ld's reference (-1: none)")
    ap.add_argument("--head", action="store_true", help="--gbps: the head too")
    a = ap.parse_args(argv)
    from .config import Config

    cfg = Config.from_file(Path(a.model) / "config.json")
    layers = list(range(cfg.num_hidden_layers)) if a.layers == "all" else [int(v) for v in a.layers.split(",")]
    if a.gbps:                                                  # G8 dense (densebench.py)
        from . import densebench

        rep = densebench.bench(a.model, a.rank, layers, [int(v) for v in a.rows.split(",")], a.iters,
                               None if a.x3ld_layer < 0 else a.x3ld_layer, a.head)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        return 0 if rep["row_invariant"] and rep["drift"] < 2e-2 else 3
    rep = bench(a.model, a.rank, layers, [int(v) for v in a.rows.split(",")], a.iters, a.nvtx,
                [v.strip() for v in a.plans.split(";" if ":" in a.plans else ",")])
    Path(a.out).write_text(json.dumps(rep, indent=1))
    return 0 if rep["bitwise"] and rep["row_invariant"] else 3


if __name__ == "__main__":
    sys.exit(main())
