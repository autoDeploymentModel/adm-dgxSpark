# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Window G6's routed-expert prefill bench on one GPU: a real layer's routed experts (this rank's half, from the
checkpoint) at prefill block widths, the three fast-prefill kernels side by side:

- grouped: upstream's grouped kernels (the decode path's), 1,024-row blocks, the shared slot masked (``prefill_moe``);
- tc: ``x3tc`` (Triton); gm: ``x3gm`` (CUDA, every configuration at the widest width);
- per kernel: ms a call, TFLOP/s, trellis GB/s, the DRAM floor (``x3gm.floor_bytes`` at 235 GB/s) and its ratio;
- gm's correctness on the real weights: vs grouped (rel max, the gate < 3e-3), a row subset == the same rows in the
  block (row independence), repeats and every configuration bit for bit.

    python -m tensorfold.families.deepseek_v41.cuda.gmbench --model DIR [--layers 3,20] [--rank 0]
        [--rows 512,1024,2048,4096] [--iters 10] [--out gmbench.json]

Rows come from the real router on random activations.

G16 4K tile sweep (``--sweep``): every x3gm configuration (``x3gm.GU_TILES`` x ``DN_TILES`` that fit the layer's
widths) at each row block (one block: ``rows`` = R), in the scratch arena the 4K path uses (``moe.arena_scratch``),
bitwise against G6's pair at the same block, ms a call (median of ``--reps`` timings of ``--iters`` calls); the best
pair a row block, and with ``--tune-out FILE`` the tuning table TF_DSV41_GM_TUNE reads (the 2,048-row entry stays
G6's: the production numbers; the 4,096-row entry = the best pair over the layers, by total ms).

    python -m tensorfold.families.deepseek_v41.cuda.gmbench --model DIR --sweep [--layers 3,20,30]
        [--rows 2048,4096] [--tune-out gm_tune.json] [--out sweep.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GBPS = 235.0
REL_GATE = 3e-3


def _time(fn, iters: int) -> float:
    import torch

    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def bench_layer(model: str, layer: int, rank: int, rows, iters: int) -> dict:
    import torch

    from . import blocks as B
    from . import experts as X
    from . import router, x3gm, x3tc
    from . import weights as W
    from .config import Config

    torch.cuda.set_device(0)
    cfg = Config.from_file(Path(model) / "config.json")
    m = W.Loader(cfg, W.Shards(model), rank, 2, "cuda").moe(layer, f"layers.{layer}")
    block = B.gpu_experts(cfg, m, layer, 2, "cuda")
    s = X.scratch(block, 1024)                     # the forward's shared scratch (1,024-row blocks, 7 slots)
    _, topk = cfg.experts_of(layer)
    E, lim = block.ex.count - block.geom.shared, cfg.swiglu_limit
    shx = bool(torch.equal(m.w1.suh, m.w3.suh))
    tbytes = sum(t.trellis.numel() * 2 for t in (m.w1, m.w3, m.w2))
    gen = torch.Generator(device="cuda").manual_seed(200 + layer)
    out: dict = {"layer": layer, "rank": rank, "k2_gu": x3gm.k2_of(m.w1.trellis), "k2_d": x3gm.k2_of(m.w2.trellis),
                 "shx": shx, "trellis_gb": round(tbytes / 1e9, 3), "supported": x3gm.supported(m.w1, m.w3, m.w2),
                 "rows": {}}
    print(f"layer {layer} rank {rank}: K2 gu {out['k2_gu']} dn {out['k2_d']}, gate/up share suh: {shx}, "
          f"routed trellis {out['trellis_gb']} GB", flush=True)
    for R in rows:
        x = (torch.randn((R, cfg.hidden_size), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        pick, wts = router.route(x, m.gate, m.bias, topk=topk, shared=True, scale=cfg.routed_scaling_factor)
        pr, wr = pick[:, :topk].contiguous(), wts[:, :topk].float().contiguous()
        pg, wg = pick.clone(), wts.clone()
        pg[:, topk:] = block.ex.count
        wg[:, topk:] = 0.0
        cnt = torch.bincount(pr.reshape(-1).long(), minlength=E)

        def grouped(x=x, pg=pg, wg=wg, R=R):
            o = torch.empty((R, cfg.hidden_size), dtype=torch.float32, device="cuda")
            for a in range(0, R, 1024):
                b = min(R, a + 1024)
                X.routed(x[a:b], pg[a:b], wg[a:b], block, s, o[a:b], b - a, limit=lim)
            return o

        def tc(x=x, pr=pr, wr=wr):
            return x3tc.run(x, pr, wr, m.w1, m.w3, m.w2, lim, scratch=s)

        def gm(c=None, x=x, pr=pr, wr=wr):
            return x3gm.run(x, pr, wr, m.w1, m.w3, m.w2, lim, scratch=s, shx=shx, cfg=c)

        floor = x3gm.floor_bytes(R, tbytes, topk, cfg.hidden_size, m.w1.trellis.shape[2] * 16, 1 if shx else 2)
        row = {"members_mean": round(float(cnt.float().mean()), 1), "members_max": int(cnt.max()),
               "floor_ms": round(floor / GBPS / 1e6, 3)}
        ref = grouped()
        got = gm()
        row["gm_rel_vs_grouped"] = float((got - ref).abs().max() / ref.abs().max())
        sub = torch.arange(0, R, 7, device="cuda")
        row["gm_rows_independent"] = bool(torch.equal(
            x3gm.run(x[sub], pr[sub], wr[sub], m.w1, m.w3, m.w2, lim, scratch=s, shx=shx), got[sub]))
        row["gm_repeat"] = bool(torch.equal(gm(), got))
        for name, fn in (("grouped", grouped), ("tc", tc), ("gm", gm)):
            ms = _time(fn, iters if name != "tc" else max(2, iters // 4))
            row[name] = {"ms": round(ms, 3), "tflops": round(x3gm.flops(R, topk) / ms / 1e9, 1),
                         "trellis_gbps": round(tbytes / ms / 1e6, 1), "x_floor": round(ms / row["floor_ms"], 2)}
        if R == max(rows):
            row["gm_cfgs"] = {}
            for gu in (0, 1):
                for dn in (0, 1):
                    for ticket in (True, False):
                        c = dict(x3gm.config(), gu=gu, dn=dn, ticket=ticket)
                        same = bool(torch.equal(gm(c), got))
                        row["gm_cfgs"][f"{gu},{dn},{int(ticket)}"] = {"ms": round(_time(lambda c=c: gm(c), iters), 3),
                                                                     "bitwise": same}
        row["pass"] = (row["gm_rel_vs_grouped"] < REL_GATE and row["gm_rows_independent"] and row["gm_repeat"]
                       and all(v["bitwise"] for v in row.get("gm_cfgs", {}).values()))
        out["rows"][R] = row
        print(f"[gmbench] L{layer} R={R}: members mean {row['members_mean']} max {row['members_max']}; floor "
              f"{row['floor_ms']} ms; grouped {row['grouped']['ms']} ms, tc {row['tc']['ms']} ms, "
              f"gm {row['gm']['ms']} ms "
              f"({row['gm']['tflops']} TFLOP/s, {row['gm']['x_floor']}x floor); gm vs grouped rel "
              f"{row['gm_rel_vs_grouped']:.2e}, rows {'==' if row['gm_rows_independent'] else 'DIFFER'}"
              + (f"; cfgs {row['gm_cfgs']}" if "gm_cfgs" in row else ""), flush=True)
    out["pass"] = all(r["pass"] for r in out["rows"].values())
    return out


def sweep_layer(model: str, layer: int, rank: int, rows, iters: int, reps: int = 3) -> dict:
    """G16 4K: every configuration of the layer's widths at each row block, in the 4K arena (see the docstring)."""

    import statistics

    import torch

    from . import blocks as B
    from . import moe as MO
    from . import router, x3gm
    from . import weights as W
    from .config import Config

    torch.cuda.set_device(0)
    cfg = Config.from_file(Path(model) / "config.json")
    m = W.Loader(cfg, W.Shards(model), rank, 2, "cuda").moe(layer, f"layers.{layer}")
    block = B.gpu_experts(cfg, m, layer, 2, "cuda")
    _, topk = cfg.experts_of(layer)
    lim = cfg.swiglu_limit
    shx = bool(torch.equal(m.w1.suh, m.w3.suh))
    k2gu, k2d = x3gm.k2_of(m.w1.trellis), x3gm.k2_of(m.w2.trellis)
    D, I = cfg.hidden_size, m.w1.trellis.shape[2] * 16
    need = max(sum(x3gm.need_bytes(R, topk, D, I, 1 if shx else 2)) for R in rows)
    s = MO.arena_scratch(block, 1024, "cuda", need)        # the 4K path's scratch: 1,024-row grouped + the arena
    tbytes = sum(t.trellis.numel() * 2 for t in (m.w1, m.w3, m.w2))
    gen = torch.Generator(device="cuda").manual_seed(300 + layer)
    out: dict = {"layer": layer, "rank": rank, "k2_gu": k2gu, "k2_d": k2d, "shx": shx, "rows": {}}
    for R in rows:
        x = (torch.randn((R, D), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        pick, wts = router.route(x, m.gate, m.bias, topk=topk, shared=True, scale=cfg.routed_scaling_factor)
        pr, wr = pick[:, :topk].contiguous(), wts[:, :topk].float().contiguous()
        cnt = torch.bincount(pr.reshape(-1).long(), minlength=block.ex.count - block.geom.shared)
        g6 = (0 if shx else 1, 0)

        def gm(gu, dn, x=x, pr=pr, wr=wr, R=R):
            c = dict(x3gm.config(), gu=gu, dn=dn, rows=R)
            return x3gm.run(x, pr, wr, m.w1, m.w3, m.w2, lim, scratch=s, shx=shx, cfg=c)

        want = gm(*g6).clone()
        cells = {}
        for gu in x3gm.GU_TILES:
            if not x3gm.fits("gu", gu, k2gu, 1 if shx else 2):
                continue
            for dn in x3gm.DN_TILES:
                if not x3gm.fits("dn", dn, k2d):
                    continue
                same = bool(torch.equal(gm(gu, dn), want))
                ms = statistics.median(_time(lambda gu=gu, dn=dn: gm(gu, dn), iters) for _ in range(reps))
                cells[f"{gu},{dn}"] = {"ms": round(ms, 3), "bitwise": same,
                                       "passes_gu": int(x3gm.plan(pr, cnt.numel(), x3gm.bm_of("gu", gu))[4][0]),
                                       "trellis_gbps": round(tbytes / ms / 1e6, 1)}
        best = min(cells, key=lambda k: cells[k]["ms"])
        floor = x3gm.floor_bytes(R, tbytes, topk, D, I, 1 if shx else 2) / GBPS / 1e6
        out["rows"][R] = {"members_mean": round(float(cnt.float().mean()), 1), "members_max": int(cnt.max()),
                          "floor_ms": round(floor, 3), "g6": f"{g6[0]},{g6[1]}", "best": best, "cells": cells,
                          "pass": all(c["bitwise"] for c in cells.values())}
        print(f"[gmbench sweep] L{layer} R={R}: members mean {out['rows'][R]['members_mean']}; floor {floor:.2f} ms; "
              f"G6 {g6} {cells[f'{g6[0]},{g6[1]}']['ms']} ms; best {best} {cells[best]['ms']} ms; bitwise "
              f"{'all' if out['rows'][R]['pass'] else 'NOT ALL'}", flush=True)
    out["pass"] = all(r["pass"] for r in out["rows"].values())
    return out


def tune_table(layers: list[dict], rows: int = 4096) -> dict:
    """The tuning table over the swept layers: the 4,096-row pair with the least total ms (by shx: "shx:A/B" when the
    layers differ), the 2,048-row entry G6's."""

    tot: dict = {}
    for lay in layers:
        cells = lay["rows"].get(rows, lay["rows"].get(str(rows), {})).get("cells", {})
        for k, v in cells.items():
            if v["bitwise"]:
                tot.setdefault((lay["shx"], k), []).append(v["ms"])
    best = {}
    for shx in (True, False):
        cand = {k: sum(v) for (s, k), v in tot.items() if s == shx}
        if cand:
            best[shx] = min(cand, key=cand.get)
    if not best:
        raise ValueError(f"no bitwise configuration at {rows} rows")
    dns = {int(v.split(",")[1]) for v in best.values()}
    gu_of = {s: int(v.split(",")[0]) for s, v in best.items()}
    a, b = gu_of.get(True, gu_of.get(False)), gu_of.get(False, gu_of.get(True))
    dn = min(dns)
    return {"tune": [[0, None, 0], [48, f"shx:{a}/{b}", dn]], "from": {f"shx={int(k)}": v for k, v in best.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="3,20")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--rows", default="512,1024,2048,4096")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--sweep", action="store_true", help="G16 4K: every x3gm tile configuration (see above)")
    ap.add_argument("--tune-out", default="", help="--sweep: write the tuning table (TF_DSV41_GM_TUNE) here")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rows = [int(v) for v in a.rows.split(",") if v]
    if a.sweep:
        rep = {"layers": [sweep_layer(a.model, int(L), a.rank, rows, a.iters, a.reps)
                          for L in a.layers.split(",") if L]}
        rep["pass"] = all(r["pass"] for r in rep["layers"])
        if a.tune_out and max(rows) >= 4096:
            t = tune_table(rep["layers"], 4096)
            rep["tune"] = t
            Path(a.tune_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.tune_out).write_text(json.dumps(t, indent=1))
            print(f"[gmbench sweep] tuning table -> {a.tune_out}: {t}", flush=True)
    else:
        rep = {"layers": [bench_layer(a.model, int(L), a.rank, rows, a.iters) for L in a.layers.split(",") if L]}
        rep["pass"] = all(r["pass"] for r in rep["layers"])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({"pass": rep["pass"]}), flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
