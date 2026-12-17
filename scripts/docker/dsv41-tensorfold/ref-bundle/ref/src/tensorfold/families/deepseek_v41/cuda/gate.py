# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Milestone M1's gates on the real checkpoint, two ranks (run on both Sparks at once, like the server):

    python -m tensorfold.families.deepseek_v41.cuda.gate --model DIR --rank R --master ADDR [--port P]
        --capture oracle-kit.json --out report.json [--decode 256] [--prompts 8]

1. teacher-forced top-1: our argmax after every prompt position against the kit's ``prompt_logprobs`` rank-1 token
   (the oracle captured in the baseline window), over the whole 2,048 tokens and over each prompt's first copy (the
   prompts repeat their text, so later copies are easy); also the kit's top-1 in our top-5 and the logprob error;
2. greedy replies (``--decode`` tokens after each prompt's first copy), recorded for the comparison with the kit's
   (the oracle has no kit replies: that comparison needs a kit capture of greedy replies);
3. row invariance on the real weights: one prompt's logits in prefill windows of ``chunk`` rows == windows of 8 ==
   one row at a time, bit for bit, on both ranks;
4. serial decode tok/s (the floor: the kit's SPEC_METHOD=none);
5. boot seconds (the engine's construction, prepared folder or checkpoint).

Rank 0 writes the report; exit status 0 when gates 1 (whole prompts), 3 and 4 pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TOP1 = 0.99
DECODE_FLOOR = 23.0              # tok/s: the kit's serial decode (SPEC_METHOD=none), ENGINE-PLAN section 11 M1


def period(ids: list[int]) -> int:
    """The first copy's length after BOS (the capture repeats BOS + text to length), or the whole prompt."""

    n = len(ids)
    for k in range(1, n - 1):
        if all(ids[1 + i] == ids[1 + i + k] for i in range(n - 1 - k)):
            return k
    return n - 1


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2 ** 20
    return -1.0


def first_divergence(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class Scorer:
    """Per prompt row: our global top-1 / top-5, and our logprob of the kit's top-1 (both ranks call every step)."""

    def __init__(self, eng) -> None:
        self.eng = eng

    def _gather(self, x):
        import torch

        from tensorfold.cuda.comm import fast_gather

        x = x.contiguous()
        out = torch.empty((2 * x.numel(),), dtype=x.dtype, device=x.device)
        fast_gather(self.eng.comm, x.view(-1), out)
        return out.view(2, *x.shape)

    def rows(self, logits, kit_top1) -> tuple[list[int], list[list[int]], list[float]]:
        import torch

        from . import pick as P

        fw = self.eng.fw
        lg = logits.float()
        vals, ids = P.top(lg, 5)
        ids = ids + fw.vocab_lo
        lse = torch.logsumexp(lg, -1)
        local = kit_top1 - fw.vocab_lo
        ok = (local >= 0) & (local < lg.shape[1])
        at = torch.where(ok, lg.gather(1, local.clamp(0, lg.shape[1] - 1)[:, None])[:, 0],
                         torch.full_like(lse, float("-inf")))
        packed = torch.cat([vals, ids.to(torch.float32), lse[:, None], at[:, None]], 1)
        g = self._gather(packed).cpu().double()
        v = torch.cat([g[0, :, :5], g[1, :, :5]], 1)
        t = torch.cat([g[0, :, 5:10], g[1, :, 5:10]], 1).long()
        top5, top1 = [], []
        for r in range(v.shape[0]):
            o = sorted(range(10), key=lambda j: (-float(v[r, j]), int(t[r, j])))
            top5.append([int(t[r, j]) for j in o[:5]])
            top1.append(top5[-1][0])
        gl = torch.logaddexp(g[0, :, 10], g[1, :, 10])
        lp = torch.maximum(g[0, :, 11], g[1, :, 11]) - gl
        return top1, top5, lp.tolist()


def run(a, comm=None, device: str = "cuda") -> int:
    import torch

    from .engine import Dsv41Engine

    t0 = time.time()
    eng = Dsv41Engine(Path(a.model), rank=a.rank, master=a.master, port=a.port, context=a.context, comm=comm,
                      device=device, serving=False)
    cuda = eng.device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    boot = time.time() - t0
    launch = float(os.environ.get("TF_DSV41_LAUNCH_T0", "0") or 0)
    mem = {"after_boot_alloc_gib": round(torch.cuda.memory_allocated() / 2 ** 30, 2) if cuda else None,
           "after_boot_reserved_gib": round(torch.cuda.memory_reserved() / 2 ** 30, 2) if cuda else None,
           "mem_available_after_boot_gib": round(mem_available_gib(), 2)}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    mins = [mem_available_gib()]
    rec = json.loads(Path(a.capture).read_text()) if a.rank == 0 else None
    if getattr(a, "profile", 0):        # debugging: where a serial decode step's time goes (rank 0 prints)
        ids = eng._share(rec["prompts"][0]["ids"][:256] if a.rank == 0 else None)
        eng.fw.reset()
        lg = eng.fw.prompt(ids)
        tok = int(eng.choose(lg, [len(ids)], None)[0])
        for _ in range(8):
            lg = eng.fw.step([tok])
        sync()
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t1 = time.time()
            for _ in range(a.profile):
                lg = eng.fw.step([tok])
                tok = int(eng.choose(lg, [0], None)[0])
            sync()
            dt = (time.time() - t1) / a.profile
        from .forward import Seg
        t2 = time.time()
        for _ in range(20):
            eng.fw._engram_inputs([Seg(0, eng.fw.slots[0].pos, (tok,))])
        sync()
        te = (time.time() - t2) / 20
        if a.rank == 0:
            print(f"profile: {1e3 * dt:.1f} ms a step; Engram inputs (host hash + reads + gather) {1e3 * te:.2f} ms",
                  flush=True)
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40), flush=True)
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30), flush=True)
        return 0
    if getattr(a, "trace", ""):         # debugging: the streams after every block for the first N tokens of prompts
        n_tok, plist = a.trace.split(":")
        n_tok = int(n_tok)
        for p in [int(x) for x in plist.split(",")]:
            ids = eng._share(rec["prompts"][p]["ids"][:n_tok] if a.rank == 0 else None)
            eng.fw.reset()
            eng.fw.trace = {}
            out = []
            for s0 in range(0, len(ids), eng.fw.chunk):
                lg = eng.fw.step(ids[s0:s0 + eng.fw.chunk])
                from .forward import greedy
                out.append(greedy(eng.fw, lg).cpu())
            if a.rank == 0:
                torch.save({L: t.float().cpu() for L, t in eng.fw.trace.items()} | {"top1": torch.cat(out)},
                           str(Path(a.out).parent / f"ours-p{p}-n{n_tok}.pt"))
            eng.fw.trace = None
        return 0
    n = eng._share([min(a.prompts, len(rec["prompts"]))] if a.rank == 0 else None)[0]
    sc = Scorer(eng)
    report: dict = {"boot_s": round(boot, 1), "launch_to_ready_s": round(time.time() - launch, 1) if launch else None,
                    "knobs": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("TF_DSV41_", "GLM53_TF_"))},
                    "prompts": []}
    agree = total = first_agree = first_total = top5 = 0
    errs: list[float] = []
    for p in range(n):
        ids = eng._share(rec["prompts"][p]["ids"] if a.rank == 0 else None)
        kit = eng._share([(e["top"][0][0] if e and e.get("top") else -1)
                          for e in rec["prompts"][p]["positions"]] if a.rank == 0 else None)
        ours, ours5, lps = [], [], []

        def every(start, logits, kit=kit, ids=ids):
            nxt = torch.tensor([kit[start + i + 1] if start + i + 1 < len(ids) else -1
                                for i in range(logits.shape[0])], device=logits.device)
            t1, t5, lp = sc.rows(logits, nxt)
            ours.extend(t1)
            ours5.extend(t5)
            lps.extend(lp)
            mins.append(mem_available_gib())

        eng.fw.reset()
        tp = time.time()
        eng.fw.prompt(ids, every=every)
        sync()
        prefill_s = time.time() - tp
        per = period(ids)
        pa = pt = fa = ft = 0
        miss = []
        for i in range(len(ids) - 1):
            k = kit[i + 1]
            if k < 0:
                continue
            hit = ours[i] == k
            pa, pt = pa + hit, pt + 1
            if not hit and a.rank == 0:
                top = rec["prompts"][p]["positions"][i + 1]["top"]
                miss.append([i + 1, k, ours[i], round(top[0][1] - top[1][1], 4) if len(top) > 1 else None,
                             round(lps[i], 4)])
            top5 += k in ours5[i]
            errs.append(abs(lps[i] - rec["prompts"][p]["positions"][i + 1]["top"][0][1]) if a.rank == 0 else 0.0)
            if i + 1 <= per:
                fa, ft = fa + hit, ft + 1
        agree, total, first_agree, first_total = agree + pa, total + pt, first_agree + fa, first_total + ft
        reply: list[int] = []
        stats = {"decode_tok_s": None}
        if a.decode > 0:
            stats = eng._run(ids[:1 + per], a.decode, None, False, lambda new: reply.extend(new) and False)
        mins.append(mem_available_gib())
        report["prompts"].append({"tokens": len(ids), "first_copy": per, "top1": pa / max(pt, 1),
                                  "top1_first_copy": fa / max(ft, 1), "prefill_s": round(prefill_s, 2),
                                  "prefill_tok_s": round(len(ids) / max(prefill_s, 1e-9), 1),
                                  "greedy_reply": reply, "decode_tok_s": stats["decode_tok_s"],
                                  "misses": miss})
        if a.rank == 0:
            print(f"prompt {p}: top-1 {pa / max(pt, 1):.4f} (first copy of {per}: {fa / max(ft, 1):.4f}), "
                  f"prefill {prefill_s:.1f}s, decode {stats['decode_tok_s']} tok/s", flush=True)
    # row invariance on the real weights: one prompt in windows of chunk / 8 / 1 rows
    ids = eng._share(rec["prompts"][0]["ids"][:2 * eng.fw.chunk + 3] if a.rank == 0 else None)
    if getattr(a, "invariance", True):
        outs = []
        for size in (eng.fw.chunk, 8, 1):
            eng.fw.reset()
            got = []
            for s in range(0, len(ids), size):
                got.append(eng.fw.step(ids[s:s + size]).clone())
            outs.append(torch.cat(got))
        same = [int(torch.equal(outs[0], outs[1])), int(torch.equal(outs[0], outs[2]))]
        if not all(same):
            for j, o in ((1, outs[1]), (2, outs[2])):
                d = (o - outs[0]).abs().amax(-1)
                bad = (d > 0).nonzero().flatten().tolist()
                print(f"[rank {a.rank}] invariance: windows {(8, 1)[j - 1]}: {len(bad)} rows differ, first "
                      f"{bad[:8]}, max |d| {float(d.max()):.3g}", flush=True)
        both = eng._gather_ints(same)
    else:
        both = [[0, 0], [0, 0]]
    invariant = all(both[0]) and all(both[1])
    tok_s = [p["decode_tok_s"] for p in report["prompts"] if p["decode_tok_s"]]
    report.update({
        "top1_agreement": agree / max(total, 1), "top1_first_copy": first_agree / max(first_total, 1),
        "kit_top1_in_our_top5": top5 / max(total, 1), "positions": total,
        "median_abs_logprob_err": sorted(errs)[len(errs) // 2] if errs else None,
        "row_invariance": {"windows_of_8": bool(both[0][0] and both[1][0]), "one_row": bool(both[0][1] and both[1][1]),
                           "rows": len(ids)},
        "decode_tok_s_median": sorted(tok_s)[len(tok_s) // 2] if tok_s else None,
        "memory": {**mem, "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None,
                   "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if cuda else None,
                   "workspace_peak_gib": round((torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated())
                                               / 2 ** 30, 2) if cuda else None,
                   "mem_available_min_gib": round(min(mins), 2)},
        "gates": {}})
    mems = eng._gather_ints([int(report["memory"]["mem_available_min_gib"] * 100),
                             int((report["memory"]["peak_reserved_gib"] or 0) * 100)])
    report["memory"]["per_rank_mem_available_min_gib"] = [m[0] / 100 for m in mems]
    report["memory"]["per_rank_peak_reserved_gib"] = [m[1] / 100 for m in mems]
    if getattr(a, "kit_replies", "") and a.rank == 0:
        kit_r = json.loads(Path(a.kit_replies).read_text())["replies"]
        div = [first_divergence(p["greedy_reply"], k) for p, k in zip(report["prompts"], kit_r)]
        full = [d >= min(len(p["greedy_reply"]), len(k)) for d, p, k in zip(div, report["prompts"], kit_r)]
        report["greedy_vs_kit"] = {"first_divergence": div, "identical": full, "identical_n": sum(full)}
    g = report["gates"]
    g["top1"] = report["top1_agreement"] >= TOP1
    g["row_invariance"] = invariant
    g["decode_floor"] = (report["decode_tok_s_median"] or 0) >= DECODE_FLOOR
    g["boot_le_90s"] = boot <= 90
    g["boot_le_60s"] = boot <= 60
    if "greedy_vs_kit" in report:
        g["greedy_6_of_8"] = report["greedy_vs_kit"]["identical_n"] >= 6
    report["pass"] = bool(g["top1"] and g["row_invariance"] and g["decode_floor"])
    if a.rank == 0:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1))
        print(json.dumps({k: v for k, v in report.items() if k != "prompts"}, indent=1), flush=True)
    a.report = report
    return 0 if report["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--port", type=int, default=29561)
    ap.add_argument("--capture", default="", help="the kit's oracle (rank 0)")
    ap.add_argument("--out", default="m1-report.json")
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--no-invariance", dest="invariance", action="store_false", help="skip gate 3 (A/B runs)")
    ap.add_argument("--kit-replies", default="", help="the kit's greedy replies (oracle greedy capture), rank 0")
    ap.add_argument("--profile", type=int, default=0, help="debugging: profile N serial decode steps")
    ap.add_argument("--trace", default="", help="N:p,q debugging: save the streams after every block (rank 0)")
    a = ap.parse_args(argv)
    if a.rank == 0 and not a.capture:
        ap.error("rank 0 needs --capture")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
