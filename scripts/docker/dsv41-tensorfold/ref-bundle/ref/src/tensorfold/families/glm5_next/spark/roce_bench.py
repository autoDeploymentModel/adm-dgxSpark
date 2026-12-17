"""G14: the RoCE all-gather's latency per exchange between the two Sparks, at DeepSeek-V4.1's decode sizes, with bits
checked every op. One process a node, the same arguments but ``--rank`` (the development tree's
(unpublished) G14 comm window, ``micro``):

    python -m tensorfold.families.glm5_next.spark.roce_bench --rank 0 --master 198.51.100.10 --out /out/r0.json
    python -m tensorfold.families.glm5_next.spark.roce_bench --rank 1 --master 198.51.100.10

The transport is whatever ``GLM53_TF_COMM_BACKEND=roce`` + ``GLM53_TF_ROCE_*`` select (``roce.select``, the engine's
own setup, probe included): run it once per variant. Per size (bytes ONE rank sends; default 10k / 20k / 40k / 80k =
1 / 2 / 4 / 8 bf16 rows of 5,120):

- **bits**: the RoCE result == NCCL's for the same inputs (odd offset too);
- **eager** us an op (launch + wait: a sampler exchange);
- **graph** us an op: ``--ops`` exchanges in one CUDA graph (a 1-row window has 81) with ``--work-us`` of GPU sleep
  after each (taken off the result). 0: back to back, the critical path ``stage + T + copy`` an op; ~300: a decode
  segment, the proxy idles between ops as in the engine;
- **checked**: the same graph where a kernel makes each op's payload ``base + counter`` and another counts the peer
  elements that differ from ``peer base + counter`` (a stale slot, a flag ahead of its payload or a lost op shows up),
  ``--reps x --ops`` ops;
- with ``GLM53_TF_ROCE_TRACE`` (or ``--trace N``, which sets it): both ranks' trace rows of the timed replays are
  exchanged over NCCL and rank 0 splits them (``roce_split``: staging / wire / skew an op).

Rank 0 writes ``--out`` (JSON) and prints one ``[G14] micro`` line per size. Exit status 1 on any mismatch or a fall
back to NCCL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _size(tok: str) -> int:
    tok = tok.strip().lower()
    mult = {"k": 1024, "m": 1024 * 1024}.get(tok[-1:], 1)
    return int(float(tok[:-1] if tok[-1:] in "km" else tok) * mult)


def _sleep_cycles_per_us(torch) -> float:
    """GPU sleep cycles a microsecond (``torch.cuda._sleep``), measured."""

    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    torch.cuda._sleep(2_000_000)
    b.record()
    b.synchronize()
    return 2_000_000 / max(1e-3, a.elapsed_time(b) * 1e3)


def _graph(torch, body, warm: int = 2):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    return g


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="G14 RoCE exchange micro-benchmark (two nodes)")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--master", required=True, help="rank 0's address on the link")
    ap.add_argument("--port", type=int, default=29561)
    ap.add_argument("--sizes", default="10k,20k,40k,80k")
    ap.add_argument("--ops", type=int, default=81)
    ap.add_argument("--reps", type=int, default=60, help="timed graph replays a size")
    ap.add_argument("--eager", type=int, default=300)
    ap.add_argument("--work-us", type=float, default=0.0)
    ap.add_argument("--trace", type=int, default=0, help="sets GLM53_TF_ROCE_TRACE (a power of two, e.g. 8192)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.trace:
        os.environ["GLM53_TF_ROCE_TRACE"] = str(a.trace)
    os.environ.setdefault("GLM53_TF_COMM_BACKEND", "roce")

    import torch

    from tensorfold.cuda.comm import NCCL

    from . import roce, roce_split

    torch.cuda.set_device(0)
    base = NCCL(a.rank, 2, a.master, a.port)
    base.barrier()
    comm = roce.select(base)
    rt = getattr(comm, "rt", None)
    s = roce.settings()
    knobs = {k: v for k, v in sorted(os.environ.items()) if k.startswith("GLM53_TF_ROCE_")}
    result = {"rank": a.rank, "knobs": knobs, "settings": s.__dict__, "ops": a.ops, "work_us": a.work_us,
              "transport": "roce" if rt is not None else "nccl", "sizes": {}}
    if rt is None:
        print("[G14] micro: RoCE setup fell back to NCCL (see the roce: lines above)", file=sys.stderr, flush=True)
        if a.out:
            json.dump(result, open(a.out, "w"), indent=1)
        return 1
    cyc = _sleep_cycles_per_us(torch) if a.work_us > 0 else 0.0
    work = int(a.work_us * cyc)
    bad_total = 0
    for n in [_size(t) for t in a.sizes.split(",") if t.strip()]:
        n = max(4, n // 4 * 4)
        e = n // 4                                          # int32 elements a rank
        if n > s.max_bytes:
            result["sizes"][n] = {"skipped": f"above GLM53_TF_ROCE_MAX_KB ({s.max_bytes // 1024} KiB)"}
            continue
        row = {}
        # bits: RoCE == NCCL, aligned and at an odd byte offset
        ok = True
        for off in (0, 1):
            src = torch.empty((n + off,), dtype=torch.uint8, device="cuda")
            src[off:] = roce.pattern(a.rank, n, 3 + off)
            got = torch.empty((2 * n,), dtype=torch.uint8, device="cuda")
            ref = torch.empty_like(got)
            comm.all_gather_fast(src[off:], got)
            base.all_gather(src[off:], ref)
            torch.cuda.synchronize()
            rt.check()
            ok = ok and bool(torch.equal(got, ref))
        row["equal_nccl"] = ok
        # eager
        x = roce.pattern(a.rank, n, 9)
        y = torch.empty((2 * n,), dtype=torch.uint8, device="cuda")
        for _ in range(16):
            comm.all_gather_fast(x, y)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.eager):
            comm.all_gather_fast(x, y)
        torch.cuda.synchronize()
        row["eager_us"] = round((time.perf_counter() - t) / a.eager * 1e6, 2)
        # graph, pure: ``--ops`` exchanges (and the work) only: the latency an op the variants are compared on
        def pure():
            for _ in range(a.ops):
                comm.all_gather_fast(x, y)
                if work:
                    torch.cuda._sleep(work)

        gp = _graph(torch, pure)
        for _ in range(3):
            gp.replay()
        torch.cuda.synchronize()
        done0 = int(rt.ctrl[roce.CTRL_COMPLETED])
        t = time.perf_counter()
        for _ in range(a.reps):
            gp.replay()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        rt.check()
        row["graph_us"] = round(dt / (a.reps * a.ops) * 1e6 - a.work_us, 2)
        del gp
        # trace: both ranks' rows of these timed replays (at most the ring; before more ops overwrite it) -> rank 0
        # splits them (roce_split: staging / wire / skew an op)
        if rt.s.trace:
            done = int(rt.ctrl[roce.CTRL_COMPLETED])
            first = max(done0 + 1, done - rt.s.trace + 1)
            rows = rt.trace_rows(range(first, done + 1))
            both = roce.exchange(base, [[r["seq"], r["start"], r["bell"], r["flag"], r["end"]] for r in rows])
            rr = [[{"seq": q, "start": t0, "bell": b, "flag": f, "end": e2} for q, t0, b, f, e2 in x] for x in both]
            row["split"] = roce_split.split(roce_split.pair(rr[0], rr[1]), ops=a.ops)
            row["trace_rank"] = roce.trace_summary(rr[a.rank], rr[1 - a.rank])
        # graph, checked: payload = base + counter, every op checked against the peer's base + counter
        mine = roce.pattern(a.rank, n, 11).view(torch.int32).clone()
        peer = roce.pattern(1 - a.rank, n, 11).view(torch.int32).clone()
        cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
        send = torch.empty((e,), dtype=torch.int32, device="cuda")
        recv = torch.empty((2 * e,), dtype=torch.int32, device="cuda")
        bad = torch.zeros((1,), dtype=torch.int64, device="cuda")
        lo, hi = (e, 2 * e) if a.rank == 0 else (0, e)

        def body():
            for _ in range(a.ops):
                cnt.add_(1)
                torch.add(mine, cnt, out=send)
                comm.all_gather_fast(send, recv)
                bad.add_((recv[lo:hi] != peer + cnt).sum())
                if work:
                    torch.cuda._sleep(work)

        g = _graph(torch, body)
        bad.zero_()
        cnt.zero_()                                     # both ranks: the same counter sequence from here
        torch.cuda.synchronize()
        base.barrier()
        for _ in range(a.reps):
            g.replay()
        torch.cuda.synchronize()
        rt.check()
        row["checked_ops"] = a.reps * a.ops
        row["mismatches"] = int(bad.item())
        bad_total += row["mismatches"] + (0 if ok else 1)
        del g
        result["sizes"][n] = row
        if a.rank == 0:
            sp = row.get("split", {}).get("per_op_us", {})
            print(f"[G14] micro {n} B: equal_nccl {ok}, eager {row['eager_us']} us, graph {row['graph_us']} us an op "
                  f"({a.ops} ops, work {a.work_us:g} us taken off), mismatches {row['mismatches']} of "
                  f"{row['checked_ops']} checked ops"
                  + (f"; staging {sp.get('staging')} wire {sp.get('wire')} skew {sp.get('skew')} us an op" if sp else ""),
                  flush=True)
    result["stats"] = rt.snapshot()
    if a.out and a.rank == 0:
        json.dump(result, open(a.out, "w"), indent=1, default=str)
    base.barrier()
    return 1 if bad_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
