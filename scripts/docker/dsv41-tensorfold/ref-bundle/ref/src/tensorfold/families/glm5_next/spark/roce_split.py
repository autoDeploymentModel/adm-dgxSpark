"""G14: where one RoCE exchange's time goes, from both ranks' per-op trace rows (``roce.Runtime.trace_rows``, a
``rocedump`` line's ``rows_of``, or ``roce_bench --trace``). Pure Python: no torch, no numpy, no CUDA, so the window
scripts can run it on the host.

The model (one op, two ranks; kernel clocks are compared only within a rank)
------------------------------------------------------------------------------
Per rank r the kernel stamps start / doorbell / flags seen / end, so ``stage_r`` = doorbell - start (prologue,
staging copy, ordering), ``wait_r`` = flags seen - doorbell, ``copy_r`` = end - flags seen (copy-out, tail). Let ``s``
be how much later rank 1 rang than rank 0 (true time, unknown) and ``T`` the one-way transport: a doorbell to the
peer's GPU seeing the flag (proxy notice + posts + NIC read + wire + NIC write + the GPU's poll). Then

    wait_0 = max(e, s + T),    wait_1 = max(e, T - s)          (e: a wait whose flag is already there, one poll)

so while |s| <= T both ranks wait and ``(wait_0 + wait_1) / 2 = T`` exactly, whatever s is; once |s| > T the late
rank waits ~e and the mean is ``(|s| + T + e) / 2``. Two consequences:

- The exchange's critical path is ``stage + T + copy`` per op, NOT the late rank's kernel time (``stage + e +
  copy``, the "p10 7.5 us" floor of REWRITE-PLAN 1.1): even with perfectly equal compute the ranks alternate (the rank
  that waited leaves T later, so it rings T later next time), one waiting ~2 T and the other ~e. The transport T is
  therefore part of the measured "wait", and it is a comm cost, not skew.
- ``excess = mean_wait - T`` (>= 0) is the part of the wait that rank skew beyond the transport adds. That is the
  load-balance share: no transport change removes it.

``split`` estimates T (``t_source``) from the ops where both ranks waited (the smaller wait clearly above the poll
floor: there the mean is exactly T); else, if the ranks wait alike, the median mean wait ("symmetric"); else
``t_us`` if given (the micro-benchmark's T at the same size, ``roce_bench``); else, while the later rank changes
sides, a low percentile of the mean ("alternating": with |s| ~ T flipping sides the mean is still T). When ONE rank is
late almost every time (``one_sided``) the waits alone cannot separate T from the skew: without ``t_us`` the low
percentile is only an upper bound on T (the skew is understated) and the verdict says so. It splits an average rank's exchange time into ``staging`` (stage + copy), ``wire`` (T) and ``skew`` (the
excess), per op and for ``ops`` ops a window, plus each rank's own mean wait. ``verdict`` names the larger share.
"""

from __future__ import annotations

import json


def _pct(v: list, q: float) -> float:
    if not v:
        return 0.0
    v = sorted(v)
    return float(v[min(len(v) - 1, max(0, int(q * (len(v) - 1) + 0.5)))])


def _mean(v: list) -> float:
    return sum(v) / len(v) if v else 0.0


def components(row: dict) -> dict | None:
    """A trace row (ns stamps) -> {seq, stage, wait, copy, total} in us; None for an incomplete or torn row."""

    t0, bell, flag, end = (int(row.get(k) or 0) for k in ("start", "bell", "flag", "end"))
    if not (t0 and bell and flag and end) or not (t0 <= bell <= flag <= end) or end - t0 > 50_000_000:
        return None
    return {"seq": int(row["seq"]), "stage": (bell - t0) / 1e3, "wait": (flag - bell) / 1e3,
            "copy": (end - flag) / 1e3, "total": (end - t0) / 1e3}


def pair(rows0: list, rows1: list) -> list[dict]:
    """Both ranks' rows -> per seq both ranks' components (seqs present and sane on both)."""

    a = {c["seq"]: c for c in (components(r) for r in rows0) if c}
    b = {c["seq"]: c for c in (components(r) for r in rows1) if c}
    return [{"seq": q, "r0": a[q], "r1": b[q]} for q in sorted(set(a) & set(b))]


def split(pairs: list[dict], ops: int = 81, floor_us: float | None = None, t_us: float | None = None) -> dict:
    """Staging / wire / skew per op (us) and per window of ``ops`` exchanges (ms), from ``pair``'s output.

    ``floor_us``: a wait that found its flag already there (default: the 10th percentile of the smaller wait, at least
    0.3 us). T comes from the ops whose smaller wait exceeds max(1 us, 2 x floor) when they are >= 10% of the ops,
    else ``t_us`` when given (``t_source`` "given"), else the 20th percentile of the mean wait (``t_source``
    "upper bound")."""

    n = len(pairs)
    if n == 0:
        return {"n": 0}
    w0 = [p["r0"]["wait"] for p in pairs]
    w1 = [p["r1"]["wait"] for p in pairs]
    lo = [min(a, b) for a, b in zip(w0, w1)]
    mean = [(a + b) / 2 for a, b in zip(w0, w1)]
    floor = min(max(0.3, _pct(lo, 0.05)), 1.5) if floor_us is None else float(floor_us)
    both = [m for m, x in zip(mean, lo) if x > floor + 0.5]           # the late rank waited too: mean == T
    uneven = [(a, b) for a, b in zip(w0, w1) if abs(a - b) > 0.2]
    frac1 = sum(1 for a, b in uneven if a > b) / len(uneven) if uneven else 0.5   # rank 1 rang later
    one_sided = len(uneven) >= n // 2 and (frac1 >= 0.8 or frac1 <= 0.2) and \
        sum(1 for x in lo if x <= floor + 0.5) >= 0.8 * n
    if len(both) >= max(3, n // 10):
        T, source = _pct(both, 0.5), "both waited"
    elif len(uneven) < max(3, n // 10):
        T, source = _pct(mean, 0.5), "symmetric"                       # the ranks wait alike: mean == T
    elif t_us is not None:
        T, source = float(t_us), "given"
    elif not one_sided:
        T, source = _pct(mean, 0.2), "alternating"                     # |s| ~ T flipping sides: mean == T
    else:
        T, source = _pct(mean, 0.2), "upper bound"
    exact = source in ("both waited", "symmetric", "alternating")
    stage = [(p["r0"]["stage"] + p["r1"]["stage"]) / 2 for p in pairs]
    copy = [(p["r0"]["copy"] + p["r1"]["copy"]) / 2 for p in pairs]
    excess = [max(0.0, m - T) for m in mean]
    total = [(p["r0"]["total"] + p["r1"]["total"]) / 2 for p in pairs]
    big = [(a, b) for a, b in zip(w0, w1) if abs(a - b) / 2 > T]
    big_late1 = sum(1 for a, b in big if a > b)
    staging = _mean(stage) + _mean(copy)
    skew = _mean(excess)
    out = {
        "n": n, "floor_us": round(floor, 2), "t_exact": exact, "t_source": source, "t_ops": len(both),
        "one_sided": one_sided,
        "rank_mean_wait_us": [round(_mean(w0), 2), round(_mean(w1), 2)],
        "per_op_us": {"stage": round(_mean(stage), 2), "copy": round(_mean(copy), 2), "staging": round(staging, 2),
                      "wire": round(T, 2), "skew": round(skew, 2), "total": round(_mean(total), 2),
                      "late_rank_kernel_p50": round(_pct([p["r0"]["stage"] + l + p["r0"]["copy"] if w0[i] <= w1[i]
                                                          else p["r1"]["stage"] + l + p["r1"]["copy"]
                                                          for i, (p, l) in enumerate(zip(pairs, lo))], 0.5), 2)},
        "p50_us": {"stage": round(_pct(stage, 0.5), 2), "copy": round(_pct(copy, 0.5), 2),
                   "wait_r0": round(_pct(w0, 0.5), 2), "wait_r1": round(_pct(w1, 0.5), 2),
                   "mean_wait": round(_pct(mean, 0.5), 2), "excess": round(_pct(excess, 0.5), 2)},
        "p90_us": {"mean_wait": round(_pct(mean, 0.9), 2), "excess": round(_pct(excess, 0.9), 2)},
        "rank1_later_frac": round(frac1, 3),
        "big_skew_ops": len(big), "big_skew_rank1_later_frac": round(big_late1 / len(big), 3) if big else None,
    }
    out["window_ms"] = {k: round(v * ops / 1e3, 3) for k, v in (("staging", staging), ("wire", T), ("skew", skew),
                                                                ("total", _mean(total)))}
    out["verdict"] = verdict(out)
    return out


def verdict(s: dict) -> str:
    """The larger of wire and skew above the late rank's own kernel time (the REWRITE-PLAN floor), in words."""

    if not s.get("n"):
        return "no paired ops"
    po = s["per_op_us"]
    wire, skew, staging = po["wire"], po["skew"], po["staging"]
    above = wire + skew
    who = ""
    f = s.get("big_skew_rank1_later_frac")
    if f is not None and s.get("big_skew_ops", 0) >= max(10, s["n"] // 20) and (f >= 0.7 or f <= 0.3):
        who = f"; in {s['big_skew_ops']} ops with skew > T, rank {1 if f >= 0.7 else 0} rang later {max(f, 1 - f):.0%}"
    src = s.get("t_source", "both waited" if s.get("t_exact") else "upper bound")
    bound = {"both waited": "", "symmetric": "", "alternating": " (T from alternating ops)",
             "given": " (T from the micro-benchmark: few ops where both ranks waited)",
             "upper bound": " (T is an UPPER bound, so skew is understated: few ops where both ranks waited; pass "
                            "the micro-benchmark's T)"}[src]
    if above <= 0:
        return "no wait above the late rank's kernel time"
    if s.get("one_sided") and src == "upper bound":
        late = 1 if s.get("rank1_later_frac", 0.5) >= 0.5 else 0
        frac = max(s.get("rank1_later_frac", 0.5), 1 - s.get("rank1_later_frac", 0.5))
        waits = s.get("rank_mean_wait_us", [0, 0])
        return (f"ONE-SIDED SKEW: rank {late} rang later in {frac:.0%} of the ops and rank {1 - late} waits "
                f"{waits[1 - late]:.1f} us an op; T cannot be separated from the skew here: give the micro-benchmark's "
                f"T (t_us). If T is a few us, the rest is rank {late}'s work running long: load balance, not comm")
    if skew >= 0.5 * above:
        return (f"SKEW: {skew:.1f} of the {above:.1f} us an op above the late rank's kernel is rank skew beyond the "
                f"transport (wire {wire:.1f}){bound}{who}. That share is load balance (which rank's work runs long, "
                f"and where), not comm")
    if staging > wire:
        return (f"STAGING: the kernels' own stage + copy ({staging:.1f} us an op) exceed the wire ({wire:.1f}) and the "
                f"skew ({skew:.1f}){bound}: the kernel-side fixed cost (GLM53_TF_ROCE_FAST) is the lever")
    return (f"WIRE: the one-way transport ({wire:.1f} us an op: proxy notice, posts, NIC, poll) is the larger part "
            f"above the floor (skew {skew:.1f}, staging {staging:.1f}){bound}: comm levers (proxy pinning, pollers, "
            f"a GPU-initiated post)")


def load_rows(path: str) -> list[dict]:
    """Rows from a JSON list of rows, a ``{"rows": [...]}`` object, or JSONL (rocedump lines: ``rows`` or G14's
    base64 ``stamps``); later lines win per seq."""

    text = open(path).read().strip()
    if not text:
        return []
    try:
        items = [json.loads(text)]
    except ValueError:                                  # JSONL
        items = [json.loads(x) for x in text.splitlines() if x.strip()]
    by = {}
    for it in items:
        if isinstance(it, list):
            rows = it
        elif "stamps" in it:
            rows = _rows_of_stamps(it)
        else:
            rows = it.get("rows", [])
        for r in rows:
            by[int(r["seq"])] = r
    return [by[q] for q in sorted(by)]


def _rows_of_stamps(line: dict) -> list[dict]:
    import base64
    import struct

    raw = base64.b64decode(line["stamps"])
    vals = struct.unpack(f"<{len(raw) // 8}q", raw)
    return [{"seq": int(line["first"]) + i, "start": vals[4 * i], "bell": vals[4 * i + 1], "flag": vals[4 * i + 2],
             "end": vals[4 * i + 3]} for i in range(len(vals) // 4)]


def main(argv: list | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rank0")
    ap.add_argument("rank1")
    ap.add_argument("--ops", type=int, default=81, help="exchanges a window (DeepSeek-V4.1 1-row: 81)")
    ap.add_argument("--t-us", type=float, default=None, help="the transport T (us) from roce_bench at this size")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    s = split(pair(load_rows(a.rank0), load_rows(a.rank1)), ops=a.ops, t_us=a.t_us)
    print(json.dumps(s, indent=1))
    if a.json:
        json.dump(s, open(a.json, "w"), indent=1)
    return 0 if s.get("n") else 1


if __name__ == "__main__":
    raise SystemExit(main())
