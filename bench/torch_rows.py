"""Torch CPU fp32 baseline rows. Run by shapes.py in its own process, so the
torch OpenMP pool and our OpenMP pool never overlap in time.

Dense rows use torch.mm into a preallocated output (the call a Linear layer
makes). MoE rows use a sorted per-expert loop, the fastest pure-torch layout in
research/05-deepgemm.md section 4.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchlib import THREADS, measure, save_json  # noqa: E402
from cases import (DENSE, M_LIST, MOE, SEED, model_bytes, ms_of, pool_copies,  # noqa: E402
                   route, weight_bytes_dense, weight_bytes_moe)


# Intel OpenMP workers spin for KMP_BLOCKTIME (200 ms) after a region. Without
# a pause, the spinners of the previous thread count would be billed to this
# row as CPU time.
SETTLE_S = 0.3


def dense_call(x, w, y):
    """Y = X @ W.T into a preallocated Y, the call a Linear layer makes."""
    w_t = w.T
    return lambda: torch.mm(x, w_t, out=y)


def torch_moe(x, idx, gw, wg, wu, wd, e_count):
    t, topk = idx.shape
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = torch.div(order, topk, rounding_mode="floor")
    counts = torch.bincount(flat, minlength=e_count).tolist()
    xs = x[tok]
    out_sorted = torch.empty(t * topk, x.shape[1])
    start = 0
    for e in range(e_count):
        c = counts[e]
        if c == 0:
            continue
        xe = xs[start:start + c]
        g = xe @ wg[e].T
        u = xe @ wu[e].T
        out_sorted[start:start + c] = (F.silu(g) * u) @ wd[e].T
        start += c
    weights = gw.reshape(-1)[order].unsqueeze(1)
    y = torch.zeros_like(x)
    y.index_add_(0, tok, out_sorted * weights)
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-time", type=float, default=0.08)
    ap.add_argument("--threads", type=int, nargs="*", default=list(THREADS))
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    rows: list[dict] = []
    print(f"torch {torch.__version__}, mkl={torch.backends.mkl.is_available()}, "
          f"default threads={torch.get_num_threads()}", file=sys.stderr)

    # ---- dense ------------------------------------------------------------
    for si, d in enumerate(DENSE):
        if args.only and args.only not in d.name:
            continue
        rng = np.random.default_rng(SEED + si)
        w = (rng.standard_normal((d.n, d.k), dtype=np.float32) / np.sqrt(d.k)).astype(np.float32)
        wt = torch.from_numpy(w)
        for m in ms_of(d):
            if args.quick and m == 16:
                continue
            x = torch.from_numpy(rng.standard_normal((m, d.k), dtype=np.float32))
            y = torch.empty(m, d.n)
            for regime in (("hot", "model") if m == 1 else ("hot",)):
                if regime == "model":
                    total = model_bytes(d.model, "torch_f32")
                    p = pool_copies(weight_bytes_dense("torch_f32", d.n, d.k), total)
                    pool = [wt.clone() for _ in range(p)]
                    resident = total
                else:
                    pool, resident = [wt], 0
                for t in args.threads:
                    torch.set_num_threads(t)
                    calls = [dense_call(x, w, y) for w in pool]
                    cyc = itertools.cycle(calls)
                    call = calls[0] if len(calls) == 1 else (lambda: next(cyc)())
                    time.sleep(SETTLE_S)
                    meas = measure(call, args.repeats, args.min_time)
                    rows.append({"kernel": "torch_f32", "shape": d.name, "kind": "dense",
                                 "n": d.n, "k": d.k, "m": m, "threads": t, "regime": regime,
                                 "resident_bytes": resident, **meas})
                    print(f"torch {d.name} m={m} {regime} t={t}: {np.median(meas['wall_s'])*1e6:.1f} us",
                          file=sys.stderr)

    # ---- moe --------------------------------------------------------------
    for si, mo in enumerate(MOE):
        if args.only and args.only not in mo.name:
            continue
        rng = np.random.default_rng(SEED + 100 + si)
        mk = lambda *s: torch.from_numpy((rng.standard_normal(s, dtype=np.float32) * 0.2).astype(np.float32))  # noqa: E731
        wg, wu, wd = mk(mo.e, mo.f, mo.h), mk(mo.e, mo.f, mo.h), mk(mo.e, mo.h, mo.f)
        for m in M_LIST:
            if args.quick and m == 16:
                continue
            x = torch.from_numpy(rng.standard_normal((m, mo.h), dtype=np.float32))
            for regime in (("hot", "model") if m == 1 else ("hot",)):
                if regime == "model":
                    total = model_bytes(mo.model, "torch_f32")
                    p = pool_copies(weight_bytes_moe("moe_torch_f32", mo), total)
                    pool = []
                    for _ in range(p):
                        i, g = route(1, mo.e, mo.topk, rng)
                        if mo.e == 8:
                            i = np.stack([rng.choice(mo.e, size=mo.topk, replace=False)]).astype(np.int32)
                        pool.append((wg.clone(), wu.clone(), wd.clone(), torch.from_numpy(i.astype(np.int64)),
                                     torch.from_numpy(g)))
                    resident = total
                    active = mo.topk
                else:
                    i, g = route(m, mo.e, mo.topk, rng)
                    pool = [(wg, wu, wd, torch.from_numpy(i.astype(np.int64)), torch.from_numpy(g))]
                    resident = 0
                    active = int(len(np.unique(i)))
                for t in args.threads:
                    torch.set_num_threads(t)
                    cyc = itertools.cycle(pool)

                    def call():
                        a, b, c, ii, gg = next(cyc)
                        return torch_moe(x, ii, gg, a, b, c, mo.e)

                    time.sleep(SETTLE_S)
                    meas = measure(call, args.repeats, args.min_time)
                    rows.append({"kernel": "moe_torch_f32", "shape": mo.name, "kind": "moe",
                                 "m": m, "threads": t, "regime": regime, "resident_bytes": resident,
                                 "active_experts": active, **meas})
                    print(f"torch {mo.name} m={m} {regime} t={t}: {np.median(meas['wall_s'])*1e6:.1f} us",
                          file=sys.stderr)

    save_json(args.out, {"torch": torch.__version__, "threads_default": torch.get_num_threads(),
                         "rows": rows})


if __name__ == "__main__":
    main()
