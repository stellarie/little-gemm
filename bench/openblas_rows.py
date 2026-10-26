"""OpenBLAS fp32 baseline rows. Run by shapes.py in its own process, so the
OpenBLAS pthread pool and our OpenMP pool never overlap in time.

Dense rows call numpy matmul into a preallocated output. numpy hands the
transposed weight view to cblas_sgemm as a transpose flag, so no copy runs.
The OpenBLAS build comes from numpy. The row file records its version and the
core type it picked.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

from benchlib import THREADS, measure, save_json  # noqa: E402
from cases import (DENSE, SEED, model_bytes, ms_of, pool_copies,  # noqa: E402
                   weight_bytes_dense)

# OpenBLAS workers spin after a region. Without a pause, the spinners of the
# previous thread count would be billed to this row as CPU time.
SETTLE_S = 0.3


def dense_call(x, w, y):
    """Y = X @ W.T into a preallocated Y, the call a Linear layer makes."""
    w_t = w.T
    return lambda: np.matmul(x, w_t, out=y)


def openblas_info() -> dict:
    infos = [i for i in threadpool_info() if i["internal_api"] == "openblas"]
    if not infos:
        raise SystemExit("numpy has no OpenBLAS build; the baseline would time another library")
    i = infos[0]
    return {"version": i["version"], "architecture": i["architecture"],
            "threading_layer": i["threading_layer"], "num_threads": i["num_threads"],
            "filepath": i["filepath"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-time", type=float, default=0.08)
    ap.add_argument("--threads", type=int, nargs="*", default=list(THREADS))
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    info = openblas_info()
    print(f"openblas {info['version']}, core {info['architecture']}, "
          f"{info['threading_layer']}, default threads={info['num_threads']}", file=sys.stderr)

    rows: list[dict] = []
    for si, d in enumerate(DENSE):
        if args.only and args.only not in d.name:
            continue
        rng = np.random.default_rng(SEED + si)
        w = (rng.standard_normal((d.n, d.k), dtype=np.float32) / np.sqrt(d.k)).astype(np.float32)
        for m in ms_of(d):
            if args.quick and m == 16:
                continue
            x = rng.standard_normal((m, d.k), dtype=np.float32)
            y = np.empty((m, d.n), dtype=np.float32)
            for regime in (("hot", "model") if m == 1 else ("hot",)):
                if regime == "model":
                    total = model_bytes(d.model, "torch_f32")
                    p = pool_copies(weight_bytes_dense("openblas_f32", d.n, d.k), total)
                    pool = [w.copy() for _ in range(p)]
                    resident = total
                else:
                    pool, resident = [w], 0
                for t in args.threads:
                    with threadpool_limits(limits=t, user_api="blas"):
                        calls = [dense_call(x, wi, y) for wi in pool]
                        cyc = itertools.cycle(calls)
                        call = calls[0] if len(calls) == 1 else (lambda: next(cyc)())
                        time.sleep(SETTLE_S)
                        meas = measure(call, args.repeats, args.min_time)
                    rows.append({"kernel": "openblas_f32", "shape": d.name, "kind": "dense",
                                 "n": d.n, "k": d.k, "m": m, "threads": t, "regime": regime,
                                 "resident_bytes": resident, **meas})
                    print(f"openblas {d.name} m={m} {regime} t={t}: "
                          f"{np.median(meas['wall_s'])*1e6:.1f} us", file=sys.stderr)

    save_json(args.out, {"openblas": info, "rows": rows})


if __name__ == "__main__":
    main()
