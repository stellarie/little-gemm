"""Square fp32 sweep: little-gemm against OpenBLAS and torch CPU.

For every size S and thread count this times Y[S,S] = X[S,S] @ W[S,S].T.
  f32           our GEMM on a weight that was packed before the timed region
  f32_pack_gemm our pack plus our GEMM, the cost when the weight is not reused
  openblas_f32  numpy matmul into a preallocated output
  torch_f32     torch.mm into a preallocated output
Each cell is 5 repeats. The median is reported with the min-max spread.
OpenBLAS and torch run in child processes, so no two thread pools overlap.
Percent of the FMA peak comes from roofline.json in report.py.

Usage: uv run --project gemm --group bench python gemm/bench/square.py
       [--quick] [--sizes S ...] [--threads T ...]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (RESULTS_DIR, ig, load_json, machine_info, measure,  # noqa: E402
                      save_json, summarize, system_state, wait_quiet)
from cases import SEED  # noqa: E402

L = ig.lib
SIZES = (256, 512, 1024, 2048, 4096)
SQUARE_THREADS = (1, 8)
CHECK_MAX_SIZE = 512  # the fp64 reference costs too much above this
SETTLE_S = 0.3        # lets the previous thread pool stop spinning


def operands(size: int):
    rng = np.random.default_rng(SEED + size)
    x = rng.standard_normal((size, size), dtype=np.float32)
    w = (rng.standard_normal((size, size), dtype=np.float32) / np.sqrt(size)).astype(np.float32)
    return x, w


def check_product(kernel: str, y, x, w) -> None:
    """A baseline that times another product would give a false ratio."""
    ref = x.astype(np.float64) @ w.astype(np.float64).T
    err = float(np.sqrt(np.mean((np.asarray(y, dtype=np.float64) - ref) ** 2) / np.mean(ref**2)))
    if err > 1e-5:
        raise SystemExit(f"{kernel} size {x.shape[0]}: relative RMS error {err:.2e}")


def row(kernel: str, size: int, threads: int, meas: dict) -> dict:
    wall, cpu = summarize(meas["wall_s"]), summarize(meas["cpu_s"])
    flops = 2.0 * size**3
    print(f"  {kernel:14s} S={size:<5d} t={threads:<2d} {wall['median']*1e6:12.1f} us "
          f"{flops / wall['median'] / 1e9:8.1f} GFLOP/s", file=sys.stderr, flush=True)
    return {"kernel": kernel, "size": size, "threads": threads, "flops": flops,
            "wall_us": wall["median"] * 1e6, "wall_us_min": wall["min"] * 1e6,
            "wall_us_max": wall["max"] * 1e6, "spread_pct": wall["spread_pct"],
            "cpu_us": cpu["median"] * 1e6, "gflops": flops / wall["median"] / 1e9,
            "reps": meas["reps"], "attempts": meas.get("attempts", 1)}


def run_ours(args) -> list[dict]:
    rows = []
    for size in args.sizes:
        x, w = operands(size)
        x = ig.aligned_copy(x)
        packed = ig.f32_pack(w)
        y = ig.aligned_empty((size, size), np.float32)
        px, pw, py = ig.ptr(x), ig.ptr(packed), ig.ptr(y)
        for t in args.threads:
            gemm = partial(L.little_f32_gemm, px, size, pw, size, size, py, t)

            def pack_gemm(t=t):
                L.little_f32_pack_mt(ig.ptr(w), size, size, pw, t)
                L.little_f32_gemm(px, size, pw, size, size, py, t)

            for kernel, call in (("f32", gemm), ("f32_pack_gemm", pack_gemm)):
                if size <= CHECK_MAX_SIZE:
                    call()
                    check_product(kernel, y, x, w)
                rows.append(row(kernel, size, t, measure(call, args.repeats, args.min_time)))
    return rows


def run_openblas(args):
    from threadpoolctl import threadpool_limits

    from openblas_rows import dense_call, openblas_info

    info, rows = openblas_info(), []
    for size in args.sizes:
        x, w = operands(size)
        y = np.empty((size, size), dtype=np.float32)
        call = dense_call(x, w, y)
        for t in args.threads:
            with threadpool_limits(limits=t, user_api="blas"):
                time.sleep(SETTLE_S)
                if size <= CHECK_MAX_SIZE:
                    call()
                    check_product("openblas_f32", y, x, w)
                rows.append(row("openblas_f32", size, t, measure(call, args.repeats, args.min_time)))
    return {"openblas": info}, rows


def run_torch(args):
    import torch

    from torch_rows import dense_call

    torch.set_grad_enabled(False)
    rows = []
    for size in args.sizes:
        x, w = operands(size)
        y = torch.empty(size, size)
        call = dense_call(torch.from_numpy(x), torch.from_numpy(w), y)
        for t in args.threads:
            torch.set_num_threads(t)
            time.sleep(SETTLE_S)
            if size <= CHECK_MAX_SIZE:
                call()
                check_product("torch_f32", y.numpy(), x, w)
            rows.append(row("torch_f32", size, t, measure(call, args.repeats, args.min_time)))
    return {"torch": torch.__version__}, rows


def run_child(name: str, args) -> None:
    extra, rows = {"openblas": run_openblas, "torch": run_torch}[name](args)
    save_json(args.out, {**extra, "rows": rows})


def spawn_child(name: str, args, tmp: Path) -> dict:
    cmd = [sys.executable, str(Path(__file__)), "--child", name, "--out", str(tmp),
           "--repeats", str(args.repeats), "--min-time", str(args.min_time),
           "--sizes", *map(str, args.sizes), "--threads", *map(str, args.threads)]
    print(f"running {name} in a subprocess ...")
    subprocess.run(cmd, check=True)
    return load_json(tmp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 repeats, short runs (smoke test)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-time", type=float, default=0.08)
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    ap.add_argument("--threads", type=int, nargs="*", default=list(SQUARE_THREADS))
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--no-openblas", action="store_true")
    ap.add_argument("--wait-quiet", type=float, default=60.0,
                    help="wait up to SEC seconds for total CPU load under 20 percent (0 = do not wait)")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "square.json")
    ap.add_argument("--child", choices=("openblas", "torch"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.quick:
        args.repeats, args.min_time = 2, 0.02
    if args.child:
        run_child(args.child, args)
        return

    info = machine_info()
    print("machine:", info)
    if args.wait_quiet:
        print("wait-quiet:", wait_quiet(args.wait_quiet))
    loads = [system_state("start")]
    print(f"load at start: total {loads[0]['cpu_percent_total']}%")

    print("[ours]", file=sys.stderr)
    rows = run_ours(args)
    loads.append(system_state("after our kernels"))
    extra = {}
    for name, skip in (("openblas", args.no_openblas), ("torch", args.no_torch)):
        if skip:
            continue
        res = spawn_child(name, args, RESULTS_DIR / f"square_{name}.json")
        rows.extend(res.pop("rows"))
        extra.update(res)
        loads.append(system_state(f"after {name}"))

    for ld in loads:
        print(f"load {ld['label']:18s}: total {ld['cpu_percent_total']:5.1f}%  busiest core {ld['cpu_percent_max_core']:5.1f}%")
    save_json(args.out, {"machine": info, "loads": loads, "args": {k: str(v) for k, v in vars(args).items()},
                         **extra, "rows": rows})
    print("saved", args.out)


if __name__ == "__main__":
    main()
