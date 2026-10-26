"""Kernel benchmark at nano, little-mini, and littlest shapes.

For every kernel, shape, token count M (1, 16, 512), and thread count
(1, 2, 4, 8, 16) this measures:
  time, GFLOP/s, GB/s, percent of the measured roofline, and CPU-seconds
  per 1,000 tokens. The littlest cases also run M=2048 and the two backward
  products of training. Torch CPU fp32 and OpenBLAS fp32 run the same cases,
  each in its own process.

Each cell is 5 repeats. The median is reported with the min-max spread.
Other workers share this CPU, so the load at bench time is recorded.

Percent of roofline = achieved GFLOP/s / min(compute peak, arithmetic
intensity * bandwidth). The compute peak is the FMA peak for fp32 kernels and
the int8 dot peak for q8 and t2. The bandwidth level (L2, L3, DRAM) follows
from the bytes that are resident between calls. See RESULTS.md.

Usage: uv run --project gemm --group bench python gemm/bench/shapes.py [--quick]
       [--no-torch] [--no-openblas]
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (RESULTS_DIR, THREADS, binding_overhead_s, ig, load_json,  # noqa: E402
                      machine_info, measure, save_json, system_state, wait_quiet)
import cases as C  # noqa: E402

L = ig.lib


def aligned_x(rng, m, k):
    x = ig.aligned_empty((m, k), np.float32)
    x[...] = rng.standard_normal((m, k), dtype=np.float32)
    return x



# ---- dense -----------------------------------------------------------------

def dense_arrays(w: np.ndarray) -> dict:
    tern, ts = ig.t2_quantize(w)
    wq, ws = ig.q8_quantize(w)
    return {
        "f32": (ig.f32_pack(w),),
        "q8": (wq, ws), "q8_deq": (wq, ws),
        "t2": (ig.t2_pack(tern), ts), "t2_deq": (ig.t2_pack(tern), ts),
    }


def dense_call(kernel: str, arrs: tuple, x, y, m: int, n: int, k: int, t: int):
    px, py = ig.ptr(x), ig.ptr(y)
    fn = {"f32": L.little_f32_gemm, "q8": L.little_q8_gemm, "q8_deq": L.little_q8_gemm_deq,
          "t2": L.little_t2_gemm, "t2_deq": L.little_t2_gemm_deq}[kernel]
    if kernel == "f32":
        return partial(fn, px, m, ig.ptr(arrs[0]), n, k, py, t)
    return partial(fn, px, m, ig.ptr(arrs[0]), ig.ptr(arrs[1]), n, k, py, t)


def run_dense(d: C.Dense, args, rows: list, overhead_s: float) -> None:
    rng = np.random.default_rng(C.SEED + C.DENSE.index(d))
    w = (rng.standard_normal((d.n, d.k), dtype=np.float32) / np.sqrt(d.k)).astype(np.float32)
    base = dense_arrays(w)
    for m in C.ms_of(d):
        if args.quick and m == 16:
            continue
        x = aligned_x(rng, m, d.k)
        y = ig.aligned_empty((m, d.n), np.float32)
        for regime in (("hot", "model") if m == 1 else ("hot",)):
            for kernel in C.kernels_of(d):
                if kernel.endswith("_deq") and m == 1:
                    continue
                if regime == "model":
                    fmt = C.kernel_fmt(kernel)
                    total = C.model_bytes(d.model, fmt)
                    p = C.pool_copies(C.weight_bytes_dense(kernel, d.n, d.k), total)
                    pool = [tuple(ig.aligned_copy(a) for a in base[kernel]) for _ in range(p)]
                    resident = total
                else:
                    pool, resident = [base[kernel]], 0
                for t in args.threads:
                    calls = [dense_call(kernel, a, x, y, m, d.n, d.k, t) for a in pool]
                    cyc = itertools.cycle(calls)
                    call = calls[0] if len(calls) == 1 else (lambda: next(cyc)())
                    meas = measure(call, args.repeats, args.min_time)
                    meas["wall_s"] = [max(v - overhead_s, 1e-9) for v in meas["wall_s"]]
                    meas["cpu_s"] = [max(v - overhead_s, 1e-9) for v in meas["cpu_s"]]
                    rows.append({"kernel": kernel, "shape": d.name, "kind": "dense", "n": d.n,
                                 "k": d.k, "m": m, "threads": t, "regime": regime,
                                 "resident_bytes": resident, **meas})
                    progress(rows[-1])


# ---- moe -------------------------------------------------------------------

def run_moe(mo: C.Moe, args, rows: list, overhead_s: float) -> None:
    rng = np.random.default_rng(C.SEED + 100 + C.MOE.index(mo))
    mk = lambda *s: (rng.standard_normal(s, dtype=np.float32) * 0.2).astype(np.float32)  # noqa: E731
    wg, wu, wd = mk(mo.e, mo.f, mo.h), mk(mo.e, mo.f, mo.h), mk(mo.e, mo.h, mo.f)
    packs = {kernel: ig.moe_pack(C.MOE_FMT[kernel], wg, wu, wd) for kernel in C.OUR_MOE_KERNELS}
    for m in C.M_LIST:
        if args.quick and m == 16:
            continue
        x = aligned_x(rng, m, mo.h)
        y = ig.aligned_empty((m, mo.h), np.float32)
        for regime in (("hot", "model") if m == 1 else ("hot",)):
            for kernel in C.OUR_MOE_KERNELS:
                fmt = C.MOE_FMT[kernel]
                if regime == "model":
                    total = C.model_bytes(mo.model, C.kernel_fmt(kernel))
                    p = C.pool_copies(C.weight_bytes_moe(kernel, mo), total)
                    pool = []
                    for _ in range(p):
                        idx = np.stack([rng.choice(mo.e, size=mo.topk, replace=False)]).astype(np.int32)
                        gw = np.full((1, mo.topk), 1.0 / mo.topk, dtype=np.float32)
                        arrs = {k_: (None if v is None else ig.aligned_copy(v)) for k_, v in packs[kernel].items()
                                if k_ != "fmt"}
                        pool.append((arrs, idx, gw))
                    resident, active = total, mo.topk
                else:
                    idx, gw = C.route(m, mo.e, mo.topk, rng)
                    arrs = {k_: v for k_, v in packs[kernel].items() if k_ != "fmt"}
                    pool = [(arrs, idx, gw)]
                    resident, active = 0, int(len(np.unique(idx)))
                for t in args.threads:
                    calls = []
                    for arrs, idx, gw in pool:
                        calls.append(partial(
                            L.little_moe_grouped, fmt, ig.ptr(x), m, mo.h, mo.f, mo.e, mo.topk,
                            ig.ptr(idx), ig.ptr(gw), ig.ptr(arrs["g"]), ig.ptr(arrs["g_s"]),
                            ig.ptr(arrs["u"]), ig.ptr(arrs["u_s"]), ig.ptr(arrs["d"]),
                            ig.ptr(arrs["d_s"]), ig.ptr(y), t))
                    cyc = itertools.cycle(calls)
                    call = calls[0] if len(calls) == 1 else (lambda: next(cyc)())
                    meas = measure(call, args.repeats, args.min_time)
                    meas["wall_s"] = [max(v - overhead_s, 1e-9) for v in meas["wall_s"]]
                    meas["cpu_s"] = [max(v - overhead_s, 1e-9) for v in meas["cpu_s"]]
                    rows.append({"kernel": kernel, "shape": mo.name, "kind": "moe", "m": m,
                                 "threads": t, "regime": regime, "resident_bytes": resident,
                                 "active_experts": active, **meas})
                    progress(rows[-1])


def progress(raw: dict) -> None:
    print(f"  {raw['kernel']:14s} {raw['shape']:22s} m={raw['m']:<4d} {raw['regime']:5s} "
          f"t={raw['threads']:<2d} {np.median(raw['wall_s'])*1e6:10.1f} us", file=sys.stderr, flush=True)


# ---- reporting -------------------------------------------------------------

def group_rows(rows: list[dict]):
    g = defaultdict(list)
    for r in rows:
        g[(r["kernel"], r["shape"], r["m"], r["regime"])].append(r)
    for v in g.values():
        v.sort(key=lambda r: r["threads"])
    return g


def best_by(rows: list[dict], key: str) -> dict:
    return min(rows, key=lambda r: r[key])


def print_main_table(rows: list[dict]) -> None:
    """One line per kernel, shape, M, regime at the cheapest thread count."""
    groups = group_rows(rows)
    torch_by = {(s, m, rg, t): r for (k, s, m, rg), rs in groups.items()
                if k in ("torch_f32", "moe_torch_f32") for r in rs for t in [r["threads"]]}
    blas_by = {(s, m, rg, t): r for (k, s, m, rg), rs in groups.items()
               if k == "openblas_f32" for r in rs for t in [r["threads"]]}
    hdr = (f"{'kernel':13s} {'shape':20s} {'N x K':>10s} {'M':>4s} {'reg':>5s} {'T*':>3s} "
           f"{'time us':>9s} {'spread%':>7s} {'GFLOP/s':>8s} {'GB/s':>7s} {'%roof':>6s} {'bound':>7s} "
           f"{'lvl':>4s} {'cpu-s/1k':>9s} {'vs torch':>8s} {'vs blas':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for (kernel, shape, m, regime), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0])):
        b = best_by(rs, "cpu_s_per_1k_tok")
        tk = torch_by.get((shape, m, regime, b["threads"]))
        bl = blas_by.get((shape, m, regime, b["threads"]))
        ours = kernel not in ("torch_f32", "moe_torch_f32", "openblas_f32")
        vs = f"{tk['wall_us'] / b['wall_us']:7.2f}x" if tk and ours else "       -"
        vb = f"{bl['wall_us'] / b['wall_us']:7.2f}x" if bl and ours else "       -"
        nk = f"{b['n']}x{b['k']}" if b["n"] else "-"
        print(f"{kernel:13s} {shape:20s} {nk:>10s} {m:>4d} {regime:>5s} {b['threads']:>3d} "
              f"{b['wall_us']:9.1f} {b['spread_pct']:7.1f} {b['gflops']:8.1f} {b['gbs']:7.1f} "
              f"{b['pct_roof']:6.1f} {b['bound']:>7s} {b['level']:>4s} {b['cpu_s_per_1k_tok']:9.4f} {vs:>8s} {vb:>8s}")


def print_scaling_table(rows: list[dict]) -> None:
    groups = group_rows(rows)
    print("\nThread scaling: wall us / cpu-s per 1k tokens (cheapest thread count marked *)")
    ts = sorted({r["threads"] for r in rows})
    hdr = f"{'kernel':13s} {'shape':20s} {'M':>4s} {'reg':>5s} | " + " | ".join(f"T={t:<2d} wall    cpu-s/1k" for t in ts)
    print(hdr)
    for (kernel, shape, m, regime), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0])):
        best_t = best_by(rs, "cpu_s_per_1k_tok")["threads"]
        cells = []
        by_t = {r["threads"]: r for r in rs}
        for t in ts:
            r = by_t.get(t)
            if r is None:
                cells.append(" " * 21)
                continue
            mark = "*" if t == best_t else " "
            cells.append(f"{r['wall_us']:8.1f} {r['cpu_s_per_1k_tok']:8.4f}{mark}")
        print(f"{kernel:13s} {shape:20s} {m:>4d} {regime:>5s} | " + " | ".join(cells))


def model_cost(rows: list[dict]) -> list[dict]:
    """CPU-seconds and wall seconds per 1,000 tokens for whole nano and mini."""
    groups = group_rows(rows)

    def row(kernel, shape, m, regime, t):
        rs = groups.get((kernel, shape, m, regime))
        if not rs:
            return None
        return next((r for r in rs if r["threads"] == t), None)

    plans = {
        "nano": {"dense": [("nano.qkv", 6), ("nano.attn_out", 6), ("nano.ffn_up", 6),
                           ("nano.ffn_down", 6), ("nano.lm_head", 1)], "moe": []},
        "mini": {"dense": [("mini.qkv", 8), ("mini.attn_out", 8), ("mini.lm_head", 1)],
                 "moe": [("mini.moe_top2_of_8", 8), ("mini.shared_ffn", 8)]},
    }
    kernels = {
        "torch fp32": ("torch_f32", "moe_torch_f32"), "ours fp32": ("f32", "moe_f32"),
        "ours q8": ("q8", "moe_q8"), "ours t2": ("t2", "moe_t2"),
        "ours q8 deq": ("q8_deq", "moe_q8"), "ours t2 deq": ("t2_deq", "moe_t2"),
    }
    out = []
    for model, plan in plans.items():
        for phase, m, regime in (("decode", 1, "model"), ("prefill", 512, "hot")):
            for label, (dk, mk) in kernels.items():
                if m == 1 and label.endswith("deq"):
                    continue
                per_t = {}
                for t in sorted({r["threads"] for r in rows}):
                    cpu = wall = 0.0
                    ok = True
                    for shape, count in plan["dense"]:
                        r = row(dk, shape, m, regime, t)
                        if r is None:
                            ok = False
                            break
                        cpu += count * r["cpu_us"]
                        wall += count * r["wall_us"]
                    if not ok:
                        continue
                    for shape, count in plan["moe"]:
                        r = row(mk, shape, m, regime, t)
                        if r is None:
                            ok = False
                            break
                        cpu += count * r["cpu_us"]
                        wall += count * r["wall_us"]
                    if ok:
                        per_t[t] = (cpu, wall)
                if not per_t:
                    continue
                best_t = min(per_t, key=lambda t: per_t[t][0])
                cpu_us, wall_us = per_t[best_t]
                fastest_t = min(per_t, key=lambda t: per_t[t][1])
                out.append({
                    "model": model, "phase": phase, "kernel": label, "best_threads": best_t,
                    "cpu_s_per_1k_tok": cpu_us / m * 1000 / 1e6,
                    "wall_s_per_1k_tok_at_best": wall_us / m * 1000 / 1e6,
                    "tokens_per_s_at_best": 1e6 * m / wall_us,
                    "fastest_threads": fastest_t,
                    "wall_s_per_1k_tok_fastest": per_t[fastest_t][1] / m * 1000 / 1e6,
                    "cpu_s_per_1k_tok_at_fastest": per_t[fastest_t][0] / m * 1000 / 1e6,
                    "per_threads": {str(t): {"cpu_s_per_1k_tok": v[0] / m * 1000 / 1e6,
                                             "wall_s_per_1k_tok": v[1] / m * 1000 / 1e6} for t, v in per_t.items()},
                })
    return out


def print_model_table(mc: list[dict]) -> None:
    print("\nWhole-model GEMM cost per 1,000 tokens (sum of per-layer rows; GEMMs only)")
    hdr = (f"{'model':5s} {'phase':8s} {'kernel':12s} {'T*':>3s} {'cpu-s/1k':>9s} {'wall-s/1k':>10s} {'tok/s':>9s} "
           f"{'fastest T':>9s} {'wall-s/1k':>10s} {'cpu-s/1k':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for r in mc:
        print(f"{r['model']:5s} {r['phase']:8s} {r['kernel']:12s} {r['best_threads']:>3d} "
              f"{r['cpu_s_per_1k_tok']:9.4f} {r['wall_s_per_1k_tok_at_best']:10.4f} {r['tokens_per_s_at_best']:9.0f} "
              f"{r['fastest_threads']:>9d} {r['wall_s_per_1k_tok_fastest']:10.4f} {r['cpu_s_per_1k_tok_at_fastest']:9.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip M=16, 2 repeats, short runs (smoke test)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-time", type=float, default=0.08)
    ap.add_argument("--threads", type=int, nargs="*", default=list(THREADS))
    ap.add_argument("--only", default="", help="substring filter on shape names")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--no-openblas", action="store_true")
    ap.add_argument("--refresh-roofline", action="store_true")
    ap.add_argument("--wait-quiet", type=float, default=60.0,
                    help="wait up to SEC seconds for total CPU load under 20 percent (0 = do not wait)")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "shapes.json")
    args = ap.parse_args()
    if args.quick:
        args.repeats, args.min_time = 2, 0.02

    info = machine_info()
    print("machine:", info)
    if args.wait_quiet:
        print("wait-quiet:", wait_quiet(args.wait_quiet))
    rl_path = RESULTS_DIR / "roofline.json"
    if args.refresh_roofline or not rl_path.exists():
        import roofline
        print("measuring roofline first ...")
        rl = roofline.run(5, args.quick, args.threads)
        rl["machine"] = info
        save_json(rl_path, rl)
    roofline_data = load_json(rl_path)
    missing = [t for t in args.threads if str(t) not in roofline_data["metrics"]["fma_gflops"]]
    if missing:
        raise SystemExit(f"roofline.json has no thread counts {missing}; run roofline.py or --refresh-roofline")

    overhead_s = binding_overhead_s()
    print(f"ctypes call overhead removed from our kernels: {overhead_s*1e6:.2f} us")
    loads = [system_state("start")]
    print(f"load at start: total {loads[0]['cpu_percent_total']}%")

    rows: list[dict] = []
    for d in C.DENSE:
        if args.only and args.only not in d.name:
            continue
        print(f"[dense] {d.name} {d.n}x{d.k}", file=sys.stderr)
        run_dense(d, args, rows, overhead_s)
    for mo in C.MOE:
        if args.only and args.only not in mo.name:
            continue
        print(f"[moe] {mo.name}", file=sys.stderr)
        run_moe(mo, args, rows, overhead_s)
    loads.append(system_state("after our kernels"))

    torch_info = None
    if not args.no_torch:
        tmp = RESULTS_DIR / "torch_rows.json"
        cmd = [sys.executable, str(Path(__file__).with_name("torch_rows.py")), "--out", str(tmp),
               "--repeats", str(args.repeats), "--min-time", str(args.min_time),
               "--threads", *map(str, args.threads), "--only", args.only]
        if args.quick:
            cmd.append("--quick")
        print("running torch baseline in a subprocess ...")
        subprocess.run(cmd, check=True)
        tj = load_json(tmp)
        torch_info = {"torch": tj["torch"], "threads_default": tj["threads_default"]}
        rows.extend(tj["rows"])
        loads.append(system_state("after torch"))

    openblas_info = None
    if not args.no_openblas:
        tmp = RESULTS_DIR / "openblas_rows.json"
        cmd = [sys.executable, str(Path(__file__).with_name("openblas_rows.py")), "--out", str(tmp),
               "--repeats", str(args.repeats), "--min-time", str(args.min_time),
               "--threads", *map(str, args.threads), "--only", args.only]
        if args.quick:
            cmd.append("--quick")
        print("running OpenBLAS baseline in a subprocess ...")
        subprocess.run(cmd, check=True)
        oj = load_json(tmp)
        openblas_info = oj["openblas"]
        rows.extend(oj["rows"])
        loads.append(system_state("after openblas"))

    final = [C.finalize(r, roofline_data) for r in rows]
    mc = model_cost(final)
    print_main_table(final)
    print_scaling_table(final)
    print_model_table(mc)
    for ld in loads:
        print(f"load {ld['label']:18s}: total {ld['cpu_percent_total']:5.1f}%  busiest core {ld['cpu_percent_max_core']:5.1f}%")
    save_json(args.out, {"machine": info, "loads": loads, "binding_overhead_us": overhead_s * 1e6,
                         "torch": torch_info, "openblas": openblas_info, "args": {k: str(v) for k, v in vars(args).items()},
                         "rows": final, "model_cost": mc})
    print("saved", args.out)


if __name__ == "__main__":
    main()
