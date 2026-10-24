"""Measured device roofline for this CPU.

Prints peak FMA GFLOP/s, int8 dot GOP/s, L2/L3/DRAM read GB/s, and the OpenMP
fork-join cost for 1, 2, 4, 8, and 16 threads. Each number is 5 repeats.
"peak" is the best repeat. The median and the spread show how noisy the
machine was, because other workers share the CPU.

Usage: uv run --project gemm python gemm/bench/roofline.py [--quick] [--wait-quiet SEC]
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (RESULTS_DIR, THREADS, binding_overhead_s, ig, machine_info,  # noqa: E402
                      save_json, summarize, system_state, wait_quiet)

L2_SLICE = 192 * 1024      # per thread; fits a 256 KB share of L2 even with SMT
L3_SLICE = 768 * 1024      # per thread; above one L2, 16 threads stay below 16 MB
DRAM_TOTAL = 256 * 1024 * 1024


def probes(quick: bool):
    s = 4 if quick else 1
    return {
        "fma_gflops": lambda t: ig.lib.little_probe_fma_gflops(t, 20_000_000 // s),
        "i8dot_gops": lambda t: ig.lib.little_probe_i8dot_gops(t, 20_000_000 // s),
        "l2_gbs": lambda t: ig.lib.little_probe_read_gbs(t, t * L2_SLICE, 20000 // s),
        "l3_gbs": lambda t: ig.lib.little_probe_read_gbs(t, t * L3_SLICE, 1500 // s),
        "dram_gbs": lambda t: ig.lib.little_probe_read_gbs(t, DRAM_TOTAL, max(3 // s, 1)),
    }


def run(repeats: int = 5, quick: bool = False, threads=THREADS) -> dict:
    out = {"threads": list(threads), "repeats": repeats, "metrics": {}, "fork_join_us": {}}
    for name, fn in probes(quick).items():
        out["metrics"][name] = {}
        for t in threads:
            vals = [fn(t) for _ in range(repeats)]
            stats = summarize(vals)
            stats["best"] = stats["max"]
            stats["values"] = vals
            out["metrics"][name][str(t)] = stats
    for t in threads:
        vals = [ig.lib.little_probe_fork_join_s(t, 1000) * 1e6 for _ in range(repeats)]
        stats = summarize(vals)
        stats["values"] = vals
        out["fork_join_us"][str(t)] = stats
    return out


def print_table(res: dict) -> None:
    threads = res["threads"]
    labels = {
        "fma_gflops": "peak FMA fp32 (GFLOP/s)",
        "i8dot_gops": "int8 dot, maddubs+madd+add (GOP/s)",
        "l2_gbs": "L2 read (GB/s)",
        "l3_gbs": "L3 read (GB/s)",
        "dram_gbs": "DRAM read (GB/s)",
    }
    head = f"{'metric':40s}" + "".join(f"{t:>10d}T" for t in threads)
    print(head)
    print("-" * len(head))
    for key, label in labels.items():
        row = res["metrics"][key]
        print(f"{label + ' best':40s}" + "".join(f"{row[str(t)]['best']:11.1f}" for t in threads))
        print(f"{'  median':40s}" + "".join(f"{row[str(t)]['median']:11.1f}" for t in threads))
        print(f"{'  spread % (max-min)/median':40s}" + "".join(f"{row[str(t)]['spread_pct']:11.1f}" for t in threads))
    fj = res["fork_join_us"]
    print(f"{'OpenMP fork-join, median (us)':40s}" + "".join(f"{fj[str(t)]['median']:11.1f}" for t in threads))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short probes for a smoke test")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--wait-quiet", type=float, default=60.0,
                    help="wait up to SEC seconds for total CPU load under 20 percent")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "roofline.json")
    args = ap.parse_args()

    info = machine_info()
    print("machine:", info)
    if args.wait_quiet:
        print("wait-quiet:", wait_quiet(args.wait_quiet))
    start = system_state("roofline start")
    print(f"load at start: total {start['cpu_percent_total']}%  busiest core {start['cpu_percent_max_core']}%")
    res = run(args.repeats, args.quick)
    end = system_state("roofline end")
    print(f"load at end:   total {end['cpu_percent_total']}%  busiest core {end['cpu_percent_max_core']}%")
    res.update({"machine": info, "load_start": start, "load_end": end,
                "binding_overhead_us": binding_overhead_s() * 1e6})
    print_table(res)
    print(f"ctypes call overhead (7 int args): {res['binding_overhead_us']:.2f} us")
    save_json(args.out, res)
    print("saved", args.out)


if __name__ == "__main__":
    main()
