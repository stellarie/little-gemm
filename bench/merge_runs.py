"""Merge several benchmark runs into one data set, cell by cell.

For each cell (kernel, shape, M, regime, threads) the merged row is the row of
the run whose wall time is the median over the runs. A transient slowdown in
one run, caused by other workers on this CPU, then does not reach the table.
The row keeps `runs_wall_us` and `run_spread_pct` (max - min over runs, divided
by the median) so the disagreement between runs stays visible.

Usage: uv run --project gemm python gemm/bench/merge_runs.py OUT_SHAPES OUT_ROOFLINE \
           --shapes A.json C.json D.json --roofline a.json c.json d.json
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import load_json, save_json  # noqa: E402
from shapes import model_cost  # noqa: E402


def key(r: dict) -> tuple:
    return (r["kernel"], r["shape"], r["m"], r["regime"], r["threads"])


def merge_shapes(paths: list[Path]) -> dict:
    runs = [load_json(p) for p in paths]
    by_cell = defaultdict(list)
    for run in runs:
        for r in run["rows"]:
            by_cell[key(r)].append(r)
    rows = []
    for k, cand in sorted(by_cell.items()):
        cand = sorted(cand, key=lambda r: r["wall_us"])
        pick = dict(cand[len(cand) // 2])
        walls = [r["wall_us"] for r in cand]
        pick["runs_wall_us"] = walls
        pick["run_spread_pct"] = (max(walls) - min(walls)) / statistics.median(walls) * 100.0
        pick["runs"] = len(cand)
        rows.append(pick)
    first = runs[0]
    return {
        "machine": first["machine"], "torch": first.get("torch"),
        "openblas": first.get("openblas"),
        "binding_overhead_us": statistics.median(r["binding_overhead_us"] for r in runs),
        "loads": [dict(ld, run=i) for i, run in enumerate(runs) for ld in run["loads"]],
        "merged_from": [str(p) for p in paths],
        "rows": rows, "model_cost": model_cost(rows),
    }


def merge_roofline(paths: list[Path]) -> dict:
    runs = [load_json(p) for p in paths]
    out = {"threads": runs[0]["threads"], "repeats": runs[0]["repeats"], "metrics": {}, "fork_join_us": {},
           "machine": runs[0]["machine"], "binding_overhead_us": statistics.median(r["binding_overhead_us"] for r in runs),
           "merged_from": [str(p) for p in paths]}
    for name, per_t in runs[0]["metrics"].items():
        out["metrics"][name] = {}
        for t in per_t:
            cells = [r["metrics"][name][t] for r in runs]
            out["metrics"][name][t] = {
                "best": max(c["best"] for c in cells),
                "median": statistics.median(c["median"] for c in cells),
                "spread_pct": max(c["spread_pct"] for c in cells),
                "min": min(c["min"] for c in cells), "max": max(c["max"] for c in cells),
            }
    for t in runs[0]["fork_join_us"]:
        cells = [r["fork_join_us"][t] for r in runs]
        out["fork_join_us"][t] = {"median": statistics.median(c["median"] for c in cells),
                                  "spread_pct": max(c["spread_pct"] for c in cells)}
    out["load_start"] = runs[0]["load_start"]
    out["load_end"] = runs[-1]["load_end"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_shapes", type=Path)
    ap.add_argument("out_roofline", type=Path)
    ap.add_argument("--shapes", type=Path, nargs="+", required=True)
    ap.add_argument("--roofline", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    save_json(args.out_shapes, merge_shapes(args.shapes))
    save_json(args.out_roofline, merge_roofline(args.roofline))
    print("wrote", args.out_shapes, args.out_roofline)


if __name__ == "__main__":
    main()
