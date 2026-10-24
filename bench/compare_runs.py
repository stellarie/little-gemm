"""Run-to-run repeatability: compare two shapes.json files cell by cell.

Usage: uv run --project gemm python gemm/bench/compare_runs.py A.json B.json
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import load_json  # noqa: E402


def key(r: dict) -> tuple:
    return (r["kernel"], r["shape"], r["m"], r["regime"], r["threads"])


def pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    return vals[min(int(q * len(vals)), len(vals) - 1)]


def main() -> None:
    a, b = load_json(Path(sys.argv[1])), load_json(Path(sys.argv[2]))
    ra = {key(r): r for r in a["rows"]}
    rb = {key(r): r for r in b["rows"]}
    common = sorted(set(ra) & set(rb))
    diffs_all = [abs(rb[k]["wall_us"] / ra[k]["wall_us"] - 1.0) * 100 for k in common]
    print(f"cells in both runs: {len(common)}")
    print(f"|B/A - 1| over all cells (percent): median {statistics.median(diffs_all):.1f}, "
          f"p90 {pct(diffs_all, 0.9):.1f}, max {max(diffs_all):.1f}")
    for label, sel in (("T=1 cells", lambda k: k[4] == 1), ("M=1 cells", lambda k: k[2] == 1),
                       ("M=512 cells", lambda k: k[2] == 512)):
        d = [abs(rb[k]["wall_us"] / ra[k]["wall_us"] - 1.0) * 100 for k in common if sel(k)]
        print(f"  {label}: median {statistics.median(d):.1f}, p90 {pct(d, 0.9):.1f}, n={len(d)}")
    print("\nWhole-model CPU-seconds per 1k tokens (A -> B):")
    ma = {(r["model"], r["phase"], r["kernel"]): r for r in a["model_cost"]}
    mb = {(r["model"], r["phase"], r["kernel"]): r for r in b["model_cost"]}
    for k in sorted(set(ma) & set(mb)):
        x, y = ma[k]["cpu_s_per_1k_tok"], mb[k]["cpu_s_per_1k_tok"]
        print(f"  {k[0]:5s} {k[1]:8s} {k[2]:12s} {x:8.4f} -> {y:8.4f}  ({(y / x - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()
