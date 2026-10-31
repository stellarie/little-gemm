"""Render the measured tables for gemm/RESULTS.md.

Reads bench/results/roofline.json and bench/results/shapes.json. The
square block also reads bench/results/square.json when it exists.
Prints markdown to stdout. With --update FILE, replaces the blocks between
<!-- BEGIN:name --> and <!-- END:name --> markers in FILE.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import RESULTS_DIR, ROOT, load_json  # noqa: E402
from facts import FACTS  # noqa: E402

KERNEL_ORDER = ["torch_f32", "openblas_f32", "f32", "q8", "q8_deq", "t2", "t2_deq",
                "moe_torch_f32", "moe_f32", "moe_q8", "moe_t2"]
LABEL = {"torch_f32": "torch fp32", "openblas_f32": "OpenBLAS fp32", "f32": "f32", "q8": "q8", "q8_deq": "q8 deq", "t2": "t2",
         "t2_deq": "t2 deq", "moe_torch_f32": "torch fp32 loop", "moe_f32": "f32",
         "moe_q8": "q8", "moe_t2": "t2"}
TORCH_OF = {"moe_f32": "moe_torch_f32", "moe_q8": "moe_torch_f32", "moe_t2": "moe_torch_f32"}


def md(headers: list[str], rows: list[list[str]], right_from: int = 1) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" if i < right_from else "---:" for i in range(len(headers))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def f(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}"


def openblas_line(ob: dict | None) -> str:
    if not ob:
        return "- OpenBLAS: not run."
    return (f"- OpenBLAS {ob['version']} from numpy, core type {ob['architecture']}, "
            f"{ob['threading_layer']} threads, {ob['num_threads']} by default.")


def cpu_clock_rate(m: dict) -> str:
    if "cpu_clock_rate_ghz" not in m:
        return ""
    return f" at {m['cpu_clock_rate_ghz']} GHz reference rate"


def conditions(sh: dict, rl: dict) -> str:
    m = sh["machine"]
    lines = [
        f"- Platform: {m['platform']}, {m['logical_cpus']} logical CPUs, {m['physical_cores']} physical cores.",
        f"- CPU clock for CPU-seconds: {m['cpu_clock']}{cpu_clock_rate(m)}.",
        f"- Python {m['python']}, numpy {m['numpy']}, torch {sh['torch']['torch'] if sh.get('torch') else 'not run'}.",
        openblas_line(sh.get("openblas")),
        f"- ctypes call overhead removed from our kernels: {sh['binding_overhead_us']:.2f} us per call.",
        "- Load from psutil, all cores, total percent:",
    ]
    names = [Path(p).stem.split("_run")[-1] for p in sh.get("merged_from", [])]
    for ld in sh["loads"]:
        tag = f"run {names[ld['run']]}, " if "run" in ld and names else ""
        lines.append(f"  - {tag}shapes {ld['label']} ({ld['time']}): total {ld['cpu_percent_total']}%, busiest core {ld['cpu_percent_max_core']}%")
    # shapes.py --refresh-roofline does not record the roofline load.
    if "load_start" in rl:
        lines.append(f"  - roofline.py, first run start: total {rl['load_start']['cpu_percent_total']}%; last run end: total {rl['load_end']['cpu_percent_total']}%")
    return "\n".join(lines)


def roofline(rl: dict) -> str:
    ths = rl["threads"]
    names = [("fma_gflops", "Peak FMA fp32 (GFLOP/s)"), ("i8dot_gops", "int8 dot ceiling (GOP/s)"),
             ("l2_gbs", "L2 read (GB/s)"), ("l3_gbs", "L3 read (GB/s)"), ("dram_gbs", "DRAM read (GB/s)")]
    rows = []
    for key, label in names:
        r = rl["metrics"][key]
        rows.append([label + " best"] + [f(r[str(t)]["best"]) for t in ths])
        rows.append(["&nbsp;&nbsp;median"] + [f(r[str(t)]["median"]) for t in ths])
        rows.append(["&nbsp;&nbsp;spread %"] + [f(r[str(t)]["spread_pct"], 0) for t in ths])
    rows.append(["OpenMP fork-join (us, median)"] + [f(rl["fork_join_us"][str(t)]["median"]) for t in ths])
    return md(["metric"] + [f"{t}T" for t in ths], rows)


def by_key(rows):
    g = defaultdict(dict)
    for r in rows:
        g[(r["kernel"], r["shape"], r["m"], r["regime"])][r["threads"]] = r
    return g


def best_t(per_t: dict, key="cpu_s_per_1k_tok"):
    return min(per_t.values(), key=lambda r: r[key])


def sort_key(item):
    (kernel, shape, m, regime), _ = item
    return (shape, m, regime, KERNEL_ORDER.index(kernel))


def summary(rows: list[dict], m: int, regime: str, shapes: list[str] | None = None) -> str:
    g = by_key(rows)
    out = []
    for (kernel, shape, mm, rg), per_t in sorted(g.items(), key=sort_key):
        if mm != m or rg != regime or (shapes and shape not in shapes):
            continue
        b = best_t(per_t)
        tk = g.get((TORCH_OF.get(kernel, "torch_f32"), shape, mm, rg), {})
        sp = []
        for t in (1, 4, 8):
            if kernel in ("torch_f32", "moe_torch_f32"):
                sp.append("-")
            elif t in per_t and t in tk:
                sp.append(f"{tk[t]['wall_us'] / per_t[t]['wall_us']:.2f}x")
            else:
                sp.append("n/a")
        nk = f"{b['n']}x{b['k']}" if b["n"] else "-"
        out.append([shape, nk, LABEL[kernel], str(b["threads"]), f(b["wall_us"]), f(b["spread_pct"], 0),
                    f(b["gflops"]), f(b["gbs"]), f(b["pct_roof"]), b["bound"] + "/" + b["level"],
                    f(b["cpu_s_per_1k_tok"], 4)] + sp)
    return md(["shape", "N x K", "kernel", "T*", "time us", "spread %", "GFLOP/s", "GB/s", "% roof",
               "bound/level", "cpu-s per 1k tok", "vs torch T=1", "T=4", "T=8"], out, right_from=3)


def cheapest(rows: list[dict]) -> str:
    g = by_key(rows)
    keys = sorted({(shape, m, rg) for (_, shape, m, rg) in g}, key=lambda k: (k[0], k[1], k[2]))
    kernels = ["torch_f32", "f32", "q8", "t2", "moe_torch_f32", "moe_f32", "moe_q8", "moe_t2"]
    out = []
    for shape, m, rg in keys:
        cells = []
        for kern in kernels:
            per_t = g.get((kern, shape, m, rg))
            if per_t:
                cells.append(f"{best_t(per_t)['threads']} / {best_t(per_t, 'wall_us')['threads']}")
            else:
                cells.append("")
        if any(cells):
            out.append([shape, str(m), rg] + cells)
    return md(["shape", "M", "regime", "torch", "f32", "q8", "t2", "torch loop", "moe f32", "moe q8", "moe t2"],
              out, right_from=3)


def model_table(mc: list[dict]) -> str:
    out = []
    for r in mc:
        out.append([r["model"], r["phase"], r["kernel"], str(r["best_threads"]), f(r["cpu_s_per_1k_tok"], 3),
                    f(r["wall_s_per_1k_tok_at_best"], 3), f(r["tokens_per_s_at_best"], 0),
                    str(r["fastest_threads"]), f(r["wall_s_per_1k_tok_fastest"], 3),
                    f(r["cpu_s_per_1k_tok_at_fastest"], 3)])
    return md(["model", "phase", "kernel", "T* (cheapest)", "cpu-s per 1k tok", "wall-s per 1k tok", "tok/s",
               "fastest T", "wall-s per 1k tok at fastest T", "cpu-s per 1k tok at fastest T"], out, right_from=3)


def scaling_appendix(rows: list[dict]) -> str:
    g = by_key(rows)
    ts = sorted({r["threads"] for r in rows})
    out = []
    for (kernel, shape, m, rg), per_t in sorted(g.items(), key=sort_key):
        cells = []
        bt = best_t(per_t)["threads"]
        for t in ts:
            r = per_t.get(t)
            cells.append("" if r is None else f"{r['wall_us']:.1f} / {r['cpu_s_per_1k_tok']:.4f}" + ("*" if t == bt else ""))
        out.append([shape, str(m), rg, LABEL[kernel]] + cells)
    return md(["shape", "M", "regime", "kernel"] + [f"{t}T wall us / cpu-s per 1k" for t in ts], out, right_from=4)


def speedup_appendix(rows: list[dict]) -> str:
    g = by_key(rows)
    ts = sorted({r["threads"] for r in rows})
    out = []
    for (kernel, shape, m, rg), per_t in sorted(g.items(), key=sort_key):
        if kernel in ("torch_f32", "moe_torch_f32"):
            continue
        tk = g.get((TORCH_OF.get(kernel, "torch_f32"), shape, m, rg), {})
        cells = []
        for t in ts:
            if t in per_t and t in tk:
                cells.append(f"{tk[t]['wall_us'] / per_t[t]['wall_us']:.2f}")
            else:
                cells.append("")
        out.append([shape, str(m), rg, LABEL[kernel]] + cells)
    return md(["shape", "M", "regime", "kernel"] + [f"{t}T" for t in ts], out, right_from=4)


def answer_cost(sh: dict) -> str:
    """CPU-seconds per 1k tokens at the cheapest thread count, per model and phase."""
    mc = {(r["model"], r["phase"], r["kernel"]): r for r in sh["model_cost"]}
    out = []
    for model in ("nano", "mini"):
        for phase in ("decode", "prefill"):
            cells = []
            for kernel in ("torch fp32", "ours fp32", "ours q8", "ours t2"):
                r = mc.get((model, phase, kernel))
                cells.append("" if r is None else f"{r['cpu_s_per_1k_tok']:.3f} (T={r['best_threads']})")
            base = mc.get((model, phase, "torch fp32"))
            best = min((mc[(model, phase, k)] for k in ("ours fp32", "ours q8", "ours t2")),
                       key=lambda r: r["cpu_s_per_1k_tok"])
            out.append([model, phase] + cells + [f"{base['cpu_s_per_1k_tok'] / best['cpu_s_per_1k_tok']:.1f}x ({best['kernel']})"])
    return md(["model", "phase", "torch fp32", "ours f32", "ours q8", "ours t2", "best vs torch"], out, right_from=2)


def answer_roof(sh: dict) -> str:
    """Median percent of roofline at the cheapest thread count, over all shapes."""
    import statistics
    g = by_key(sh["rows"])
    out = []
    for kernel in ("torch_f32", "f32", "q8", "t2", "q8_deq", "t2_deq"):
        cells = []
        for m, rg in ((1, "model"), (16, "hot"), (512, "hot")):
            vals = [best_t(pt)["pct_roof"] for (k, s, mm, r), pt in g.items() if k == kernel and mm == m and r == rg]
            cells.append("" if not vals else f"{statistics.median(vals):.0f} ({min(vals):.0f} to {max(vals):.0f})")
        out.append([LABEL[kernel]] + cells)
    return md(["kernel", "M=1, model-sized pool", "M=16", "M=512"], out, right_from=1)


def speedup_summary(sh: dict) -> str:
    """Median over shapes of torch wall time / our wall time at the same thread count."""
    import statistics
    g = by_key(sh["rows"])
    ts = sorted({r["threads"] for r in sh["rows"]})
    out = []
    for kernel in ("f32", "q8", "t2", "q8_deq", "t2_deq", "moe_f32", "moe_q8", "moe_t2"):
        tk = "moe_torch_f32" if kernel.startswith("moe") else "torch_f32"
        for m, rg in ((1, "model"), (16, "hot"), (512, "hot")):
            cells = []
            for t in ts:
                sp = [g[(tk, s, mm, r)][t]["wall_us"] / pt[t]["wall_us"]
                      for (k, s, mm, r), pt in g.items()
                      if k == kernel and mm == m and r == rg and t in pt and t in g.get((tk, s, mm, r), {})]
                cells.append(f"{statistics.median(sp):.2f}" if sp else "")
            if any(cells):
                out.append([LABEL[kernel] if not kernel.startswith("moe") else "moe " + LABEL[kernel], str(m), rg] + cells)
    return md(["kernel", "M", "regime"] + [f"{t}T" for t in ts], out, right_from=3)


def regime_of(r: dict) -> str:
    if r["shape"].endswith(".bwd_dx"):
        return "train bwd_dx, M=2048"
    if r["shape"].endswith(".bwd_dw"):
        return "train bwd_dw, M=N"
    if r["shape"].startswith("littlest.") and r["m"] == 2048:
        return "train fwd, M=2048"
    return f"M={r['m']}, {r['regime']}"


def baseline_pairs(rows: list[dict], other: str):
    """Yield (our row, baseline row) for every littlest cell that has both."""
    g = by_key([r for r in rows if r["shape"].startswith("littlest.")])
    for (kernel, shape, m, rg), per_t in g.items():
        if kernel != "f32":
            continue
        for t, r in per_t.items():
            o = g.get((other, shape, m, rg), {}).get(t)
            if o:
                yield r, o


def baseline_summary(rows: list[dict]) -> str:
    """Our f32 speed as a percent of each baseline, and as a percent of the FMA peak."""
    import statistics
    cells = defaultdict(lambda: defaultdict(list))
    for other, key in (("openblas_f32", "blas"), ("torch_f32", "torch")):
        for r, o in baseline_pairs(rows, other):
            cells[(regime_of(r), r["threads"])][key].append(100.0 * o["wall_us"] / r["wall_us"])
    peak = defaultdict(list)
    for r in rows:
        if r["kernel"] == "f32" and r["shape"].startswith("littlest."):
            peak[(regime_of(r), r["threads"])].append(r["pct_compute_peak"])

    def span(v):
        return "" if not v else f"{statistics.median(v):.0f} ({min(v):.0f} to {max(v):.0f})"

    out = [[reg, str(t), span(c["blas"]), span(c["torch"]), span(peak[(reg, t)])]
           for (reg, t), c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1]))]
    return md(["regime", "T", "% of OpenBLAS speed", "% of torch speed", "% of FMA peak"], out, right_from=2)


def baseline_detail(rows: list[dict]) -> str:
    """One line per littlest cell: time and GFLOP/s of the three f32 libraries."""
    g = by_key([r for r in rows if r["shape"].startswith("littlest.")])
    out = []
    for (kernel, shape, m, rg), per_t in sorted(g.items(), key=sort_key):
        if kernel != "f32":
            continue
        for t, r in sorted(per_t.items()):
            o, tk = g.get(("openblas_f32", shape, m, rg), {}).get(t), g.get(("torch_f32", shape, m, rg), {}).get(t)
            out.append([shape, f"{r['n']}x{r['k']}", str(m), rg, str(t), f(r["wall_us"]),
                        f(o["wall_us"]) if o else "", f(tk["wall_us"]) if tk else "",
                        f(r["gflops"]), f(o["gflops"]) if o else "", f(tk["gflops"]) if tk else "",
                        f(r["pct_compute_peak"]),
                        f(100.0 * o["wall_us"] / r["wall_us"], 0) if o else "",
                        f(100.0 * tk["wall_us"] / r["wall_us"], 0) if tk else "",
                        f(r["spread_pct"], 0)])
    return md(["shape", "N x K", "M", "regime", "T", "f32 us", "OpenBLAS us", "torch us", "f32 GFLOP/s",
               "OpenBLAS GFLOP/s", "torch GFLOP/s", "f32 % FMA peak", "% of OpenBLAS", "% of torch",
               "f32 spread %"], out, right_from=2)


def square(sq: dict | None, rl: dict) -> str:
    """Square sweep: GFLOP/s per library, f32 as a percent of each baseline, and of the FMA peak."""
    if not sq:
        return "No square.json. Run `python gemm/bench/square.py`."
    cell = {(r["kernel"], r["size"], r["threads"]): r for r in sq["rows"]}
    sizes = sorted({r["size"] for r in sq["rows"]})
    threads = sorted({r["threads"] for r in sq["rows"]})
    out = []
    for t in threads:
        peak = rl["metrics"]["fma_gflops"].get(str(t), {}).get("best")
        for size in sizes:
            g = {k: cell.get((k, size, t)) for k in ("f32", "f32_pack_gemm", "openblas_f32", "torch_f32")}
            if not g["f32"]:
                continue
            gf = {k: (f(v["gflops"]) if v else "") for k, v in g.items()}
            pct = lambda o: f(100.0 * o["wall_us"] / g["f32"]["wall_us"], 0) if o else ""  # noqa: E731
            out.append([str(size), str(t), gf["f32"], gf["f32_pack_gemm"], gf["openblas_f32"], gf["torch_f32"],
                        pct(g["openblas_f32"]), pct(g["torch_f32"]),
                        f(100.0 * g["f32"]["gflops"] / peak) if peak else "",
                        f(g["f32"]["spread_pct"], 0)])
    return md(["size", "T", "f32 GFLOP/s", "f32 pack+GEMM GFLOP/s", "OpenBLAS GFLOP/s", "torch GFLOP/s",
               "f32 % of OpenBLAS speed", "f32 % of torch speed", "f32 % of FMA peak", "f32 spread %"], out, right_from=2)


def render(name: str, sh: dict, rl: dict, sq: dict | None = None) -> str:
    rows = sh["rows"]
    # Shape-wide medians and facts describe nano and mini, as before littlest.
    old = {**sh, "rows": [r for r in rows if not r["shape"].startswith("littlest.")]}
    if name in FACTS:
        return FACTS[name](old, rl)
    if name == "conditions":
        return conditions(sh, rl)
    if name == "speedup_summary":
        return speedup_summary(old)
    if name == "answer_cost":
        return answer_cost(sh)
    if name == "answer_roof":
        return answer_roof(old)
    if name == "baseline":
        return baseline_summary(rows)
    if name == "baseline_detail":
        return baseline_detail(rows)
    if name == "square":
        return square(sq, rl)
    if name == "roofline":
        return roofline(rl)
    if name == "decode":
        return summary(rows, 1, "model")
    if name == "decode_hot":
        return summary(rows, 1, "hot")
    if name == "batch16":
        return summary(rows, 16, "hot")
    if name == "batch512":
        return summary(rows, 512, "hot")
    if name == "cheapest":
        return cheapest(rows)
    if name == "model":
        return model_table(sh["model_cost"])
    if name == "scaling":
        return scaling_appendix(rows)
    if name == "speedup":
        return speedup_appendix(rows)
    raise KeyError(name)


NAMES = list(FACTS) + ["conditions", "answer_cost", "answer_roof", "speedup_summary", "roofline", "decode", "decode_hot", "batch16", "batch512", "cheapest", "model",
         "scaling", "speedup", "baseline", "baseline_detail", "square"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", type=Path, help="markdown file with BEGIN/END markers")
    ap.add_argument("--only", nargs="*", default=NAMES)
    ap.add_argument("--shapes", type=Path, default=RESULTS_DIR / "shapes.json")
    ap.add_argument("--roofline", type=Path, default=RESULTS_DIR / "roofline.json")
    ap.add_argument("--square", type=Path, default=RESULTS_DIR / "square.json")
    args = ap.parse_args()
    sh, rl = load_json(args.shapes), load_json(args.roofline)
    sq = load_json(args.square) if args.square.exists() else None
    if args.update:
        text = args.update.read_text(encoding="utf-8")
        for name in args.only:
            pat = re.compile(rf"<!-- BEGIN:{name} -->.*?<!-- END:{name} -->", re.S)
            if not pat.search(text):
                continue
            block = f"<!-- BEGIN:{name} -->\n{render(name, sh, rl, sq)}\n<!-- END:{name} -->"
            text = pat.sub(lambda mo: block, text)
        args.update.write_text(text, encoding="utf-8")
        print("updated", args.update)
        return
    for name in args.only:
        print(f"### {name}\n")
        print(render(name, sh, rl, sq))
        print()


if __name__ == "__main__":
    main()
