"""Render the measured tables for gemm/RESULTS.md.

Reads bench/results/roofline.json and bench/results/shapes.json.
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

KERNEL_ORDER = ["torch_f32", "f32", "q8", "q8_deq", "t2", "t2_deq",
                "moe_torch_f32", "moe_f32", "moe_q8", "moe_t2"]
LABEL = {"torch_f32": "torch fp32", "f32": "f32", "q8": "q8", "q8_deq": "q8 deq", "t2": "t2",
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


def conditions(sh: dict, rl: dict) -> str:
    m = sh["machine"]
    lines = [
        f"- Platform: {m['platform']}, {m['logical_cpus']} logical CPUs, {m['physical_cores']} physical cores.",
        f"- CPU clock for CPU-seconds: {m['cpu_clock']} at {m['cpu_clock_rate_ghz']} GHz reference rate.",
        f"- Python {m['python']}, numpy {m['numpy']}, torch {sh['torch']['torch'] if sh.get('torch') else 'not run'}.",
        f"- ctypes call overhead removed from our kernels: {sh['binding_overhead_us']:.2f} us per call.",
        "- Load from psutil, all cores, total percent:",
    ]
    names = [Path(p).stem.split("_run")[-1] for p in sh.get("merged_from", [])]
    for ld in sh["loads"]:
        tag = f"run {names[ld['run']]}, " if "run" in ld and names else ""
        lines.append(f"  - {tag}shapes {ld['label']} ({ld['time']}): total {ld['cpu_percent_total']}%, busiest core {ld['cpu_percent_max_core']}%")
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


def render(name: str, sh: dict, rl: dict) -> str:
    rows = sh["rows"]
    if name in FACTS:
        return FACTS[name](sh, rl)
    if name == "conditions":
        return conditions(sh, rl)
    if name == "speedup_summary":
        return speedup_summary(sh)
    if name == "answer_cost":
        return answer_cost(sh)
    if name == "answer_roof":
        return answer_roof(sh)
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
         "scaling", "speedup"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", type=Path, help="markdown file with BEGIN/END markers")
    ap.add_argument("--only", nargs="*", default=NAMES)
    ap.add_argument("--shapes", type=Path, default=RESULTS_DIR / "shapes.json")
    ap.add_argument("--roofline", type=Path, default=RESULTS_DIR / "roofline.json")
    args = ap.parse_args()
    sh, rl = load_json(args.shapes), load_json(args.roofline)
    if args.update:
        text = args.update.read_text(encoding="utf-8")
        for name in args.only:
            pat = re.compile(rf"<!-- BEGIN:{name} -->.*?<!-- END:{name} -->", re.S)
            if not pat.search(text):
                continue
            block = f"<!-- BEGIN:{name} -->\n{render(name, sh, rl)}\n<!-- END:{name} -->"
            text = pat.sub(lambda mo: block, text)
        args.update.write_text(text, encoding="utf-8")
        print("updated", args.update)
        return
    for name in args.only:
        print(f"### {name}\n")
        print(render(name, sh, rl))
        print()


if __name__ == "__main__":
    main()
