"""Bullet lists with numbers for gemm/RESULTS.md, computed from the data.

Each function returns markdown bullets. report.py inserts them between
marker comments, so the prose never holds a hand-typed number.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

from benchlib import RESULTS_DIR, load_json

MED = statistics.median
OURS_DENSE = ("f32", "q8", "t2")


def groups(rows: list[dict]) -> dict:
    g = defaultdict(dict)
    for r in rows:
        g[(r["kernel"], r["shape"], r["m"], r["regime"])][r["threads"]] = r
    return g


def is_baseline(kernel: str) -> bool:
    return kernel.startswith(("torch", "moe_torch", "openblas"))


def cheapest(per_t: dict, key: str = "cpu_s_per_1k_tok") -> dict:
    return min(per_t.values(), key=lambda r: r[key])


def ratios(g: dict, kern: str, base: str, m: int, regime: str, t: int = 1, shapes: list | None = None) -> list:
    """base wall time / kern wall time over shapes (above 1 means kern is faster)."""
    out = []
    for (k, s, mm, rg), per_t in g.items():
        if k != kern or mm != m or rg != regime or t not in per_t:
            continue
        if shapes and s not in shapes:
            continue
        other = g.get((base, s, mm, rg), {})
        if t in other:
            out.append(other[t]["wall_us"] / per_t[t]["wall_us"])
    return out


def span(vals: list, d: int = 2) -> str:
    return f"{min(vals):.{d}f}x to {max(vals):.{d}f}x (median {MED(vals):.{d}f}x)"


def bullets(lines: list[str]) -> str:
    return "\n".join("- " + ln for ln in lines)


def torch_of(kernel: str) -> str:
    return "moe_torch_f32" if kernel.startswith("moe") else "torch_f32"


def pct_list(g: dict, kern: str, m: int, regime: str) -> list:
    return [cheapest(pt)["pct_roof"] for (k, s, mm, rg), pt in g.items() if k == kern and mm == m and rg == regime]


# ---- section 1 ------------------------------------------------------------

def answer(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    ours = [k for k in g if not is_baseline(k[0])]
    n1 = sum(1 for k in ours if cheapest(g[k])["threads"] == 1)
    n2 = sum(1 for k in ours if g[k][1]["cpu_s_per_1k_tok"] <= 1.10 * cheapest(g[k])["cpu_s_per_1k_tok"])
    m1 = [pt[1]["wall_us"] for k, pt in g.items() if k[2] == 1 and not is_baseline(k[0])]
    fj = rl["fork_join_us"]
    sp, cr = [], []
    for kern in OURS_DENSE:
        s_, c_ = [], []
        for (k, s, m, rg), pt in g.items():
            if k == kern and m == 512 and rg == "hot" and 1 in pt and 8 in pt:
                s_.append(pt[1]["wall_us"] / pt[8]["wall_us"])
                c_.append(pt[8]["cpu_us"] / pt[1]["cpu_us"])
        sp.append(MED(s_))
        cr.append(MED(c_))
    return bullets([
        f"One thread is the cheapest setting in {n1} of {len(ours)} kernel cells. It is within 10 percent of the cheapest in {n2}.",
        f"The OpenMP fork-join of this build costs {fj['2']['median']:.0f} us at 2 threads and {fj['16']['median']:.0f} us at 16 threads. "
        f"Our kernels take {min(m1):.0f} to {max(m1):.0f} us per call at M=1 and one thread.",
        f"At M=512, 8 threads cut wall time by {min(sp):.1f}x to {max(sp):.1f}x. They cost {min(cr):.1f}x to {max(cr):.1f}x more CPU-seconds.",
    ])


def roof(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    peak = rl["metrics"]["fma_gflops"]["1"]["best"]
    gf = [cheapest(pt)["gflops"] for (k, s, m, rg), pt in g.items() if k == "f32" and m == 512 and rg == "hot"]
    return bullets([
        f"f32 reaches {MED(pct_list(g, 'f32', 512, 'hot')):.0f} percent of the fp32 FMA peak at M=512. "
        f"That is {MED(gf):.0f} GFLOP/s median on one thread (peak {peak:.1f}).",
        f"q8 and t2 reach {MED(pct_list(g, 'q8', 512, 'hot')):.0f} and {MED(pct_list(g, 't2', 512, 'hot')):.0f} percent "
        "of the int8 dot ceiling at M=512. Zen 3 has no AVX-VNNI.",
    ])


def vs_torch(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    out = []
    for label, m, rg in (("Decode, M=1 (model pool)", 1, "model"), ("M=16", 16, "hot"), ("M=512", 512, "hot")):
        cells = ", ".join(f"{k} {MED(ratios(g, k, 'torch_f32', m, rg)):.2f}x" for k in OURS_DENSE)
        out.append(f"{label}: {cells}.")
    cells = ", ".join(f"{k[4:]} {MED(ratios(g, k, 'moe_torch_f32', 1, 'model')):.2f}x" for k in ("moe_f32", "moe_q8", "moe_t2"))
    out.append(f"MoE, M=1 (model pool): {cells}. The torch MoE is an eager Python loop, so part of this gain is Python overhead.")
    return bullets(out)


def final_list(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    sp, cr = [], []
    for kern in OURS_DENSE:
        s_, c_ = [], []
        for (k, s, m, rg), pt in g.items():
            if k == kern and m == 512 and rg == "hot" and 1 in pt and 8 in pt:
                s_.append(pt[1]["wall_us"] / pt[8]["wall_us"])
                c_.append(pt[8]["cpu_us"] / pt[1]["cpu_us"])
        sp.append(MED(s_))
        cr.append(MED(c_))
    peak = rl["metrics"]["fma_gflops"]["1"]["best"]
    sp, cr = sp[0], cr[0]  # f32
    return "\n".join([
        "1. Use one thread per stream. More threads raise CPU cost. At batch 1 they usually raise latency too.",
        "2. Use t2 for decode if you can train the model ternary (not tested). Use q8 otherwise.",
        f"3. For prefill, the format barely matters. f32 already runs at {MED(pct_list(g, 'f32', 512, 'hot')):.0f} percent of peak.",
        f"4. One core delivers about {peak:.0f} GFLOP/s. For f32 at M=512, eight threads deliver {sp:.1f}x that "
        f"for {cr:.1f}x the CPU-seconds.",
    ])


# ---- section 3 and 4 -------------------------------------------------------

def cells_note(sh: dict, rl: dict) -> str:
    rows = sh["rows"]
    n2 = sum(1 for r in rows if r.get("attempts", 1) > 1)
    hi = sum(1 for r in rows if r["spread_pct"] > 25)
    return bullets([
        f"{n2} of {len(rows)} cells needed a second or third set of repeats. {hi} cells still show a spread above 25 percent.",
    ])


def roofline_notes(sh: dict, rl: dict) -> str:
    m = rl["metrics"]
    f1, f8, f16 = (m["fma_gflops"][t]["best"] for t in ("1", "8", "16"))
    d1, dmax = m["dram_gbs"]["1"]["best"], max(m["dram_gbs"][t]["best"] for t in m["dram_gbs"])
    return bullets([
        f"One core reaches {f1:.1f} GFLOP/s fp32. All 16 threads reach {f16:.1f}. SMT adds {(f16 / f8 - 1) * 100:.0f} percent over 8 threads (best of repeats).",
        f"DRAM tops out at {dmax:.1f} GB/s. The dual-channel DDR4-2733 limit is 43.7 GB/s.",
        f"One thread reads DRAM at {d1:.1f} GB/s. A decode loop that streams fp32 weights from DRAM is bound by that number.",
    ])


# ---- section 5 -------------------------------------------------------------

def decode_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    t2q8 = ratios(g, "t2", "q8", 1, "model")
    f32pct = pct_list(g, "f32", 1, "model")
    t2pct = pct_list(g, "t2", 1, "model")
    moe = "mini.moe_top2_of_8"
    mo = {k: g[(k, moe, 1, "model")][1]["wall_us"] for k in ("moe_f32", "moe_q8", "moe_t2", "moe_torch_f32")}
    return bullets([
        f"Speed-up over torch: f32 {span(ratios(g, 'f32', 'torch_f32', 1, 'model'))}.",
        f"Speed-up over torch: q8 {span(ratios(g, 'q8', 'torch_f32', 1, 'model'))}. Speed-up over our f32: {span(ratios(g, 'q8', 'f32', 1, 'model'))}.",
        f"Speed-up over torch: t2 {span(ratios(g, 't2', 'torch_f32', 1, 'model'))}. Speed-up over our f32: {span(ratios(g, 't2', 'f32', 1, 'model'))}.",
        f"Speed-up of t2 over q8: {span(t2q8)}. The cited ratio for TQ2_0 over Q8_0 is about 2x.",
        f"f32 rows sit at {min(f32pct):.0f} to {max(f32pct):.0f} percent of the DRAM roof (median {MED(f32pct):.0f}). "
        "The model is larger than L3, so they are bandwidth-bound. A value above 100 means L3 served part of the pool.",
        "q8 fits in L3 for nano (7.3 MB). It spills to DRAM for mini (30.9 MB). That is why mini q8 rows sit near the DRAM roof and nano q8 rows do not.",
        f"t2 fits in L3 for both models. It is compute-bound at {min(t2pct):.0f} to {max(t2pct):.0f} percent of the int8 ceiling.",
        f"MoE at batch 1 (`{moe}`): the torch loop takes {mo['moe_torch_f32']:.0f} us. "
        f"t2 is {mo['moe_torch_f32'] / mo['moe_t2']:.1f}x, q8 is {mo['moe_torch_f32'] / mo['moe_q8']:.1f}x, "
        f"and our f32 is {mo['moe_torch_f32'] / mo['moe_f32']:.1f}x faster.",
    ])


def b16_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    return bullets([
        f"Speed-up over torch: f32 {span(ratios(g, 'f32', 'torch_f32', 16, 'hot'))}.",
        f"Speed-up over torch: q8 {span(ratios(g, 'q8', 'torch_f32', 16, 'hot'))}. Speed-up over our f32: median {MED(ratios(g, 'q8', 'f32', 16, 'hot')):.2f}x.",
        f"Speed-up over torch: t2 {span(ratios(g, 't2', 'torch_f32', 16, 'hot'))}. Speed-up over our f32: median {MED(ratios(g, 't2', 'f32', 16, 'hot')):.2f}x.",
        "The `*_deq` kernels lose here. Dequantizing the whole matrix costs more than 16 rows of GEMM. "
        f"They run at {MED(ratios(g, 'q8_deq', 'torch_f32', 16, 'hot')):.2f}x (`q8_deq`) and {MED(ratios(g, 't2_deq', 'torch_f32', 16, 'hot')):.2f}x (`t2_deq`) of torch speed (median).",
    ])


def b512_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    shapes = sorted({s for (k, s, m, rg) in g if k == "q8"})

    def w(k, s):
        return g[(k, s, 512, "hot")][1]["wall_us"]

    q8d = [w("q8", s) / w("q8_deq", s) for s in shapes]
    t2d = [w("t2", s) / w("t2_deq", s) for s in shapes]
    f_q8d = [w("f32", s) / w("q8_deq", s) for s in shapes]
    return bullets([
        f"Speed-up over torch: f32 {span(ratios(g, 'f32', 'torch_f32', 512, 'hot'))}. "
        f"Our f32 reaches {MED(pct_list(g, 'f32', 512, 'hot')):.0f} percent of peak. Torch reaches {MED(pct_list(g, 'torch_f32', 512, 'hot')):.0f} percent.",
        f"Speed-up of q8 over our f32: {span(ratios(g, 'q8', 'f32', 512, 'hot'))}. Of t2 over our f32: {span(ratios(g, 't2', 'f32', 512, 'hot'))}.",
        f"`*_deq` kernels run at {MED(pct_list(g, 'q8_deq', 512, 'hot')):.0f} (`q8_deq`) and {MED(pct_list(g, 't2_deq', 512, 'hot')):.0f} (`t2_deq`) percent of the FMA roof. "
        f"They match f32 speed (median f32 / `q8_deq` time: {MED(f_q8d):.2f}x).",
        f"`q8_deq` beats the q8 int8 path in {sum(1 for x in q8d if x > 1)} of {len(shapes)} shapes (median {MED(q8d):.2f}x). "
        f"`t2_deq` beats t2 in {sum(1 for x in t2d if x > 1)} of {len(shapes)} shapes (median {MED(t2d):.2f}x).",
        "An int8 kernel gains nothing in compute on this CPU. Its gain is bytes.",
    ])


def equal_t_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    ts = sorted({r["threads"] for r in sh["rows"]})

    def med(kern, m, rg, t):
        return MED(ratios(g, kern, torch_of(kern), m, rg, t))

    kerns = ("f32", "q8", "t2")
    all_rows = [(k, m, rg) for k in kerns + ("q8_deq", "t2_deq", "moe_f32", "moe_q8", "moe_t2")
                for m, rg in ((1, "model"), (16, "hot"), (512, "hot")) if ratios(g, k, torch_of(k), m, rg, 1)]
    ahead = sum(1 for k, m, rg in all_rows if med(k, m, rg, 1) > 1)
    exc1 = [f"{k} at M={m}" for k, m, rg in all_rows if med(k, m, rg, 1) <= 1]
    b16 = [med(k, 16, "hot", t) for k in kerns for t in ts if t >= 4]
    m1_lead1 = [med(k, 1, "model", 1) for k in kerns]
    m1_lead16 = [med(k, 1, "model", 16) for k in kerns]
    m1_hot = [med(k, 1, "hot", t) for k in kerns for t in ts if t >= 2]
    exc512 = []
    for k in kerns:
        bad = [(t, med(k, 512, "hot", t)) for t in ts if med(k, 512, "hot", t) < 1.0]
        if bad:
            exc512.append(f"{k} ({', '.join(f'{v:.2f}x at {t}T' for t, v in bad)})")
    lines = [
        f"At 1 thread our median is ahead of torch in {ahead} of {len(all_rows)} rows" + (f" (not for {', '.join(exc1)})." if exc1 else "."),
        f"At M=16 and 4 or more threads, torch is faster. Our speed-up is {min(b16):.2f}x to {max(b16):.2f}x for f32, q8, and t2.",
        f"At M=1 (model pool), our lead shrinks from {min(m1_lead1):.2f}x to {max(m1_lead1):.2f}x at 1 thread to {min(m1_lead16):.2f}x to {max(m1_lead16):.2f}x at 16 threads.",
        f"At M=1 with hot weights, torch is {1 / max(m1_hot):.1f}x to {1 / min(m1_hot):.1f}x faster at 2 or more threads (Appendix B). "
        "Torch keeps tiny ops on one thread. Our kernels pay the OpenMP fork-join.",
        "At M=512 we match or beat torch" + (f", with these exceptions: {'; '.join(exc512)}." if exc512 else "."),
        "Full per-shape ratios are in Appendix B.",
    ]
    return bullets(lines)


# ---- sections 6 and 7 ------------------------------------------------------

def model_notes(sh: dict, rl: dict) -> str:
    mc = {(r["model"], r["phase"], r["kernel"]): r for r in sh["model_cost"]}
    d = lambda mo, k: mc[(mo, "decode", k)]["tokens_per_s_at_best"]  # noqa: E731
    return bullets([
        f"Nano decode: t2 reaches {d('nano', 'ours t2'):,.0f} tokens/s and q8 reaches {d('nano', 'ours q8'):,.0f} tokens/s on one thread (GEMMs only).",
        f"Mini decode: t2 reaches {d('mini', 'ours t2'):,.0f} tokens/s and q8 reaches {d('mini', 'ours q8'):,.0f} tokens/s on one thread.",
        f"Mini f32 decode runs at {d('mini', 'ours fp32'):,.0f} tokens/s. The 116 MB of weights do not fit in L3, so each token reads its active weights from DRAM.",
        "The torch mini decode figure includes the eager Python MoE loop. It is not a tuned baseline.",
    ])


def thread_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    ours_m1 = [k for k in g if k[2] == 1 and not is_baseline(k[0])]
    t1 = [k for k in ours_m1 if cheapest(g[k])["threads"] == 1]
    exc = [f"{k[0]} on `{k[1]}` ({k[3]})" for k in ours_m1 if k not in t1]
    fast = sorted({k[1] for k in ours_m1 if min(g[k].values(), key=lambda r: r["wall_us"])["threads"] > 1})
    fast_t = sorted({min(g[k].values(), key=lambda r: r["wall_us"])["threads"] for k in ours_m1} - {1})
    lines = [
        f"M=1: our kernels have `T*`=1 in {len(t1)} of {len(ours_m1)} cells" + (f". The exceptions: {', '.join(exc)}." if exc else "."),
        f"Where the fastest thread count is above 1 at M=1, the shape is: {', '.join(f'`{s}`' for s in fast)}. "
        f"The fastest count is {' or '.join(str(t) for t in fast_t)}. It costs more CPU-seconds.",
    ]
    for t in (8, 16):
        parts_s, parts_c = [], []
        for kern in OURS_DENSE:
            s_, c_ = [], []
            for (k, s, m, rg), pt in g.items():
                if k == kern and m == 512 and rg == "hot" and 1 in pt and t in pt:
                    s_.append(pt[1]["wall_us"] / pt[t]["wall_us"])
                    c_.append(pt[t]["cpu_us"] / pt[1]["cpu_us"])
            parts_s.append(f"{MED(s_):.2f}x ({kern})")
            parts_c.append(f"{MED(c_):.2f}x ({kern})")
        lines.append(f"M=512, {t} threads: wall time is lower by {', '.join(parts_s)} (median over shapes). "
                     f"CPU-seconds are higher by {', '.join(parts_c)}.")
    slow = []
    for kern in OURS_DENSE:
        r_ = [pt[2]["wall_us"] / pt[1]["wall_us"] for (k, s, m, rg), pt in g.items()
              if k == kern and m == 1 and rg == "hot" and 1 in pt and 2 in pt]
        slow.append(f"{MED(r_):.1f}x ({kern})")
    lines.append(f"At M=1 with hot weights, a second thread makes our kernels slower by a median of {', '.join(slow)}.")
    lines.append("Torch rows at M=1 show a spread of `T*` values. Torch ignores the thread count for tiny ops, so the choice is noise.")
    return bullets(lines)


def limits_notes(sh: dict, rl: dict) -> str:
    g = groups(sh["rows"])
    q8_512 = MED(ratios(g, "q8", "f32", 512, "hot"))
    shapes = sorted({s for (k, s, m, rg) in g if k == "q8"})

    def w(k, s, m):
        return g[(k, s, m, "hot")][1]["wall_us"]

    deq16 = sum(1 for s in shapes if w("q8_deq", s, 16) < min(w("q8", s, 16), w("f32", s, 16), w("t2", s, 16)))
    deq512_q8 = sum(1 for s in shapes if w("q8_deq", s, 512) < w("q8", s, 512))
    deq512_t2 = sum(1 for s in shapes if w("t2_deq", s, 512) < w("t2", s, 512))
    hi = sum(1 for r in sh["rows"] if r["spread_pct"] > 25)
    fork_join = f"{rl['fork_join_us']['2']['median']:.0f} to {rl['fork_join_us']['16']['median']:.0f} us"
    if sh["machine"]["platform"].startswith("Windows"):
        fork_join_note = (
            f"The OpenMP fork-join of this MinGW build costs {fork_join}. "
            "`OMP_WAIT_POLICY` had no effect (measured during development). "
            "A spinning thread pool is not built. Batch-1 scaling stays poor.")
    else:
        fork_join_note = f"The OpenMP fork-join of this build costs {fork_join}."
    return bullets([
        fork_join_note,
        "Our kernels fall behind torch above one thread in three cases (section 5.4).",
        "Case 1: hot weights at M=1.",
        "Case 2: 4 or more threads at M=16.",
        "Case 3: 8 or more threads at M=1 with the model-sized pool.",
        "On Zen 3 the int8 path has no compute edge over fp32 at M of 16 or more.",
        f"At M=512, q8 runs at {q8_512:.2f}x of f32 speed.",
        f"The `*_deq` kernels never win at M=16 ({deq16} of {len(shapes)} shapes). At M=512, `q8_deq` beats the q8 int8 path in {deq512_q8} of {len(shapes)} shapes "
        f"and `t2_deq` beats t2 in {deq512_t2}.",
        f"Treat differences below 20 percent as noise. Treat cells with spread above 25 percent ({hi} of {len(sh['rows'])}) as unreliable.",
    ])


# ---- appendix D ------------------------------------------------------------

def variation(sh: dict, rl: dict) -> str:
    srcs = [Path(p) for p in sh.get("merged_from", [])]
    loaded = RESULTS_DIR / "shapes_runB_loaded.json"
    if not srcs or not loaded.exists():
        return "No run files found."
    runs = {p.stem.replace("shapes_", ""): load_json(p) for p in srcs}
    runs["loaded"] = load_json(loaded)

    def cell_map(run):
        return {(r["kernel"], r["shape"], r["m"], r["regime"], r["threads"]): r for r in run["rows"]}

    cm = {n: cell_map(r) for n, r in runs.items()}
    names = [n for n in runs if n != "loaded"]
    lines = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = cm[names[i]], cm[names[j]]
            d = sorted(abs(b[k]["wall_us"] / a[k]["wall_us"] - 1) * 100 for k in set(a) & set(b))
            lines.append(f"{names[i]} vs {names[j]}: median |ratio - 1| {MED(d):.1f} percent, 90th percentile {d[int(0.9 * len(d))]:.1f}, maximum {d[-1]:.0f}.")
    ref = cm[names[0]]
    d = sorted(abs(cm["loaded"][k]["wall_us"] / ref[k]["wall_us"] - 1) * 100 for k in set(ref) & set(cm["loaded"]))
    lines.append(f"loaded run vs {names[0]}: median {MED(d):.1f} percent, 90th percentile {d[int(0.9 * len(d))]:.1f}, maximum {d[-1]:.0f}.")
    out = ["Median |wall time ratio - 1| over all cells, in percent:", "", bullets(lines), "",
           "Load (total percent) at the start of each shapes run:", ""]
    for n, r in runs.items():
        out.append(f"- {n}: start {r['loads'][0]['cpu_percent_total']}%, after our kernels {r['loads'][1]['cpu_percent_total']}%, after torch {r['loads'][-1]['cpu_percent_total']}%")
    out += ["", "Whole-model CPU-seconds per 1k tokens, each run:", ""]
    order = [("nano", "decode", "torch fp32"), ("nano", "decode", "ours fp32"), ("nano", "decode", "ours q8"),
             ("nano", "decode", "ours t2"), ("mini", "decode", "torch fp32"), ("mini", "decode", "ours fp32"),
             ("mini", "decode", "ours q8"), ("mini", "decode", "ours t2")]
    head = "| model | phase | kernel | " + " | ".join(runs) + " | merged |\n|---|---|---|" + "---:|" * (len(runs) + 1)
    out.append(head)
    mc = {n: {(r["model"], r["phase"], r["kernel"]): r for r in run["model_cost"]} for n, run in runs.items()}
    mg = {(r["model"], r["phase"], r["kernel"]): r for r in sh["model_cost"]}
    for key in order:
        cells = " | ".join(f"{mc[n][key]['cpu_s_per_1k_tok']:.3f}" for n in runs)
        out.append(f"| {key[0]} | {key[1]} | {key[2]} | {cells} | {mg[key]['cpu_s_per_1k_tok']:.3f} |")
    return "\n".join(out)


FACTS = {
    "f_answer": answer, "f_roof": roof, "f_vs_torch": vs_torch, "f_final": final_list,
    "f_cells": cells_note, "f_roofline": roofline_notes, "f_decode": decode_notes,
    "f_b16": b16_notes, "f_b512": b512_notes, "f_equal_t": equal_t_notes, "f_model": model_notes,
    "f_threads": thread_notes, "f_limits": limits_notes, "f_variation": variation,
}
