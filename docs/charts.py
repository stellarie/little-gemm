"""Render the little-gemm README bench charts (SVG) for en, zh-CN, zh-TW, ja.

Numbers come from ~/research/little-gemm/bench-baseline.md (2026-10-26).
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
GEMM, OB, TORCH = "#d6457f", "#7a5cc9", "#c9952a"
INK, MUTED, GRID, BG = "#3d2f4a", "#7a6b86", "#ece6f0", "#fffafc"
FONT = "Noto Sans CJK SC, Noto Sans, DejaVu Sans, sans-serif"

# label key, % of OpenBLAS, % of torch (little-gemm speed)
REL = [
    ("fwd1", 101, 122), ("fwd8", 98, 121), ("dx8", 97, 118), ("dw8", 106, 125),
    ("m16", 161, 165), ("m1", 127, 193), ("m1p", 156, 249),
]
# size, little-gemm, OpenBLAS, torch GFLOP/s at 8 threads
SQ = [(256, 603.2, 537.2, 474.6), (1024, 649.5, 603.2, 547.9),
      (2048, 590.1, 661.9, 503.2), (4096, 586.9, 683.7, 519.3)]
PEAK8 = 791.8

T = {
    "en": dict(
        t1="Speed on littlest model shapes (OpenBLAS = 100)",
        s1="Median of the five littlest matmuls. Higher is faster.",
        t2="Square matmul, 8 threads (GFLOP/s)",
        s2="Packed weight. Dashed line: measured FMA peak, 791.8 GFLOP/s.",
        fwd1="train fwd, M=2048, 1T", fwd8="train fwd, M=2048, 8T",
        dx8="train dX, M=2048, 8T", dw8="train dW, 8T", m16="prompt, M=16, 1T",
        m1="decode, M=1, 1T", m1p="decode, M=1, big pool, 1T",
        peak="FMA peak", size="size",
    ),
    "zh-CN": dict(
        t1="littlest 模型形状上的速度（OpenBLAS = 100）",
        s1="五个 littlest 矩阵乘的中位数。越高越快。",
        t2="方阵乘法，8 线程（GFLOP/s）",
        s2="权重已打包。虚线：实测 FMA 峰值 791.8 GFLOP/s。",
        fwd1="训练前向，M=2048，1T", fwd8="训练前向，M=2048，8T",
        dx8="训练 dX，M=2048，8T", dw8="训练 dW，8T", m16="提示，M=16，1T",
        m1="解码，M=1，1T", m1p="解码，M=1，大权重池，1T",
        peak="FMA 峰值", size="尺寸",
    ),
    "zh-TW": dict(
        t1="littlest 模型形狀上的速度（OpenBLAS = 100）",
        s1="五個 littlest 矩陣乘的中位數。越高越快。",
        t2="方陣乘法，8 執行緒（GFLOP/s）",
        s2="權重已打包。虛線：實測 FMA 峰值 791.8 GFLOP/s。",
        fwd1="訓練前向，M=2048，1T", fwd8="訓練前向，M=2048，8T",
        dx8="訓練 dX，M=2048，8T", dw8="訓練 dW，8T", m16="提示，M=16，1T",
        m1="解碼，M=1，1T", m1p="解碼，M=1，大權重池，1T",
        peak="FMA 峰值", size="尺寸",
    ),
    "ja": dict(
        t1="littlest モデル形状での速度（OpenBLAS = 100）",
        s1="5 つの littlest 行列積の中央値。数値が大きいほど高速。",
        t2="正方行列積、8 スレッド（GFLOP/s）",
        s2="パック済み重み。破線：実測 FMA ピーク 791.8 GFLOP/s。",
        fwd1="学習 fwd, M=2048, 1T", fwd8="学習 fwd, M=2048, 8T",
        dx8="学習 dX, M=2048, 8T", dw8="学習 dW, 8T", m16="プロンプト, M=16, 1T",
        m1="デコード, M=1, 1T", m1p="デコード, M=1, 大プール, 1T",
        peak="FMA ピーク", size="サイズ",
    ),
}
FONTS = {
    "en": FONT,
    "zh-CN": FONT,
    "zh-TW": FONT.replace("CJK SC", "CJK TC"),
    "ja": "'Yu Gothic UI', 'Meiryo', 'Hiragino Sans', 'Noto Sans JP', sans-serif",
}


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def bar(x, y, w, h, fill):
    w = max(w, 4)
    return (f'<path d="M{x:.1f},{y:.1f} h{w-4:.1f} q4,0 4,4 v{h-8:.1f} q0,4 -4,4 '
            f'h{-(w-4):.1f} z" fill="{fill}"/>')


def legend(x, y):
    out = []
    for name, c in (("little-gemm", GEMM), ("OpenBLAS 0.3.34", OB), ("torch 2.14 CPU", TORCH)):
        out.append(f'<rect x="{x}" y="{y-10}" width="12" height="12" rx="3" fill="{c}"/>')
        out.append(text(x + 18, y, name, 13))
        x += 18 + len(name) * 7.4 + 22
    return "".join(out)


def wrap(w, h, body, font):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="{font}">'
            f'<rect width="{w}" height="{h}" rx="16" fill="{BG}"/>{body}</svg>')


def chart_rel(L):
    w, left, right, top, row = 860, 230, 60, 96, 46
    h = top + row * len(REL) + 40
    scale = (w - left - right) / 200
    b = [text(24, 36, L["t1"], 19, weight="bold"), text(24, 58, L["s1"], 13, MUTED),
         legend(24, 82)]
    for v in range(0, 201, 50):
        x = left + v * scale
        b.append(f'<line x1="{x:.1f}" y1="{top-6}" x2="{x:.1f}" y2="{h-34}" stroke="{GRID}"/>')
        b.append(text(x, h - 16, v, 11, MUTED, "middle"))
    x100 = left + 100 * scale
    b.append(f'<line x1="{x100:.1f}" y1="{top-6}" x2="{x100:.1f}" y2="{h-34}" '
             f'stroke="{OB}" stroke-dasharray="4 3"/>')
    for i, (key, vs_ob, vs_t) in enumerate(REL):
        y = top + i * row
        torch_rel = 100 * vs_ob / vs_t
        b.append(text(left - 12, y + 24, L[key], 13, INK, "end"))
        for j, (val, c) in enumerate(((vs_ob, GEMM), (100, OB), (torch_rel, TORCH))):
            yy = y + 4 + j * 12
            b.append(bar(left, yy, val * scale, 10, c))
            if j == 0:
                b.append(text(left + val * scale + 6, yy + 9, f"{val}", 12, INK, weight="bold"))
            elif j == 2:
                b.append(text(left + val * scale + 6, yy + 9, f"{torch_rel:.0f}", 11, MUTED))
    return wrap(w, h, "".join(b), FONTS[lang])


def chart_sq(L):
    w, left, right, top, bottom = 860, 70, 30, 100, 50
    h = 420
    ph = h - top - bottom
    vmax = 850
    y_of = lambda v: top + ph - v / vmax * ph
    b = [text(24, 36, L["t2"], 19, weight="bold"), text(24, 58, L["s2"], 13, MUTED),
         legend(24, 84)]
    for v in range(0, 801, 200):
        y = y_of(v)
        b.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="{GRID}"/>')
        b.append(text(left - 8, y + 4, v, 11, MUTED, "end"))
    yp = y_of(PEAK8)
    b.append(f'<line x1="{left}" y1="{yp:.1f}" x2="{w-right}" y2="{yp:.1f}" '
             f'stroke="{INK}" stroke-dasharray="6 4"/>')
    b.append(text(w - right - 4, yp - 6, L["peak"], 12, MUTED, "end"))
    gw = (w - left - right) / len(SQ)
    bw = 42
    for i, (n, g, o, t) in enumerate(SQ):
        cx = left + gw * (i + 0.5)
        for j, (val, c) in enumerate(((g, GEMM), (o, OB), (t, TORCH))):
            x = cx - 1.5 * bw - 2 + j * (bw + 2)
            y = y_of(val)
            b.append(f'<path d="M{x:.1f},{top+ph:.1f} v{-(top+ph-y-4):.1f} q0,-4 4,-4 '
                     f'h{bw-8} q4,0 4,4 v{top+ph-y-4:.1f} z" fill="{c}"/>')
            b.append(text(x + bw / 2, y - 6, f"{val:.0f}", 11,
                          INK if j == 0 else MUTED, "middle", "bold" if j == 0 else "normal"))
        b.append(text(cx, h - 22, f"{n}×{n}", 13, INK, "middle"))
    return wrap(w, h, "".join(b), FONTS[lang])


OUT.mkdir(parents=True, exist_ok=True)
for lang, L in T.items():
    sfx = "" if lang == "en" else f".{lang}"
    (OUT / f"bench-littlest{sfx}.svg").write_text(chart_rel(L), encoding="utf-8")
    (OUT / f"bench-square{sfx}.svg").write_text(chart_sq(L), encoding="utf-8")
