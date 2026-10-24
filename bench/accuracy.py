"""Output error of each weight format against fp32, and bytes per weight.

Gaussian weights and activations. The ternary row is post-training
quantization of weights that were not trained for ternary, so it shows the
kernel path, not model quality. See research/04-efficiency-frontier.md 5.4.

Usage: uv run --project gemm python gemm/bench/accuracy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import ig  # noqa: E402

import numpy as np  # noqa: E402

from little_gemm import reference as ref  # noqa: E402


def rel_rms(y, truth) -> float:
    return float(np.linalg.norm(y - truth) / np.linalg.norm(truth))


def main() -> None:
    rng = np.random.default_rng(7)
    print(f"{'N x K':>10s} {'format':28s} {'bits/weight':>11s} {'rel RMS error':>14s}")
    for n, k in [(256, 256), (1366, 256), (256, 683), (512, 384)]:
        w = rng.standard_normal((n, k), dtype=np.float32)
        x = rng.standard_normal((64, k), dtype=np.float32)
        truth = ref.matmul_ref(x, w)
        wq, ws = ig.q8_quantize(w)
        wq2, ws2 = ig.q8_quantize(w, pow2_scale=True)
        tern, ts = ig.t2_quantize(w)
        wd = ref.q8_dequant_ref(wq, ws)[:, :k]
        wd2 = ref.q8_dequant_ref(wq2, ws2)[:, :k]
        td = ref.t2_dequant_ref(tern, ts)
        xq, xs, _ = ref.act_quantize_ref(x)
        xd = xq[:, :k].astype(np.float32) * xs[:, None]
        kp32, kp128 = ig.round_up(k, 32), ig.round_up(k, 128)
        bits_q8 = (n * kp32 + ws.nbytes) * 8 / (n * k)
        bits_t2 = (n * kp128 // 4 + ts.nbytes) * 8 / (n * k)
        rows = [
            ("q8 weights only (fp16 scale)", bits_q8, rel_rms(ref.matmul_ref(x, wd), truth)),
            ("q8 weights, int8 activations", bits_q8, rel_rms(ig.q8_gemm(x, wq, ws, k), truth)),
            ("q8 pow2 scale, int8 activations", bits_q8, rel_rms(ig.q8_gemm(x, wq2, ws2, k), truth)),
            ("q8 pow2 scale, weights only", bits_q8, rel_rms(ref.matmul_ref(x, wd2), truth)),
            ("int8 activations only (fp32 W)", 32.0, rel_rms(ref.matmul_ref(xd, w), truth)),
            ("t2 absmean PTQ, int8 activations", bits_t2, rel_rms(ig.t2_gemm(x, ig.t2_pack(tern), ts, k), truth)),
            ("t2 absmean PTQ, weights only", bits_t2, rel_rms(ref.matmul_ref(x, td), truth)),
        ]
        for name, bits, err in rows:
            print(f"{f'{n}x{k}':>10s} {name:28s} {bits:11.3f} {err:14.5f}")
        print()
    # outlier activation: one large channel hurts the per-row int8 scale
    k = 256
    w = rng.standard_normal((256, k), dtype=np.float32)
    x = rng.standard_normal((64, k), dtype=np.float32)
    x[:, 7] *= 40.0
    truth = ref.matmul_ref(x, w)
    wq, ws = ig.q8_quantize(w)
    print(f"outlier channel x40, q8 with int8 activations: rel RMS error "
          f"{rel_rms(ig.q8_gemm(x, wq, ws, k), truth):.5f} "
          f"(weights only: {rel_rms(ref.matmul_ref(x, ref.q8_dequant_ref(wq, ws)[:, :k]), truth):.5f})")


if __name__ == "__main__":
    main()
