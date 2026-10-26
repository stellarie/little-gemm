"""Benchmark cases, byte accounting, and roofline metrics shared by
shapes.py (our kernels), torch_rows.py (torch CPU fp32 baseline), and
openblas_rows.py (OpenBLAS fp32 baseline).

Model shapes follow the project plan:
  nano: 6 layers, hidden 256, gated FFN 683, vocab 8192, dense.
  mini: 8 layers, hidden 384, 8 routed experts (top-2) of gated FFN 256,
        1 shared expert, vocab 8192.
  littlest: the trained model, run F. 6 layers, hidden 256, 8 query heads,
        1 KV head of dim 32, gated FFN 1024, tied vocab 8192 head. It also
        has training cases: the forward at M=2048 and the two backward
        products of each Linear (train/gemm_autograd.py).
Attention is modeled as four dense hidden x hidden projections per layer
(q, k, v, o). That is the stage 2 attention. The stage 3 attention (MLA) is
not modeled. Norms, RoPE, softmax, and the KV cache are not GEMMs and are
outside this library.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from benchlib import L2_BYTES_PER_CORE, L3_BYTES

M_LIST = (1, 16, 512)
M_TRAIN = 2048  # rows per training micro-batch
SEED = 20261020

# Kernel names. The family picks the compute roof: f32 FMA or int8 dot.
# The deq kernels dequantize to fp32 first, so they run on the FMA roof.
FAMILY = {
    "f32": "fma", "q8": "i8dot", "t2": "i8dot", "q8_deq": "fma", "t2_deq": "fma",
    "torch_f32": "fma", "openblas_f32": "fma", "moe_f32": "fma", "moe_q8": "i8dot", "moe_t2": "i8dot",
    "moe_torch_f32": "fma",
}
OUR_DENSE_KERNELS = ("f32", "q8", "t2", "q8_deq", "t2_deq")
OUR_MOE_KERNELS = ("moe_f32", "moe_q8", "moe_t2")
MOE_FMT = {"moe_f32": 0, "moe_q8": 1, "moe_t2": 2}


@dataclass(frozen=True)
class Dense:
    name: str    # "nano.qkv"
    model: str
    n: int       # output rows
    k: int       # input columns
    ms: tuple[int, ...] | None = None  # token counts; None means M_LIST


@dataclass(frozen=True)
class Moe:
    name: str
    model: str
    e: int
    topk: int
    f: int
    h: int


DENSE = [
    Dense("nano.qkv", "nano", 768, 256),
    Dense("nano.attn_out", "nano", 256, 256),
    Dense("nano.ffn_up", "nano", 1366, 256),
    Dense("nano.ffn_down", "nano", 256, 683),
    Dense("nano.lm_head", "nano", 8192, 256),
    Dense("mini.qkv", "mini", 1152, 384),
    Dense("mini.attn_out", "mini", 384, 384),
    Dense("mini.expert_up", "mini", 512, 384),
    Dense("mini.expert_down", "mini", 384, 256),
    Dense("mini.lm_head", "mini", 8192, 384),
]


def _littlest() -> list[Dense]:
    """Forward cases of run F, then the backward products at M_TRAIN.

    Y[M,K] = dY[M,N] W[N,K] is a GEMM with N'=K and K'=N.
    Y[N,K] = dY^T[N,M] X[M,K] is a GEMM with M'=N, N'=K, and K'=M_TRAIN.
    """
    fwd = (("qkv", 320, 256), ("attn_out", 256, 256), ("gate_up", 2048, 256),
           ("down", 256, 1024), ("lm_head", 8192, 256))
    out = [Dense(f"littlest.{name}", "littlest", n, k, ms=M_LIST + (M_TRAIN,)) for name, n, k in fwd]
    for name, n, k in fwd:
        out.append(Dense(f"littlest.{name}.bwd_dx", "littlest", k, n, ms=(M_TRAIN,)))
        out.append(Dense(f"littlest.{name}.bwd_dw", "littlest", k, M_TRAIN, ms=(n,)))
    return out


DENSE += _littlest()
MOE = [
    Moe("mini.moe_top2_of_8", "mini", 8, 2, 256, 384),
    Moe("mini.shared_ffn", "mini", 1, 1, 256, 384),
]
DENSE_BY_NAME = {d.name: d for d in DENSE}
MOE_BY_NAME = {m.name: m for m in MOE}

LAYERS = {"nano": 6, "mini": 8, "littlest": 6}
TRAIN_SUFFIXES = (".bwd_dx", ".bwd_dw")


def ms_of(d: Dense) -> tuple[int, ...]:
    return d.ms or M_LIST


def kernels_of(d: Dense) -> tuple[str, ...]:
    """Backward products only exist as f32 in training."""
    return ("f32",) if d.name.endswith(TRAIN_SUFFIXES) else OUR_DENSE_KERNELS


def kernel_family(kernel: str) -> str:
    return FAMILY[kernel]


def weight_bytes_dense(kernel: str, n: int, k: int) -> int:
    """Bytes of one weight matrix in the kernel's format (padding and scales included)."""
    if kernel in ("f32",):
        return -(-n // 16) * 16 * k * 4
    if kernel in ("q8", "q8_deq"):
        kp = -(-k // 32) * 32
        return n * kp + n * (kp // 32) * 2
    if kernel in ("t2", "t2_deq"):
        kp = -(-k // 128) * 128
        return n * kp // 4 + n * (kp // 128) * 2
    if kernel in ("torch_f32", "openblas_f32"):
        return n * k * 4
    raise KeyError(kernel)


def weight_bytes_moe(kernel: str, m: Moe, experts: int | None = None) -> int:
    base = {"moe_f32": "f32", "moe_q8": "q8", "moe_t2": "t2", "moe_torch_f32": "torch_f32"}[kernel]
    e = m.e if experts is None else experts
    return e * (2 * weight_bytes_dense(base, m.f, m.h) + weight_bytes_dense(base, m.h, m.f))


def model_bytes(model: str, fmt: str) -> int:
    """All GEMM weights of a model in one format ('f32', 'q8', 't2', 'torch_f32')."""
    total = 0
    for d in DENSE:
        if d.model != model or d.name.endswith(("expert_up", "expert_down") + TRAIN_SUFFIXES):
            continue
        reps = 1 if d.name.endswith("lm_head") else LAYERS[model]
        total += reps * weight_bytes_dense(fmt, d.n, d.k)
    for m in MOE:
        if m.model == model:
            total += LAYERS[model] * (2 * weight_bytes_dense(fmt, m.f, m.h) * m.e
                                      + weight_bytes_dense(fmt, m.h, m.f) * m.e)
    return total


def kernel_fmt(kernel: str) -> str:
    return {"f32": "f32", "q8": "q8", "t2": "t2", "q8_deq": "q8", "t2_deq": "t2",
            "torch_f32": "torch_f32", "openblas_f32": "torch_f32", "moe_f32": "f32", "moe_q8": "q8", "moe_t2": "t2",
            "moe_torch_f32": "torch_f32"}[kernel]


def dense_rows_order():
    """Config list for dense GEMMs: (kernel, shape, m, regime)."""
    for d in DENSE:
        for m in M_LIST:
            regimes = ("hot", "model") if m == 1 else ("hot",)
            for regime in regimes:
                yield d, m, regime


def pool_copies(matrix_bytes: int, model_total: int, cap_bytes: int = 600 * 1024 * 1024) -> int:
    """Copies of one matrix so that cycling through them touches `model_total` bytes."""
    p = math.ceil(model_total / max(matrix_bytes, 1))
    p = max(p, 1)
    return int(min(p, max(cap_bytes // max(matrix_bytes, 1), 1), 512))


def residency(resident_bytes: float, threads: int) -> str:
    """Cache level that serves the weights, from a capacity rule of thumb."""
    l2_cap = min(threads, 8) * L2_BYTES_PER_CORE * 0.5
    if resident_bytes <= l2_cap:
        return "L2"
    if resident_bytes <= L3_BYTES * 0.75:
        return "L3"
    return "DRAM"


def route(t: int, e: int, topk: int, rng: np.random.Generator):
    """Uniform random top-k routing with softmax-like gate weights."""
    if t == 1 and e == 8 and topk == 2:
        idx = np.array([[2, 5]], dtype=np.int32)  # fixed pair for the batch-1 case
    else:
        idx = np.stack([rng.choice(e, size=topk, replace=False) for _ in range(t)]).astype(np.int32)
    gw = rng.random((t, topk), dtype=np.float32)
    gw /= gw.sum(axis=1, keepdims=True)
    return idx, gw


def finalize(raw: dict, roofline: dict) -> dict:
    """Turn one raw measurement into a row with roofline metrics."""
    from benchlib import summarize

    kernel, m, t = raw["kernel"], raw["m"], raw["threads"]
    family = kernel_family(kernel)
    if raw["kind"] == "dense":
        flops = 2.0 * m * raw["n"] * raw["k"]
        act_bytes = m * raw["k"] * 4 + m * raw["n"] * 4
        weight_bytes = weight_bytes_dense(kernel, raw["n"], raw["k"])
        touched = weight_bytes
    else:
        mo = MOE_BY_NAME[raw["shape"]]
        flops = 2.0 * m * mo.topk * 3 * mo.f * mo.h
        act_bytes = m * mo.h * 4 * 2 + m * mo.topk * mo.f * 4
        touched = weight_bytes_moe(kernel, mo, raw["active_experts"])
        weight_bytes = weight_bytes_moe(kernel, mo)
    bytes_min = touched + act_bytes
    resident = raw["resident_bytes"] if raw["regime"] == "model" else touched
    level = residency(resident, t)

    mets = roofline["metrics"]
    comp = mets["fma_gflops" if family == "fma" else "i8dot_gops"][str(t)]["best"]
    bw = mets[{"L2": "l2_gbs", "L3": "l3_gbs", "DRAM": "dram_gbs"}[level]][str(t)]["best"]
    ai = flops / bytes_min
    mem_roof = ai * bw
    roof = min(comp, mem_roof)

    wall = summarize(raw["wall_s"])
    cpu = summarize(raw["cpu_s"])
    gflops = flops / wall["median"] / 1e9
    return {
        **{k: raw[k] for k in ("kernel", "shape", "kind", "m", "threads", "regime")},
        "n": raw.get("n"), "k": raw.get("k"),
        "flops": flops, "weight_bytes": weight_bytes, "bytes_min": bytes_min,
        "level": level, "ai_flop_per_byte": ai,
        "wall_us": wall["median"] * 1e6, "wall_us_min": wall["min"] * 1e6,
        "wall_us_max": wall["max"] * 1e6, "spread_pct": wall["spread_pct"],
        "cpu_us": cpu["median"] * 1e6,
        "gflops": gflops, "gbs": bytes_min / wall["median"] / 1e9,
        "compute_roof": comp, "mem_roof": mem_roof, "roof": roof,
        "bound": "compute" if comp <= mem_roof else "memory",
        "pct_roof": 100.0 * gflops / roof,
        "pct_compute_peak": 100.0 * gflops / comp,
        "cpu_s_per_1k_tok": cpu["median"] / m * 1000.0,
        "wall_s_per_1k_tok": wall["median"] / m * 1000.0,
        "reps": raw["reps"], "attempts": raw.get("attempts", 1),
    }
