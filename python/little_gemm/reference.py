"""Pure numpy references for every kernel and every pack format.

These mirror the C code operation by operation (same float32 ops, same
rounding), so quantizers and packers can be compared bit for bit.
"""
from __future__ import annotations

import numpy as np

Q8_BLOCK, T2_BLOCK, ACT_PAD = 32, 128, 128


def round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def matmul_ref(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """X[M,K] @ W[N,K].T from fp32 inputs, accumulated in fp64."""
    return (x.astype(np.float64) @ w.astype(np.float64).T)


# ---- f32 panels ------------------------------------------------------------

def f32_pack_ref(w: np.ndarray) -> np.ndarray:
    n, k = w.shape
    npan = (n + 15) // 16
    padded = np.zeros((npan * 16, k), dtype=np.float32)
    padded[:n] = w
    # panel p, position kk, column j -> w[p*16 + j, kk]
    return padded.reshape(npan, 16, k).transpose(0, 2, 1).reshape(-1).copy()


def f32_unpack_ref(packed: np.ndarray, n: int, k: int) -> np.ndarray:
    npan = (n + 15) // 16
    return packed.reshape(npan, k, 16).transpose(0, 2, 1).reshape(npan * 16, k)[:n].copy()


# ---- activations -----------------------------------------------------------

def act_quantize_ref(x: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    m, k = x.shape
    kp = round_up(k, ACT_PAD)
    amax = np.abs(x).max(axis=1) if k else np.zeros(m, dtype=np.float32)
    amax = amax.astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, np.float32(1)), np.float32(0))
    inv = inv.astype(np.float32)
    xs = (amax / np.float32(127.0)).astype(np.float32)
    q = np.rint(x * inv[:, None]).astype(np.float32)
    q = np.clip(q, -127, 127).astype(np.int8)
    xq = np.zeros((m, kp), dtype=np.int8)
    xq[:, :k] = q
    bs = xq.reshape(m, kp // ACT_PAD, ACT_PAD).astype(np.int32).sum(axis=2).astype(np.int32)
    return xq, xs, bs


def act_quantize_blk_ref(x: np.ndarray):
    """One scale per 128 columns of each row. Pad columns are 0 and never count."""
    x = np.asarray(x, dtype=np.float32)
    m, k = x.shape
    kp = round_up(k, ACT_PAD)
    nb = kp // ACT_PAD
    padded = np.zeros((m, kp), dtype=np.float32)
    padded[:, :k] = x
    blocks = padded.reshape(m, nb, ACT_PAD)
    amax = np.abs(blocks).max(axis=2).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, np.float32(1)), np.float32(0))
    inv = inv.astype(np.float32)
    xs = (amax / np.float32(127.0)).astype(np.float32)
    q = np.rint(blocks * inv[:, :, None]).astype(np.float32)
    xq = np.clip(q, -127, 127).astype(np.int8).reshape(m, kp)
    return xq, xs


# ---- q8 --------------------------------------------------------------------

def q8_quantize_ref(w: np.ndarray, pow2_scale: bool = False):
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    kp = round_up(k, Q8_BLOCK)
    nb = kp // Q8_BLOCK
    padded = np.zeros((n, kp), dtype=np.float32)
    padded[:, :k] = w
    blocks = padded.reshape(n, nb, Q8_BLOCK)
    amax = np.abs(blocks).max(axis=2).astype(np.float32)
    d = (amax / np.float32(127.0)).astype(np.float32)
    if pow2_scale:
        mant, e = np.frexp(d)
        p2 = np.ldexp(np.float32(1.0), np.where(mant == 0.5, e - 1, e)).astype(np.float32)
        d = np.where(d > 0, p2, np.float32(0)).astype(np.float32)
    d16 = d.astype(np.float16)
    d = d16.astype(np.float32)
    safe = np.where(d == 0, np.float32(1), d)
    q = np.rint(blocks / safe[:, :, None])
    q = np.clip(q, -127, 127)
    q = np.where(d[:, :, None] == 0, 0, q).astype(np.int8)
    return q.reshape(n, kp), d16.view(np.uint16)


def q8_dequant_ref(wq: np.ndarray, ws: np.ndarray) -> np.ndarray:
    n, kp = wq.shape
    d = ws.view(np.float16).astype(np.float32)
    return (wq.astype(np.float32).reshape(n, kp // Q8_BLOCK, Q8_BLOCK) * d[:, :, None]).reshape(n, kp)


def q8_gemm_ref(x: np.ndarray, wq: np.ndarray, ws: np.ndarray) -> np.ndarray:
    """What the kernel computes: quantized activations times dequantized weights."""
    xq, xs, _ = act_quantize_ref(x)
    wd = q8_dequant_ref(wq, ws).astype(np.float64)
    xd = xq.astype(np.float64) * xs.astype(np.float64)[:, None]
    kp = wq.shape[1]
    return xd[:, :kp] @ wd.T


def q8_gemm_qb_ref(x: np.ndarray, wq: np.ndarray, ws: np.ndarray) -> np.ndarray:
    """Block-scale activations: quantized x times dequantized weights, in fp64."""
    xq, xs = act_quantize_blk_ref(x)
    m = xq.shape[0]
    kp = wq.shape[1]
    wd = q8_dequant_ref(wq, ws).astype(np.float64)
    xd = (xq.astype(np.float64).reshape(m, -1, ACT_PAD) * xs.astype(np.float64)[:, :, None]).reshape(m, -1)
    return xd[:, :kp] @ wd.T


# ---- t2 --------------------------------------------------------------------

def t2_quantize_ref(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    kp = round_up(k, T2_BLOCK)
    nb = kp // T2_BLOCK
    padded = np.zeros((n, kp), dtype=np.float64)
    padded[:, :k] = np.abs(w).astype(np.float64)
    counts = np.minimum(k - np.arange(nb) * T2_BLOCK, T2_BLOCK).astype(np.float64)
    sums = padded.reshape(n, nb, T2_BLOCK).sum(axis=2)
    d = (sums / counts[None, :]).astype(np.float32)
    d16 = d.astype(np.float16)
    d = d16.astype(np.float32)
    wp = np.zeros((n, kp), dtype=np.float32)
    wp[:, :k] = w
    safe = np.where(d == 0, np.float32(1), d)
    q = np.rint(wp.reshape(n, nb, T2_BLOCK) / safe[:, :, None])
    q = np.clip(q, -1, 1)
    q = np.where(d[:, :, None] == 0, 0, q).astype(np.int8).reshape(n, kp)[:, :k]
    return q.copy(), d16.view(np.uint16)


def t2_pack_ref(tern: np.ndarray) -> np.ndarray:
    n, k = tern.shape
    kp = round_up(k, T2_BLOCK)
    nb = kp // T2_BLOCK
    codes = np.ones((n, kp), dtype=np.uint8)  # padding is the value 0, code 1
    codes[:, :k] = (tern.astype(np.int16) + 1).astype(np.uint8)
    c = codes.reshape(n, nb, 4, 32)  # [..., s, j] holds value j + 32*s
    packed = c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)
    return packed.reshape(n, nb * 32).astype(np.uint8)


def t2_unpack_ref(packed: np.ndarray, k: int) -> np.ndarray:
    n = packed.shape[0]
    nb = packed.shape[1] // 32
    b = packed.reshape(n, nb, 1, 32)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    codes = (b >> shifts) & 3
    return (codes.astype(np.int16) - 1).astype(np.int8).reshape(n, nb * 128)[:, :k].copy()


def t2_dequant_ref(tern: np.ndarray, ws: np.ndarray) -> np.ndarray:
    n, k = tern.shape
    nb = ws.shape[1]
    d = ws.view(np.float16).astype(np.float32)
    padded = np.zeros((n, nb * T2_BLOCK), dtype=np.float32)
    padded[:, :k] = tern
    out = (padded.reshape(n, nb, T2_BLOCK) * d[:, :, None]).reshape(n, nb * T2_BLOCK)
    return out[:, :k]


def t2_gemm_ref(x: np.ndarray, tern: np.ndarray, ws: np.ndarray) -> np.ndarray:
    xq, xs, _ = act_quantize_ref(x)
    k = tern.shape[1]
    wd = t2_dequant_ref(tern, ws).astype(np.float64)
    xd = xq.astype(np.float64) * xs.astype(np.float64)[:, None]
    return xd[:, :k] @ wd.T


# ---- moe -------------------------------------------------------------------

def silu(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return a / (1.0 + np.exp(-a))


def moe_ref(x, idx, gate_w, wg, wu, wd) -> np.ndarray:
    """Per-token reference in fp64. wg/wu: [E,F,H], wd: [E,H,F] (dequantized)."""
    t, h = x.shape
    topk = idx.shape[1]
    y = np.zeros((t, h), dtype=np.float64)
    x64 = x.astype(np.float64)
    for ti in range(t):
        for j in range(topk):
            e = idx[ti, j]
            g = wg[e].astype(np.float64) @ x64[ti]
            u = wu[e].astype(np.float64) @ x64[ti]
            hid = silu(g) * u
            w = 1.0 if gate_w is None else float(gate_w[ti, j])
            y[ti] += w * (wd[e].astype(np.float64) @ hid)
    return y


def silu_grad(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    s = 1.0 / (1.0 + np.exp(-a))
    return s * (1.0 + a * (1.0 - s))


def moe_route_ref(idx: np.ndarray, e: int):
    """Stable sort of slots by expert. Returns (slot2pos, pos2slot)."""
    flat = np.asarray(idx).reshape(-1)
    pos2slot = np.argsort(flat, kind="stable").astype(np.int32)
    slot2pos = np.empty_like(pos2slot)
    slot2pos[pos2slot] = np.arange(flat.size, dtype=np.int32)
    return slot2pos, pos2slot


def moe_save_ref(x, idx, gate_w, wg, wu, wd):
    """fp64 forward. Returns y and (g, u, yb, slot2pos) in expert order."""
    t, h = x.shape
    topk = idx.shape[1]
    f = wg.shape[1]
    slot2pos, _ = moe_route_ref(idx, wg.shape[0])
    g = np.zeros((t * topk, f))
    u = np.zeros((t * topk, f))
    yb = np.zeros((t * topk, h))
    y = np.zeros((t, h))
    x64 = x.astype(np.float64)
    for ti in range(t):
        for j in range(topk):
            s = ti * topk + j
            e = idx[ti, j]
            p = slot2pos[s]
            g[p] = wg[e].astype(np.float64) @ x64[ti]
            u[p] = wu[e].astype(np.float64) @ x64[ti]
            yb[p] = wd[e].astype(np.float64) @ (silu(g[p]) * u[p])
            y[ti] += float(gate_w[ti, j]) * yb[p]
    return y, g, u, yb, slot2pos


def moe_bwd_ref(x, idx, gate_w, wg, wu, wd, dy):
    """fp64 backward, one slot at a time. Returns (dx, dwg, dwu, dwd, dgate_w)."""
    t, h = x.shape
    topk = idx.shape[1]
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)
    dx = np.zeros((t, h))
    dwg = np.zeros(wg.shape)
    dwu = np.zeros(wu.shape)
    dwd = np.zeros(wd.shape)
    dgw = np.zeros((t, topk))
    for ti in range(t):
        for j in range(topk):
            e = idx[ti, j]
            g = wg[e].astype(np.float64) @ x64[ti]
            u = wu[e].astype(np.float64) @ x64[ti]
            hid = silu(g) * u
            dgw[ti, j] = dy64[ti] @ (wd[e].astype(np.float64) @ hid)
            dyb = float(gate_w[ti, j]) * dy64[ti]
            dh = wd[e].astype(np.float64).T @ dyb
            dg = dh * u * silu_grad(g)
            du = dh * silu(g)
            dx[ti] += wg[e].astype(np.float64).T @ dg + wu[e].astype(np.float64).T @ du
            dwd[e] += np.outer(dyb, hid)
            dwg[e] += np.outer(dg, x64[ti])
            dwu[e] += np.outer(du, x64[ti])
    return dx, dwg, dwu, dwd, dgw
