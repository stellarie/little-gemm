"""ctypes binding for the little_gemm C library.

Matrix convention for every kernel: Y[M,N] = X[M,K] @ W[N,K].T
"""
from __future__ import annotations

import ctypes
import os
import sys
from ctypes import c_double, c_float, c_int, c_int64, c_void_p
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FMT_F32, FMT_Q8, FMT_T2 = 0, 1, 2
Q8_BLOCK, T2_BLOCK, ACT_PAD = 32, 128, 128


CPUINFO = Path("/proc/cpuinfo")
REQUIRED_CPU_FLAGS = ("avx2", "fma", "f16c")
PF_AVX2_INSTRUCTIONS_AVAILABLE = 40


def _missing_cpu_flags_cpuinfo(cpuinfo: str | os.PathLike) -> list[str]:
    """Return the required CPU flags absent from the first `flags` line.

    Returns an empty list when the file cannot be read, so a sandbox
    without /proc still loads the library.
    """
    try:
        with open(cpuinfo, encoding="ascii", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    flags: set[str] = set()
    for line in lines:
        key, sep, value = line.partition(":")
        if sep and key.strip() == "flags":
            flags = set(value.split())
            break
    return [flag for flag in REQUIRED_CPU_FLAGS if flag not in flags]


def _win32_feature_present(feature: int) -> bool:
    return bool(ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(feature))


def _missing_cpu_flags_win32() -> list[str]:
    """Return ["avx2"] when Windows reports no AVX2.

    Windows has no processor feature for FMA or F16C. A CPU with AVX2
    has both.
    """
    if _win32_feature_present(PF_AVX2_INSTRUCTIONS_AVAILABLE):
        return []
    return ["avx2"]


def missing_cpu_flags(cpuinfo: str | os.PathLike | None = None) -> list[str]:
    """Return the required CPU flags this CPU lacks.

    An explicit `cpuinfo` path always reads that file. Without it, Windows
    asks the OS and every other host reads /proc/cpuinfo.
    """
    if cpuinfo is None and sys.platform == "win32":
        return _missing_cpu_flags_win32()
    return _missing_cpu_flags_cpuinfo(CPUINFO if cpuinfo is None else cpuinfo)


def check_cpu_flags(cpuinfo: str | os.PathLike | None = None) -> None:
    """Raise ImportError that names each missing CPU flag."""
    missing = missing_cpu_flags(cpuinfo)
    if missing:
        raise ImportError(
            f"little_gemm needs CPU flags that this CPU lacks: {', '.join(missing)}"
        )


def _build_target() -> tuple[str, list[Path], str]:
    """Return the library file name, its build directories, and the build command."""
    build = ROOT / "build"
    if sys.platform == "win32":
        return (
            "little_gemm.dll",
            [build, build / "Release"],
            "cmake -S . -B build -G Ninja && cmake --build build",
        )
    return "liblittle_gemm.so", [build], "cmake -S . -B build && cmake --build build"


def _find_lib() -> Path:
    env = os.environ.get("LITTLE_GEMM_LIB")
    if env:
        return Path(env)
    name, build_dirs, command = _build_target()
    for build_dir in build_dirs:
        cand = build_dir / name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"little_gemm library not built. Run: {command}")


check_cpu_flags()
lib = ctypes.CDLL(str(_find_lib()))

_P = c_void_p
_sig = {
    "little_abi_version": (c_int, []),
    "little_max_threads": (c_int, []),
    "little_f32_packed_floats": (c_int64, [c_int64, c_int64]),
    "little_f32_pack": (None, [_P, c_int64, c_int64, _P]),
    "little_f32_pack_mt": (None, [_P, c_int64, c_int64, _P, c_int]),
    "little_f32_pack_t": (None, [_P, c_int64, c_int64, _P, c_int]),
    "little_f32_transpose": (None, [_P, c_int64, c_int64, _P, c_int]),
    "little_f32_unpack": (None, [_P, c_int64, c_int64, _P]),
    "little_f32_gemm": (c_int, [_P, c_int64, _P, c_int64, c_int64, _P, c_int]),
    "little_f32_gemv": (c_int, [_P, _P, c_int64, c_int64, _P, c_int]),
    "little_act_kp": (c_int64, [c_int64]),
    "little_act_quantize": (None, [_P, c_int64, c_int64, _P, _P, _P, c_int]),
    "little_act_quantize_blk": (None, [_P, c_int64, c_int64, _P, _P, c_int]),
    "little_q8_kp": (c_int64, [c_int64]),
    "little_q8_quantize": (None, [_P, c_int64, c_int64, c_int, _P, _P]),
    "little_q8_gemm": (c_int, [_P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_q8_gemv": (c_int, [_P, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_q8_gemm_q": (c_int, [_P, _P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_q8_gemm_qb": (c_int, [_P, _P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_q8_gemm_b": (c_int, [_P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_q8_gemm_deq": (c_int, [_P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_t2_kp": (c_int64, [c_int64]),
    "little_t2_quantize": (None, [_P, c_int64, c_int64, _P, _P]),
    "little_t2_pack": (None, [_P, c_int64, c_int64, _P]),
    "little_t2_unpack": (None, [_P, c_int64, c_int64, _P]),
    "little_t2_gemm": (c_int, [_P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_t2_gemv": (c_int, [_P, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_t2_gemm_q": (c_int, [_P, _P, _P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_t2_gemm_deq": (c_int, [_P, c_int64, _P, _P, c_int64, c_int64, _P, c_int]),
    "little_matrix_bytes": (c_int64, [c_int, c_int64, c_int64]),
    "little_scale_bytes": (c_int64, [c_int, c_int64, c_int64]),
    "little_moe_grouped": (
        c_int,
        [c_int, _P, c_int64, c_int64, c_int64, c_int64, c_int64, _P, _P,
         _P, _P, _P, _P, _P, _P, _P, c_int],
    ),
    "little_moe_grouped_save": (
        c_int,
        [_P, c_int64, c_int64, c_int64, c_int64, c_int64, _P, _P,
         _P, _P, _P, _P, _P, _P, _P, _P, c_int],
    ),
    "little_moe_grouped_bwd": (
        c_int,
        [_P, c_int64, c_int64, c_int64, c_int64, c_int64, _P, _P, _P,
         _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, c_int],
    ),
    "little_probe_fma_gflops": (c_double, [c_int, c_int64]),
    "little_probe_i8dot_gops": (c_double, [c_int, c_int64]),
    "little_probe_read_gbs": (c_double, [c_int, c_int64, c_int64]),
    "little_probe_fork_join_s": (c_double, [c_int, c_int64]),
    "little_noop": (None, [c_int64] * 7),
}
for _name, (_res, _args) in _sig.items():
    _fn = getattr(lib, _name)
    _fn.restype = _res
    _fn.argtypes = _args

assert lib.little_abi_version() == 1, "ABI mismatch between binding and library"


def ptr(a) -> int | None:
    """Raw address of a numpy array, or None."""
    return None if a is None else a.ctypes.data


def aligned_empty(shape, dtype, align: int = 64) -> np.ndarray:
    """Uninitialised array whose data pointer is `align`-byte aligned."""
    dtype = np.dtype(dtype)
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    raw = np.empty(nbytes + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + nbytes].view(dtype).reshape(shape)


def aligned_copy(a: np.ndarray, align: int = 64) -> np.ndarray:
    out = aligned_empty(a.shape, a.dtype, align)
    out[...] = a
    return out


def _f32c(a, ndim: int | None = None, name: str = "array") -> np.ndarray:
    a = np.asarray(a)
    if a.dtype != np.float32:
        raise TypeError(f"{name}: expected float32, got {a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim}D array, got {a.ndim}D")
    return np.ascontiguousarray(a)


def _check_c(
    a,
    dtype,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    min_size: int | None = None,
    name: str = "array",
) -> np.ndarray:
    a = np.asarray(a)
    want = np.dtype(dtype)
    if a.dtype != want:
        raise TypeError(f"{name}: expected {want}, got {a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim}D array, got {a.ndim}D")
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {a.shape}")
    if min_size is not None and a.size < min_size:
        raise ValueError(f"{name}: expected at least {min_size} elements, got {a.size}")
    return np.ascontiguousarray(a)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with code {rc}")


def round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


# ---- f32 -------------------------------------------------------------------

def f32_pack(w: np.ndarray, threads: int = 1) -> np.ndarray:
    w = _f32c(w, ndim=2, name="w")
    n, k = w.shape
    out = aligned_empty(lib.little_f32_packed_floats(n, k), np.float32)
    lib.little_f32_pack_mt(ptr(w), n, k, ptr(out), threads)
    return out


def f32_pack_t(w: np.ndarray, threads: int = 1) -> np.ndarray:
    """Pack ``w.T`` for ``f32_gemm`` without materialising the transpose."""
    w = _f32c(w, ndim=2, name="w")
    k, n = w.shape
    out = aligned_empty(lib.little_f32_packed_floats(n, k), np.float32)
    lib.little_f32_pack_t(ptr(w), k, n, ptr(out), threads)
    return out


def f32_transpose(a: np.ndarray, threads: int = 1) -> np.ndarray:
    """``a.T`` as a C-contiguous array."""
    a = _f32c(a, ndim=2, name="a")
    rows, cols = a.shape
    out = np.empty((cols, rows), dtype=np.float32)
    lib.little_f32_transpose(ptr(a), rows, cols, ptr(out), threads)
    return out


def f32_unpack(packed: np.ndarray, n: int, k: int) -> np.ndarray:
    packed = _check_c(
        packed, np.float32, min_size=lib.little_f32_packed_floats(n, k), name="packed"
    )
    out = np.empty((n, k), dtype=np.float32)
    lib.little_f32_unpack(ptr(packed), n, k, ptr(out))
    return out


def f32_gemm(x: np.ndarray, packed: np.ndarray, n: int, threads: int = 1) -> np.ndarray:
    x = _f32c(x, ndim=2, name="x")
    m, k = x.shape
    packed = _check_c(
        packed, np.float32, min_size=lib.little_f32_packed_floats(n, k), name="packed"
    )
    y = np.empty((m, n), dtype=np.float32)
    _check(lib.little_f32_gemm(ptr(x), m, ptr(packed), n, k, ptr(y), threads), "f32_gemm")
    return y


# ---- activation quantization ----------------------------------------------

def act_quantize(x: np.ndarray, threads: int = 1):
    x = _f32c(x, ndim=2, name="x")
    m, k = x.shape
    kp = lib.little_act_kp(k)
    xq = np.empty((m, kp), dtype=np.int8)
    xs = np.empty(m, dtype=np.float32)
    bs = np.empty((m, kp // 128), dtype=np.int32)
    lib.little_act_quantize(ptr(x), m, k, ptr(xq), ptr(xs), ptr(bs), threads)
    return xq, xs, bs


def act_quantize_blk(x: np.ndarray, threads: int = 1):
    """One scale per 128 columns. Returns (xq [M,kp] int8, xs [M,kp/128] fp32)."""
    x = _f32c(x, ndim=2, name="x")
    m, k = x.shape
    kp = lib.little_act_kp(k)
    xq = np.empty((m, kp), dtype=np.int8)
    xs = np.empty((m, kp // 128), dtype=np.float32)
    lib.little_act_quantize_blk(ptr(x), m, k, ptr(xq), ptr(xs), threads)
    return xq, xs


# ---- q8 --------------------------------------------------------------------

def q8_quantize(w: np.ndarray, pow2_scale: bool = False):
    w = _f32c(w, ndim=2, name="w")
    n, k = w.shape
    kp = lib.little_q8_kp(k)
    wq = aligned_empty((n, kp), np.int8)
    ws = aligned_empty((n, kp // Q8_BLOCK), np.uint16)
    lib.little_q8_quantize(ptr(w), n, k, int(pow2_scale), ptr(wq), ptr(ws))
    return wq, ws


def q8_gemm(x, wq, ws, k: int, threads: int = 1, deq: bool = False,
            act: str = "row") -> np.ndarray:
    """``act`` picks the activation scales: "row" or "blk". ``deq`` ignores it."""
    if act not in ("row", "blk"):
        raise ValueError(f"act must be 'row' or 'blk', got {act!r}")
    x = _f32c(x, ndim=2, name="x")
    m = x.shape[0]
    if x.shape[1] != k:
        raise ValueError(f"x: expected shape ({m}, {k}), got {x.shape}")
    kp = lib.little_q8_kp(k)
    wq = _check_c(wq, np.int8, ndim=2, name="wq")
    n = wq.shape[0]
    if wq.shape[1] != kp:
        raise ValueError(f"wq: expected shape ({n}, {kp}), got {wq.shape}")
    ws = _check_c(ws, np.uint16, shape=(n, kp // Q8_BLOCK), name="ws")
    y = np.empty((m, n), dtype=np.float32)
    if deq:
        fn = lib.little_q8_gemm_deq
    else:
        fn = lib.little_q8_gemm_b if act == "blk" else lib.little_q8_gemm
    _check(fn(ptr(x), m, ptr(wq), ptr(ws), n, k, ptr(y), threads), "q8_gemm")
    return y


# ---- t2 --------------------------------------------------------------------

def t2_quantize(w: np.ndarray):
    """Absmean ternary quantizer. Returns (tern int8 [N,K], scales uint16)."""
    w = _f32c(w, ndim=2, name="w")
    n, k = w.shape
    nb = lib.little_t2_kp(k) // T2_BLOCK
    tern = np.empty((n, k), dtype=np.int8)
    ws = aligned_empty((n, nb), np.uint16)
    lib.little_t2_quantize(ptr(w), n, k, ptr(tern), ptr(ws))
    return tern, ws


def t2_pack(tern: np.ndarray) -> np.ndarray:
    tern = np.ascontiguousarray(tern, dtype=np.int8)
    if tern.ndim != 2:
        raise ValueError(f"tern: expected 2D array, got {tern.ndim}D")
    n, k = tern.shape
    packed = aligned_empty((n, lib.little_t2_kp(k) // 4), np.uint8)
    lib.little_t2_pack(ptr(tern), n, k, ptr(packed))
    return packed


def t2_unpack(packed: np.ndarray, k: int) -> np.ndarray:
    packed = _check_c(packed, np.uint8, ndim=2, name="packed")
    n = packed.shape[0]
    want_cols = lib.little_t2_kp(k) // 4
    if packed.shape[1] != want_cols:
        raise ValueError(f"packed: expected shape ({n}, {want_cols}), got {packed.shape}")
    tern = np.empty((n, k), dtype=np.int8)
    lib.little_t2_unpack(ptr(packed), n, k, ptr(tern))
    return tern


def t2_gemm(x, packed, ws, k: int, threads: int = 1, deq: bool = False) -> np.ndarray:
    x = _f32c(x, ndim=2, name="x")
    m = x.shape[0]
    if x.shape[1] != k:
        raise ValueError(f"x: expected shape ({m}, {k}), got {x.shape}")
    kp = lib.little_t2_kp(k)
    packed = _check_c(packed, np.uint8, ndim=2, name="packed")
    n = packed.shape[0]
    if packed.shape[1] != kp // 4:
        raise ValueError(f"packed: expected shape ({n}, {kp // 4}), got {packed.shape}")
    ws = _check_c(ws, np.uint16, shape=(n, kp // T2_BLOCK), name="ws")
    y = np.empty((m, n), dtype=np.float32)
    fn = lib.little_t2_gemm_deq if deq else lib.little_t2_gemm
    _check(fn(ptr(x), m, ptr(packed), ptr(ws), n, k, ptr(y), threads), "t2_gemm")
    return y


# ---- moe_grouped -----------------------------------------------------------

def moe_pack(fmt: int, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray,
             pow2_scale: bool = False) -> dict:
    """Pack stacked expert weights. Shapes: gate/up [E,F,H], down [E,H,F]."""
    out = {"fmt": fmt}
    for name, w in (("g", w_gate), ("u", w_up), ("d", w_down)):
        w = _f32c(w, ndim=3, name=name)
        e_count, n, k = w.shape
        if fmt == FMT_F32:
            stride = lib.little_f32_packed_floats(n, k)
            buf = aligned_empty((e_count, stride), np.float32)
            for e in range(e_count):
                lib.little_f32_pack_mt(ptr(w[e]), n, k, ptr(buf[e]), 1)
            out[name] = buf
            out[name + "_s"] = None
        elif fmt == FMT_Q8:
            kp = lib.little_q8_kp(k)
            buf = aligned_empty((e_count, n * kp), np.int8)
            sbuf = aligned_empty((e_count, n * (kp // Q8_BLOCK)), np.uint16)
            for e in range(e_count):
                lib.little_q8_quantize(
                    ptr(w[e]), n, k, int(pow2_scale), ptr(buf[e]), ptr(sbuf[e])
                )
            out[name] = buf
            out[name + "_s"] = sbuf
        else:
            kp = lib.little_t2_kp(k)
            nb = kp // T2_BLOCK
            buf = aligned_empty((e_count, n * (kp // 4)), np.uint8)
            sbuf = aligned_empty((e_count, n * nb), np.uint16)
            tern = np.empty((n, k), dtype=np.int8)
            for e in range(e_count):
                lib.little_t2_quantize(ptr(w[e]), n, k, ptr(tern), ptr(sbuf[e]))
                lib.little_t2_pack(ptr(tern), n, k, ptr(buf[e]))
            out[name] = buf
            out[name + "_s"] = sbuf
    return out


def moe_grouped(packed: dict, x: np.ndarray, idx: np.ndarray,
                gate_w: np.ndarray | None, f: int, threads: int = 1) -> np.ndarray:
    x = _f32c(x, ndim=2, name="x")
    t, h = x.shape
    idx = np.ascontiguousarray(idx, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] != t:
        raise ValueError(f"idx: expected shape ({t}, topk), got {idx.shape}")
    topk = idx.shape[1]
    e = packed["g"].shape[0]
    gw = None if gate_w is None else _check_c(gate_w, np.float32, shape=(t, topk), name="gate_w")
    y = np.empty((t, h), dtype=np.float32)
    rc = lib.little_moe_grouped(
        packed["fmt"], ptr(x), t, h, f, e, topk, ptr(idx), ptr(gw),
        ptr(packed["g"]), ptr(packed["g_s"]), ptr(packed["u"]), ptr(packed["u_s"]),
        ptr(packed["d"]), ptr(packed["d_s"]), ptr(y), threads)
    _check(rc, "moe_grouped")
    return y


def moe_pack_t(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray,
               threads: int = 1) -> dict:
    """Pack the transposes for ``moe_grouped_bwd``. Shapes: gate/up [E,F,H], down [E,H,F].

    ``gt`` and ``ut`` hold Gate^T and Up^T (N=H, K=F). ``dt`` holds Down^T (N=F, K=H).
    """
    out = {"fmt": FMT_F32}
    for name, w in (("gt", w_gate), ("ut", w_up), ("dt", w_down)):
        w = _f32c(w, ndim=3, name=name)
        e_count, k, n = w.shape
        stride = lib.little_f32_packed_floats(n, k)
        buf = aligned_empty((e_count, stride), np.float32)
        for e in range(e_count):
            lib.little_f32_pack_t(ptr(w[e]), k, n, ptr(buf[e]), threads)
        out[name] = buf
    return out


def moe_grouped_save(packed: dict, x: np.ndarray, idx: np.ndarray,
                     gate_w: np.ndarray, f: int, threads: int = 1):
    """f32 forward that keeps the backward state. Returns (y, saved).

    ``saved`` holds g and u [slots,F], yb [slots,H], slot2pos [slots], all in
    expert order. ``gate_w`` is required.
    """
    if packed["fmt"] != FMT_F32:
        raise ValueError("moe_grouped_save needs f32 packs")
    x = _f32c(x, ndim=2, name="x")
    t, h = x.shape
    idx = np.ascontiguousarray(idx, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] != t:
        raise ValueError(f"idx: expected shape ({t}, topk), got {idx.shape}")
    topk = idx.shape[1]
    e = packed["g"].shape[0]
    gw = _check_c(gate_w, np.float32, shape=(t, topk), name="gate_w")
    slots = t * topk
    y = np.empty((t, h), dtype=np.float32)
    saved = {"g": np.empty((slots, f), dtype=np.float32),
             "u": np.empty((slots, f), dtype=np.float32),
             "yb": np.empty((slots, h), dtype=np.float32),
             "slot2pos": np.empty(slots, dtype=np.int32)}
    rc = lib.little_moe_grouped_save(
        ptr(x), t, h, f, e, topk, ptr(idx), ptr(gw),
        ptr(packed["g"]), ptr(packed["u"]), ptr(packed["d"]), ptr(y),
        ptr(saved["g"]), ptr(saved["u"]), ptr(saved["yb"]), ptr(saved["slot2pos"]),
        threads)
    _check(rc, "moe_grouped_save")
    return y, saved


def moe_grouped_bwd(packed_t: dict, x: np.ndarray, idx: np.ndarray,
                    gate_w: np.ndarray, saved: dict, dy: np.ndarray, f: int,
                    threads: int = 1):
    """Returns (dx [T,H], dwg [E,F,H], dwu [E,F,H], dwd [E,H,F], dgate_w [T,topk])."""
    x = _f32c(x, ndim=2, name="x")
    t, h = x.shape
    dy = _check_c(dy, np.float32, shape=(t, h), name="dy")
    idx = np.ascontiguousarray(idx, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] != t:
        raise ValueError(f"idx: expected shape ({t}, topk), got {idx.shape}")
    topk = idx.shape[1]
    e = packed_t["gt"].shape[0]
    gw = _check_c(gate_w, np.float32, shape=(t, topk), name="gate_w")
    slots = t * topk
    slot2pos = _check_c(saved["slot2pos"], np.int32, shape=(slots,), name="saved['slot2pos']")
    sg = _check_c(saved["g"], np.float32, shape=(slots, f), name="saved['g']")
    su = _check_c(saved["u"], np.float32, shape=(slots, f), name="saved['u']")
    syb = _check_c(saved["yb"], np.float32, shape=(slots, h), name="saved['yb']")
    dx = np.empty((t, h), dtype=np.float32)
    dwg = np.empty((e, f, h), dtype=np.float32)
    dwu = np.empty((e, f, h), dtype=np.float32)
    dwd = np.empty((e, h, f), dtype=np.float32)
    dgw = np.empty((t, topk), dtype=np.float32)
    rc = lib.little_moe_grouped_bwd(
        ptr(x), t, h, f, e, topk, ptr(idx), ptr(gw), ptr(slot2pos),
        ptr(sg), ptr(su), ptr(syb),
        ptr(packed_t["gt"]), ptr(packed_t["ut"]), ptr(packed_t["dt"]), ptr(dy),
        ptr(dx), ptr(dwg), ptr(dwu), ptr(dwd), ptr(dgw), threads)
    _check(rc, "moe_grouped_bwd")
    return dx, dwg, dwu, dwd, dgw
