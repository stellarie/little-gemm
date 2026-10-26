"""Guards for the baseline benchmark: the shapes match the trained model,
and every baseline row computes the same product as little-gemm."""
import collections
import io
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

GEMM = Path(__file__).resolve().parents[1]
RUN_F = GEMM.parent / "train" / "runs" / "wikien" / "F" / "model.pt"
sys.path.insert(0, str(GEMM / "bench"))

import cases as C  # noqa: E402
import little_gemm as ig  # noqa: E402


class _MetaUnpickler(pickle.Unpickler):
    """Reads a torch checkpoint's pickle without torch and without tensor data.

    Every tensor becomes its shape. Any other global is refused.
    """

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda _storage, _offset, size, *_rest: tuple(size)
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"refused global {module}.{name}")

    def persistent_load(self, pid):
        return pid


def _run_f_meta():
    with zipfile.ZipFile(RUN_F) as z:
        name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        ckpt = _MetaUnpickler(io.BytesIO(z.read(name))).load()
    return ckpt["config"], ckpt["state_dict"]


def _littlest(suffix=""):
    return {d.name: d for d in C.DENSE if d.model == "littlest" and d.name.endswith(suffix)}


@pytest.mark.skipif(not RUN_F.exists(), reason=f"{RUN_F} is absent")
def test_littlest_cases_match_run_f_shapes():
    """Catches stale shapes: the numbers would describe a model that does not train."""
    cfg, weights = _run_f_meta()
    h, heads, kv = cfg["hidden"], cfg["n_heads"], cfg["n_kv_heads"]
    head_dim = h // heads
    expected = {
        "littlest.qkv": ((heads + 2 * kv) * head_dim, h),
        "littlest.attn_out": (h, heads * head_dim),
        "littlest.gate_up": (2 * cfg["ffn"], h),
        "littlest.down": (h, cfg["ffn"]),
        "littlest.lm_head": (cfg["vocab_size"], h),
    }
    fwd = {name: (d.n, d.k) for name, d in _littlest().items() if name.count(".") == 1}
    assert fwd == expected
    assert C.LAYERS["littlest"] == cfg["n_layers"]

    # The derivation above must agree with the tensors the checkpoint holds.
    held = {
        "littlest.qkv": weights["blocks.0.attn.qkv.weight"],
        "littlest.attn_out": weights["blocks.0.attn.out.weight"],
        "littlest.gate_up": weights["blocks.0.mlp.gate_up.weight"],
        "littlest.down": weights["blocks.0.mlp.down.weight"],
        "littlest.lm_head": weights["embed.weight"],
    }
    assert {name: tuple(shape) for name, shape in held.items()} == expected

    for name, (n, k) in expected.items():
        dx, dw = _littlest(".bwd_dx")[f"{name}.bwd_dx"], _littlest(".bwd_dw")[f"{name}.bwd_dw"]
        assert (dx.n, dx.k, C.ms_of(dx)) == (k, n, (C.M_TRAIN,))
        assert (dw.n, dw.k, C.ms_of(dw)) == (k, C.M_TRAIN, (n,))
        assert C.ms_of(_littlest()[name]) == C.M_LIST + (C.M_TRAIN,)


def test_other_models_keep_their_token_counts():
    for d in C.DENSE:
        if d.model != "littlest":
            assert C.ms_of(d) == C.M_LIST, d.name


def _rel_rms(y, ref):
    y = np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean((y - ref) ** 2) / np.mean(ref**2)))


def _row_output(kernel, x, w, m, n, k):
    """Output of the call that the benchmark times for this kernel."""
    y = ig.aligned_empty((m, n), np.float32)
    if kernel == "f32":
        import shapes
        packed = ig.f32_pack(w)  # the call holds only the address
        shapes.dense_call("f32", (packed,), x, y, m, n, k, 1)()
    elif kernel == "openblas_f32":
        pytest.importorskip("threadpoolctl")
        import openblas_rows
        openblas_rows.dense_call(x, w, y)()
    else:
        torch = pytest.importorskip("torch")
        import torch_rows
        ty = torch.from_numpy(y)
        torch_rows.dense_call(torch.from_numpy(x), torch.from_numpy(w), ty)()
    return y


@pytest.mark.parametrize("kernel", ["f32", "openblas_f32", "torch_f32"])
def test_baseline_rows_compute_the_same_product(kernel):
    """Catches a baseline that times another product, such as a missing transpose."""
    rng = np.random.default_rng(C.SEED)
    for d in C.DENSE:
        if d.model != "littlest":
            continue
        m = 16
        x = ig.aligned_empty((m, d.k), np.float32)
        x[...] = rng.standard_normal((m, d.k), dtype=np.float32)
        w = (rng.standard_normal((d.n, d.k), dtype=np.float32) / np.sqrt(d.k)).astype(np.float32)
        ref = x.astype(np.float64) @ w.astype(np.float64).T
        err = _rel_rms(_row_output(kernel, x, w, m, d.n, d.k), ref)
        assert err < 1e-5, f"{kernel} {d.name}: relative RMS error {err:.2e}"


@pytest.mark.skipif(not os.environ.get("GEMM_BENCH_JSON"), reason="GEMM_BENCH_JSON is not set")
def test_quick_run_writes_all_kernels():
    """Catches a smoke run that dropped a kernel or left holes in a baseline."""
    path = Path(os.environ["GEMM_BENCH_JSON"])
    if not path.exists():
        pytest.skip(f"{path} is absent")
    rows = json.loads(path.read_text())["rows"]
    cells = collections.defaultdict(set)
    for r in rows:
        assert r["wall_us"] > 0, r
        cells[r["kernel"]].add((r["shape"], r["m"], r["regime"], r["threads"]))
    for kernel in ("f32", "torch_f32", "openblas_f32"):
        assert cells[kernel], f"no rows for {kernel}"
    assert cells["torch_f32"] == cells["f32"]
    assert cells["openblas_f32"] == cells["f32"]
