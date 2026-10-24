import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import little_gemm as ig
from little_gemm import reference as ref
from conftest import assert_close

FMTS = [ig.FMT_F32, ig.FMT_Q8, ig.FMT_T2]


def make_weights(rng, e, f, h, scale=0.2):
    wg = (rng.standard_normal((e, f, h)) * scale).astype(np.float32)
    wu = (rng.standard_normal((e, f, h)) * scale).astype(np.float32)
    wd = (rng.standard_normal((e, h, f)) * scale).astype(np.float32)
    return wg, wu, wd


def dequant_all(fmt, wg, wu, wd):
    """Weights as the kernel sees them: dequantized for q8 and t2."""
    if fmt == ig.FMT_F32:
        return wg, wu, wd
    out = []
    for w in (wg, wu, wd):
        mats = []
        for e in range(w.shape[0]):
            if fmt == ig.FMT_Q8:
                q, s = ref.q8_quantize_ref(w[e])
                mats.append(ref.q8_dequant_ref(q, s)[:, : w.shape[2]])
            else:
                t, s = ref.t2_quantize_ref(w[e])
                mats.append(ref.t2_dequant_ref(t, s))
        out.append(np.stack(mats))
    return tuple(out)


def quant_aware_moe_ref(fmt, x, idx, gate_w, wg, wu, wd):
    """Reference that also quantizes the activations the way the kernel does."""
    if fmt == ig.FMT_F32:
        return ref.moe_ref(x, idx, gate_w, wg, wu, wd)
    t, h = x.shape
    topk = idx.shape[1]
    y = np.zeros((t, h), dtype=np.float64)
    for ti in range(t):
        xq, xs, _ = ref.act_quantize_ref(x[ti:ti + 1])
        xd = xq[0, :h].astype(np.float64) * float(xs[0])
        for j in range(topk):
            e = idx[ti, j]
            g = wg[e].astype(np.float64) @ xd
            u = wu[e].astype(np.float64) @ xd
            hid = (ref.silu(g) * u).astype(np.float32)
            hq, hs, _ = ref.act_quantize_ref(hid[None, :])
            hd = hq[0, :hid.size].astype(np.float64) * float(hs[0])
            w = 1.0 if gate_w is None else float(gate_w[ti, j])
            y[ti] += w * (wd[e].astype(np.float64) @ hd)
    return y


def route(rng, t, e, topk, skip=()):
    allowed = [i for i in range(e) if i not in skip]
    idx = np.stack([rng.choice(allowed, size=topk, replace=False) for _ in range(t)]).astype(np.int32)
    gw = rng.random((t, topk), dtype=np.float32)
    gw /= gw.sum(axis=1, keepdims=True)
    return idx, gw


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("t", [1, 2, 17, 100, 150])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("f,h", [(256, 384), (40, 70), (683, 256)])
def test_matches_reference(rng, fmt, t, threads, f, h):
    e, topk = 8, 2
    wg, wu, wd = make_weights(rng, e, f, h)
    idx, gw = route(rng, t, e, topk, skip=(3, 6))  # experts 3 and 6 get no tokens
    x = rng.standard_normal((t, h), dtype=np.float32)
    packed = ig.moe_pack(fmt, wg, wu, wd)
    y = ig.moe_grouped(packed, x, idx, gw, f, threads)
    seen = dequant_all(fmt, wg, wu, wd)
    want = quant_aware_moe_ref(fmt, x, idx, gw, *seen)
    if fmt == ig.FMT_F32:
        assert_close(y, want, rtol=1e-4, atol_frac=1e-4)
    else:
        # One int8 step in the re-quantized hidden row moves a few outputs.
        assert_close(y, want, rtol=5e-3, atol_frac=5e-3)


@pytest.mark.parametrize("fmt", FMTS)
def test_quantized_formats_stay_near_fp32_truth(rng, fmt):
    if fmt == ig.FMT_T2:
        pytest.skip("ternary of random Gaussian weights has no accuracy claim")
    e, topk, t, f, h = 8, 2, 40, 256, 384
    wg, wu, wd = make_weights(rng, e, f, h)
    idx, gw = route(rng, t, e, topk)
    x = rng.standard_normal((t, h), dtype=np.float32)
    y = ig.moe_grouped(ig.moe_pack(fmt, wg, wu, wd), x, idx, gw, f, 1)
    truth = ref.moe_ref(x, idx, gw, wg, wu, wd)
    rel = np.linalg.norm(y - truth) / np.linalg.norm(truth)
    assert rel < (1e-5 if fmt == ig.FMT_F32 else 0.03), rel


@pytest.mark.parametrize("fmt", FMTS)
def test_gate_weights_default_to_one(rng, fmt):
    e, topk, t, f, h = 4, 2, 5, 64, 96
    wg, wu, wd = make_weights(rng, e, f, h)
    idx, _ = route(rng, t, e, topk)
    x = rng.standard_normal((t, h), dtype=np.float32)
    packed = ig.moe_pack(fmt, wg, wu, wd)
    ones = np.ones((t, topk), dtype=np.float32)
    np.testing.assert_array_equal(ig.moe_grouped(packed, x, idx, None, f),
                                  ig.moe_grouped(packed, x, idx, ones, f))


@pytest.mark.parametrize("fmt", FMTS)
def test_dense_ffn_is_single_expert_moe(rng, fmt):
    t, f, h = 9, 683, 256
    wg, wu, wd = make_weights(rng, 1, f, h)
    x = rng.standard_normal((t, h), dtype=np.float32)
    idx = np.zeros((t, 1), dtype=np.int32)
    y = ig.moe_grouped(ig.moe_pack(fmt, wg, wu, wd), x, idx, None, f)
    seen = dequant_all(fmt, wg, wu, wd)
    want = quant_aware_moe_ref(fmt, x, idx, None, *seen)
    assert_close(y, want, rtol=5e-3 if fmt else 1e-4, atol_frac=5e-3 if fmt else 1e-4)


@pytest.mark.parametrize("fmt", FMTS)
def test_thread_count_does_not_change_bits(rng, fmt):
    e, topk, f, h = 8, 2, 256, 384
    wg, wu, wd = make_weights(rng, e, f, h)
    packed = ig.moe_pack(fmt, wg, wu, wd)
    for t in (1, 3, 70):
        idx, gw = route(rng, t, e, topk)
        x = rng.standard_normal((t, h), dtype=np.float32)
        base = ig.moe_grouped(packed, x, idx, gw, f, 1)
        for th in (2, 5, 16):
            np.testing.assert_array_equal(ig.moe_grouped(packed, x, idx, gw, f, th), base)


@pytest.mark.parametrize("fmt", FMTS)
def test_batch_one_ignores_unselected_experts(rng, fmt):
    # NaN in every unselected expert must not reach the output.
    e, topk, f, h = 8, 2, 128, 96
    wg, wu, wd = make_weights(rng, e, f, h)
    packed = ig.moe_pack(fmt, wg, wu, wd)
    idx = np.array([[2, 5]], dtype=np.int32)
    x = rng.standard_normal((1, h), dtype=np.float32)
    clean = ig.moe_grouped(packed, x, idx, None, f)
    for key in ("g", "u", "d"):
        for e_idx in range(e):
            if e_idx in (2, 5):
                continue
            if fmt == ig.FMT_F32:
                packed[key][e_idx] = np.nan
            else:
                packed[key + "_s"][e_idx] = 0x7E00  # fp16 NaN
    np.testing.assert_array_equal(ig.moe_grouped(packed, x, idx, None, f), clean)


@pytest.mark.skipif(sys.platform != "win32", reason="uses VirtualProtect")
@pytest.mark.parametrize("fmt", FMTS)
def test_batch_one_never_touches_unselected_expert_memory(fmt):
    # Unselected experts sit on PAGE_NOACCESS pages. A read would crash the
    # child process, so the check runs in a subprocess.
    script = Path(__file__).with_name("_moe_noaccess.py")
    r = subprocess.run([sys.executable, str(script), str(fmt)], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_invalid_arguments(rng):
    e, f, h = 4, 32, 32
    wg, wu, wd = make_weights(rng, e, f, h)
    packed = ig.moe_pack(ig.FMT_F32, wg, wu, wd)
    x = rng.standard_normal((2, h), dtype=np.float32)
    with pytest.raises(RuntimeError):
        ig.moe_grouped(packed, x, np.array([[0, 4], [1, 2]], dtype=np.int32), None, f)  # expert 4
    with pytest.raises(RuntimeError):
        ig.moe_grouped(packed, x, np.array([[-1, 0], [1, 2]], dtype=np.int32), None, f)


def test_matrix_bytes_match_python_layouts(rng):
    n, k = 100, 683
    w = rng.standard_normal((n, k), dtype=np.float32)
    assert ig.lib.little_matrix_bytes(ig.FMT_F32, n, k) == ig.f32_pack(w).nbytes
    q, s = ig.q8_quantize(w)
    assert ig.lib.little_matrix_bytes(ig.FMT_Q8, n, k) == q.nbytes
    assert ig.lib.little_scale_bytes(ig.FMT_Q8, n, k) == s.nbytes
    t, ts = ig.t2_quantize(w)
    assert ig.lib.little_matrix_bytes(ig.FMT_T2, n, k) == ig.t2_pack(t).nbytes
    assert ig.lib.little_scale_bytes(ig.FMT_T2, n, k) == ts.nbytes
