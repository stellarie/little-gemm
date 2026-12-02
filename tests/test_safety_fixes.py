"""Regression tests for P0 correctness and P1 safety fixes in little_gemm."""
from __future__ import annotations

import numpy as np
import pytest

import little_gemm as lg


def test_moe_bwd_rejects_non_stable_slot2pos():
    rng = np.random.default_rng(0)
    t, h, f, e, topk = 4, 16, 16, 2, 1
    x = rng.standard_normal((t, h)).astype(np.float32)
    # All 4 tokens routed to expert 0 -> stable slot2pos is [0, 1, 2, 3].
    idx = np.zeros((t, topk), dtype=np.int32)
    gw = np.ones((t, topk), dtype=np.float32)
    wg = rng.standard_normal((e, f, h)).astype(np.float32)
    wu = rng.standard_normal((e, f, h)).astype(np.float32)
    wd = rng.standard_normal((e, h, f)).astype(np.float32)

    packed = lg.moe_pack(lg.FMT_F32, wg, wu, wd)
    packed_t = lg.moe_pack_t(wg, wu, wd)
    _, saved = lg.moe_grouped_save(packed, x, idx, gw, f)
    dy = rng.standard_normal((t, h)).astype(np.float32)

    # Swap two positions within expert 0: still in-range and bijective, but not stable.
    bad_saved = dict(saved)
    bad_s2p = saved["slot2pos"].copy()
    bad_s2p[0], bad_s2p[1] = bad_s2p[1], bad_s2p[0]
    bad_saved["slot2pos"] = bad_s2p

    with pytest.raises(RuntimeError, match="moe_grouped_bwd failed with code -1"):
        lg.moe_grouped_bwd(packed_t, x, idx, gw, bad_saved, dy, f)


def test_probe_read_gbs_rejects_non_positive():
    assert lg.lib.little_probe_read_gbs(1, -1024, 1) == 0.0
    assert lg.lib.little_probe_read_gbs(1, 0, 1) == 0.0
    assert lg.lib.little_probe_read_gbs(1, 4096, 0) == 0.0
    assert lg.lib.little_probe_read_gbs(1, 4096, -5) == 0.0


def test_python_validation_helpers():
    x = np.zeros((2, 16), dtype=np.float32)
    w = np.zeros((16, 16), dtype=np.float32)
    packed = lg.f32_pack(w)

    with pytest.raises(ValueError, match="expected 2D"):
        lg.f32_pack(np.zeros((16,), dtype=np.float32))
    with pytest.raises(TypeError, match="expected float32"):
        lg.f32_gemm(x, packed.astype(np.float64), 16)
    with pytest.raises(ValueError, match="at least"):
        lg.f32_gemm(x, packed[:-1], 16)

    wq, ws = lg.q8_quantize(w)
    with pytest.raises(ValueError, match="x: expected shape"):
        lg.q8_gemm(x, wq, ws, k=32)
    with pytest.raises(TypeError, match="wq: expected int8"):
        lg.q8_gemm(x, wq.astype(np.int16), ws, k=16)
    with pytest.raises(ValueError, match="ws: expected shape"):
        lg.q8_gemm(x, wq, ws[:, :-1], k=16)


def test_quantize_clamps_fp16_scale_overflow():
    w = np.full((2, 128), 1e8, dtype=np.float32)
    wq, ws = lg.q8_quantize(w)
    assert np.all(np.isfinite(ws.view(np.float16)))
    assert np.all(wq == 127)

    tern, ts = lg.t2_quantize(w)
    assert np.all(np.isfinite(ts.view(np.float16)))
    assert np.all(tern == 1)
