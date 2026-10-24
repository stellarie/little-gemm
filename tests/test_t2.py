import numpy as np
import pytest

import little_gemm as ig
from little_gemm import reference as ref
from conftest import assert_close

SHAPES = [
    (1, 8, 128), (1, 37, 70), (1, 256, 256), (1, 1366, 256), (1, 256, 683),
    (2, 5, 33), (3, 17, 64), (4, 4, 130), (5, 41, 129), (16, 256, 683),
    (64, 33, 256), (65, 31, 100), (130, 100, 384), (512, 256, 683),
]
ONE_FP16 = np.float16(1.0).view(np.uint16)


@pytest.mark.parametrize("k", [1, 31, 32, 127, 128, 129, 256, 683, 1000])
def test_pack_unpack_roundtrip_c_and_numpy(rng, k):
    n = 7
    tern = rng.integers(-1, 2, size=(n, k)).astype(np.int8)
    packed_c = ig.t2_pack(tern)
    packed_np = ref.t2_pack_ref(tern)
    assert packed_c.shape == (n, ig.round_up(k, 128) // 4)
    np.testing.assert_array_equal(packed_c, packed_np)  # same byte layout
    np.testing.assert_array_equal(ig.t2_unpack(packed_c, k), tern)  # C pack, C unpack
    np.testing.assert_array_equal(ref.t2_unpack_ref(packed_c, k), tern)  # C pack, numpy unpack
    np.testing.assert_array_equal(ig.t2_unpack(packed_np, k), tern)  # numpy pack, C unpack
    # padding decodes to zero
    kp = ig.round_up(k, 128)
    full = ref.t2_unpack_ref(packed_c, kp)
    assert not full[:, k:].any()


def test_pack_bit_layout_is_documented_layout():
    # value j + 32*s of a block sits in byte j at bit offset 2*s, code = value + 1
    tern = np.zeros((1, 128), dtype=np.int8)
    tern[0, 5] = 1  # byte 5, shift 0 -> code 2
    tern[0, 32 + 5] = -1  # byte 5, shift 2 -> code 0
    tern[0, 96 + 7] = 1  # byte 7, shift 6 -> code 2
    packed = ig.t2_pack(tern)[0]
    expected = np.full(32, 0b01010101, dtype=np.uint8)
    expected[5] = (2 << 0) | (0 << 2) | (1 << 4) | (1 << 6)
    expected[7] = (1 << 0) | (1 << 2) | (1 << 4) | (2 << 6)
    np.testing.assert_array_equal(packed, expected)


def test_quantizer_matches_numpy_exactly(rng):
    for n, k in [(1, 1), (3, 100), (4, 128), (5, 129), (7, 683), (16, 256)]:
        w = rng.standard_normal((n, k), dtype=np.float32)
        w[0] *= 1e-4
        if k >= 128:
            w[1, :128] = 0.0
        tern, ws = ig.t2_quantize(w)
        rt, rs = ref.t2_quantize_ref(w)
        np.testing.assert_array_equal(tern, rt)
        np.testing.assert_array_equal(ws, rs)
        assert set(np.unique(tern)).issubset({-1, 0, 1})


@pytest.mark.parametrize("m,n,k", SHAPES)
@pytest.mark.parametrize("threads", [1, 3])
def test_gemm_matches_quantization_aware_reference(rng, m, n, k, threads):
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    tern, ws = ig.t2_quantize(w)
    y = ig.t2_gemm(x, ig.t2_pack(tern), ws, k, threads)
    assert_close(y, ref.t2_gemm_ref(x, tern, ws), rtol=1e-4, atol_frac=1e-4)


def test_extreme_codes_do_not_saturate():
    for k in (128, 683, 4096):
        for m in (1, 5):
            n = 6
            for wval in (-1, 1):
                tern = np.full((n, k), wval, dtype=np.int8)
                ws = np.full((n, ig.round_up(k, 128) // 128), ONE_FP16, dtype=np.uint16)
                for xval in (-3.0, 3.0):
                    x = np.full((m, k), xval, dtype=np.float32)  # xq = +-127
                    y = ig.t2_gemm(x, ig.t2_pack(tern), ws, k, 1)
                    expected = wval * np.sign(xval) * k * 127.0 * (3.0 / 127.0)
                    np.testing.assert_allclose(y, expected, rtol=1e-6)


@pytest.mark.parametrize("m", [1, 3, 8])
def test_exact_integer_products(rng, m):
    n, k = 40, 683
    for probs in ([1, 1, 1], [1, 0, 0], [0, 0, 1], [1, 2, 1]):
        p = np.array(probs, dtype=np.float64)
        p /= p.sum()
        tern = rng.choice([-1, 0, 1], size=(n, k), p=p).astype(np.int8)
        ws = np.full((n, ig.round_up(k, 128) // 128), ONE_FP16, dtype=np.uint16)
        x = rng.choice([-127, 127, 3, -5], size=(m, k)).astype(np.float32)
        x[:, 0] = 127.0
        y = ig.t2_gemm(x, ig.t2_pack(tern), ws, k, 1)
        truth = x.astype(np.int64) @ tern.astype(np.int64).T
        np.testing.assert_array_equal(y, truth.astype(np.float32))


def test_zero_weights_and_zero_input(rng):
    n, k = 9, 200
    tern, ws = ig.t2_quantize(np.zeros((n, k), dtype=np.float32))
    assert not tern.any() and not ws.any()
    x = rng.standard_normal((2, k), dtype=np.float32)
    assert not ig.t2_gemm(x, ig.t2_pack(tern), ws, k).any()
    tern, ws = ig.t2_quantize(rng.standard_normal((n, k), dtype=np.float32))
    assert not ig.t2_gemm(np.zeros((2, k), dtype=np.float32), ig.t2_pack(tern), ws, k).any()


@pytest.mark.parametrize("m", [1, 2, 4, 33, 70])
def test_thread_count_does_not_change_bits(rng, m):
    n, k = 301, 257
    x = rng.standard_normal((m, k), dtype=np.float32)
    tern, ws = ig.t2_quantize(rng.standard_normal((n, k), dtype=np.float32))
    packed = ig.t2_pack(tern)
    base = ig.t2_gemm(x, packed, ws, k, 1)
    for t in (2, 4, 7, 16):
        np.testing.assert_array_equal(ig.t2_gemm(x, packed, ws, k, t), base)


def test_gemv_equals_row_of_gemm(rng):
    n, k = 100, 300
    x = rng.standard_normal((9, k), dtype=np.float32)
    tern, ws = ig.t2_quantize(rng.standard_normal((n, k), dtype=np.float32))
    packed = ig.t2_pack(tern)
    full = ig.t2_gemm(x, packed, ws, k, 1)
    for r in (0, 4, 8):
        np.testing.assert_array_equal(ig.t2_gemm(x[r:r + 1], packed, ws, k, 1), full[r:r + 1])


@pytest.mark.parametrize("m,n,k", [(16, 100, 256), (64, 250, 683), (512, 256, 384)])
def test_dequant_path_matches_fp32_on_dequantized_weights(rng, m, n, k):
    x = rng.standard_normal((m, k), dtype=np.float32)
    tern, ws = ig.t2_quantize(rng.standard_normal((n, k), dtype=np.float32))
    wd = ref.t2_dequant_ref(tern, ws)
    packed = ig.t2_pack(tern)
    for t in (1, 3):
        assert_close(ig.t2_gemm(x, packed, ws, k, t, deq=True), ref.matmul_ref(x, wd))
