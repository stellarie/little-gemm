import numpy as np
import pytest

import little_gemm as ig
from little_gemm import reference as ref
from conftest import assert_close

SHAPES = [
    (1, 8, 32), (1, 37, 70), (1, 256, 256), (1, 1366, 256), (1, 256, 683),
    (2, 5, 33), (3, 17, 64), (4, 4, 100), (5, 41, 129), (16, 256, 683),
    (64, 33, 256), (65, 31, 100), (130, 100, 384), (512, 256, 683),
]
ONE_FP16 = np.float16(1.0).view(np.uint16)


def test_weight_quantizer_matches_numpy_exactly(rng):
    for n, k in [(1, 1), (3, 31), (4, 32), (5, 33), (7, 683), (16, 256)]:
        w = rng.standard_normal((n, k), dtype=np.float32)
        w[0, :] *= 1e-3  # small block scale
        if k > 40:
            w[1, 5] = 50.0  # outlier
            w[2, :32] = 0.0  # all-zero block
        for pow2 in (False, True):
            wq, ws = ig.q8_quantize(w, pow2)
            rq, rs = ref.q8_quantize_ref(w, pow2)
            np.testing.assert_array_equal(wq, rq)
            np.testing.assert_array_equal(ws, rs)
            assert wq.min() >= -127 and wq.max() <= 127


def test_pow2_scales_are_powers_of_two_and_do_not_clip(rng):
    w = rng.standard_normal((8, 256), dtype=np.float32)
    wq, ws = ig.q8_quantize(w, pow2_scale=True)
    d = ws.view(np.float16).astype(np.float32)
    mant, _ = np.frexp(d)
    assert np.all(mant == 0.5)
    blocks = np.abs(w).reshape(8, 8, 32).max(axis=2)
    assert np.all(blocks / d <= 127.0 + 1e-3)


def test_activation_quantizer_matches_numpy_exactly(rng):
    for m, k in [(1, 1), (1, 31), (2, 32), (3, 100), (5, 683), (40, 129)]:
        x = rng.standard_normal((m, k), dtype=np.float32) * 3
        x[0] = 0.0
        xq, xs, bs = ig.act_quantize(x)
        rq, rs, rb = ref.act_quantize_ref(x)
        np.testing.assert_array_equal(xq, rq)
        np.testing.assert_array_equal(xs, rs)
        np.testing.assert_array_equal(bs, rb)
        assert xq.min() >= -127
        assert xq.shape[1] % 128 == 0


@pytest.mark.parametrize("m,n,k", SHAPES)
@pytest.mark.parametrize("threads", [1, 3])
def test_gemm_matches_quantization_aware_reference(rng, m, n, k, threads):
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(w)
    y = ig.q8_gemm(x, wq, ws, k, threads)
    assert_close(y, ref.q8_gemm_ref(x, wq, ws), rtol=1e-4, atol_frac=1e-4)


@pytest.mark.parametrize("m,n,k", [(1, 256, 256), (16, 256, 683), (64, 100, 384)])
def test_gemm_error_against_fp32_is_small(rng, m, n, k):
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(w)
    y = ig.q8_gemm(x, wq, ws, k, 1)
    truth = ref.matmul_ref(x, w)
    rel = np.linalg.norm(y - truth) / np.linalg.norm(truth)
    assert rel < 0.02, rel


@pytest.mark.parametrize("wval,xval", [(-127, -3.0), (127, 3.0), (-127, 3.0), (127, -3.0)])
def test_no_saturation_at_extreme_values(wval, xval):
    # |w| = |x| = 127 everywhere: every product is +-16129 and every int16 pair
    # sum is +-32258. The offset trick saturates for (+127,+127). Reading signed
    # bytes as unsigned breaks (-127,-127). The sign trick must be exact for all.
    for k in (32, 100, 683, 4096):
        for m in (1, 5):
            n = 6
            kp = ig.round_up(k, 32)
            wq = np.full((n, kp), wval, dtype=np.int8)
            wq[:, k:] = 0
            ws = np.full((n, kp // 32), ONE_FP16, dtype=np.uint16)
            x = np.full((m, k), xval, dtype=np.float32)  # quantizes to +-127, scale 3/127
            y = ig.q8_gemm(x, wq, ws, k, 1)
            expected = np.sign(wval) * np.sign(xval) * k * 127.0 * 127.0 * (3.0 / 127.0)
            np.testing.assert_allclose(y, expected, rtol=1e-6)


@pytest.mark.parametrize("m", [1, 3, 8])
def test_exact_integer_products_all_sign_patterns(rng, m):
    # Integer data with scale 1 on both sides gives an exactly representable
    # result, so the kernel must equal the int64 dot product bit for bit.
    n, k = 40, 683
    kp = ig.round_up(k, 32)
    for choice in ([-127, 127], [-127, -127, 127], [127], [-127], [-127, 0, 127, -1, 1]):
        wq = np.zeros((n, kp), dtype=np.int8)
        wq[:, :k] = rng.choice(choice, size=(n, k)).astype(np.int8)
        ws = np.full((n, kp // 32), ONE_FP16, dtype=np.uint16)
        x = rng.choice(choice, size=(m, k)).astype(np.float32)
        x[:, 0] = 127.0  # amax = 127 so xs = 1 and xq == x
        y = ig.q8_gemm(x, wq, ws, k, 1)
        truth = x.astype(np.int64) @ wq[:, :k].astype(np.int64).T
        np.testing.assert_array_equal(y, truth.astype(np.float32))


def test_zero_input_and_zero_weights(rng):
    n, k = 10, 100
    wq, ws = ig.q8_quantize(np.zeros((n, k), dtype=np.float32))
    assert not wq.any() and not ws.any()
    x = rng.standard_normal((3, k), dtype=np.float32)
    assert not ig.q8_gemm(x, wq, ws, k).any()
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    assert not ig.q8_gemm(np.zeros((3, k), dtype=np.float32), wq, ws, k).any()


@pytest.mark.parametrize("m", [1, 2, 4, 33, 70])
def test_thread_count_does_not_change_bits(rng, m):
    n, k = 301, 257
    x = rng.standard_normal((m, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    base = ig.q8_gemm(x, wq, ws, k, 1)
    for t in (2, 4, 7, 16):
        np.testing.assert_array_equal(ig.q8_gemm(x, wq, ws, k, t), base)


def test_gemv_equals_row_of_gemm(rng):
    n, k = 100, 300
    x = rng.standard_normal((9, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    full = ig.q8_gemm(x, wq, ws, k, 1)
    for r in (0, 4, 8):
        np.testing.assert_array_equal(ig.q8_gemm(x[r:r + 1], wq, ws, k, 1), full[r:r + 1])


@pytest.mark.parametrize("m,n,k", [(16, 100, 256), (64, 250, 683), (512, 256, 384)])
def test_dequant_path_matches_fp32_on_dequantized_weights(rng, m, n, k):
    x = rng.standard_normal((m, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    wd = ref.q8_dequant_ref(wq, ws)[:, :k]
    for t in (1, 3):
        assert_close(ig.q8_gemm(x, wq, ws, k, t, deq=True), ref.matmul_ref(x, wd))


def test_prequantized_entry_point_matches(rng):
    n, k, m = 64, 200, 6
    x = rng.standard_normal((m, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    xq, xs, _ = ig.act_quantize(x)
    y = np.empty((m, n), dtype=np.float32)
    rc = ig.lib.little_q8_gemm_q(ig.ptr(xq), ig.ptr(xs), m, ig.ptr(wq), ig.ptr(ws), n, k, ig.ptr(y), 2)
    assert rc == 0
    np.testing.assert_array_equal(y, ig.q8_gemm(x, wq, ws, k, 2))


# ---- per-128-block activation scales ---------------------------------------

def test_act_quantize_blk_matches_numpy_exactly(rng):
    for m, k in [(1, 1), (1, 31), (2, 128), (3, 129), (5, 683), (40, 1024)]:
        x = rng.standard_normal((m, k), dtype=np.float32) * 3
        x[0] = 0.0  # a row of zeros
        if k > 128 and m > 1:
            x[1, :128] = 0.0  # a zero block inside a nonzero row
        if k > 128 and m > 2:
            x[2, 128:] *= 1e-3  # scales differ between blocks
        xq, xs = ig.act_quantize_blk(x)
        rq, rs = ref.act_quantize_blk_ref(x)
        np.testing.assert_array_equal(xq, rq)
        np.testing.assert_array_equal(xs, rs)
        assert xq.shape == (m, ig.lib.little_act_kp(k))
        assert xs.shape == (m, xq.shape[1] // 128)
        assert xq.min() >= -127
        assert not xq[:, k:].any()
        assert not xs[0].any()


def test_act_quantize_blk_threads_do_not_change_bits(rng):
    x = rng.standard_normal((70, 300), dtype=np.float32)
    base = ig.act_quantize_blk(x, 1)
    for t in (2, 5):
        for a, b in zip(ig.act_quantize_blk(x, t), base):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("m,n,k", SHAPES)
@pytest.mark.parametrize("threads", [1, 3])
def test_gemm_blk_matches_quantization_aware_reference(rng, m, n, k, threads):
    x = rng.standard_normal((m, k), dtype=np.float32)
    x[:, k // 2] *= 40  # an outlier, so block scales differ
    w = rng.standard_normal((n, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(w)
    y = ig.q8_gemm(x, wq, ws, k, threads, act="blk")
    assert_close(y, ref.q8_gemm_qb_ref(x, wq, ws), rtol=1e-4, atol_frac=1e-4)


def test_blk_act_selector_defaults_to_row_and_rejects_unknown(rng):
    n, k = 20, 300
    x = rng.standard_normal((3, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    row = ig.q8_gemm(x, wq, ws, k)
    np.testing.assert_array_equal(ig.q8_gemm(x, wq, ws, k, act="row"), row)
    assert not np.array_equal(ig.q8_gemm(x, wq, ws, k, act="blk"), row)
    deq = ig.q8_gemm(x, wq, ws, k, deq=True)
    np.testing.assert_array_equal(ig.q8_gemm(x, wq, ws, k, deq=True, act="blk"), deq)
    with pytest.raises(ValueError):
        ig.q8_gemm(x, wq, ws, k, act="block")


@pytest.mark.parametrize("wval,xval", [(-127, -3.0), (127, 3.0), (-127, 3.0), (127, -3.0)])
def test_blk_no_saturation_at_extreme_values(wval, xval):
    for k in (32, 100, 683, 4096):
        for m in (1, 5):
            n = 6
            kp = ig.round_up(k, 32)
            wq = np.full((n, kp), wval, dtype=np.int8)
            wq[:, k:] = 0
            ws = np.full((n, kp // 32), ONE_FP16, dtype=np.uint16)
            x = np.full((m, k), xval, dtype=np.float32)
            y = ig.q8_gemm(x, wq, ws, k, 1, act="blk")
            expected = np.sign(wval) * np.sign(xval) * k * 127.0 * 127.0 * (3.0 / 127.0)
            np.testing.assert_allclose(y, expected, rtol=1e-6)


@pytest.mark.parametrize("m", [1, 7, 64])
def test_blk_thread_count_does_not_change_bits(rng, m):
    n, k = 301, 257
    x = rng.standard_normal((m, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    base = ig.q8_gemm(x, wq, ws, k, 1, act="blk")
    for t in (2, 4, 7, 16):
        np.testing.assert_array_equal(ig.q8_gemm(x, wq, ws, k, t, act="blk"), base)


@pytest.mark.parametrize("k", [100, 300, 683])
def test_blk_gemv_equals_row_of_gemm(rng, k):
    n = 100
    x = rng.standard_normal((8, k), dtype=np.float32)
    x[:, k // 3] *= 25
    wq, ws = ig.q8_quantize(rng.standard_normal((n, k), dtype=np.float32))
    full = ig.q8_gemm(x, wq, ws, k, 1, act="blk")
    for r in range(8):
        np.testing.assert_array_equal(ig.q8_gemm(x[r:r + 1], wq, ws, k, 1, act="blk"),
                                      full[r:r + 1])


def test_blk_beats_row_on_outlier_row():
    rng = np.random.default_rng(0)
    k, n = 1024, 256
    x = rng.standard_normal((1, k), dtype=np.float32)
    x[0, 500] = 100.0
    w = rng.standard_normal((n, k), dtype=np.float32)
    wq, ws = ig.q8_quantize(w)
    truth = x.astype(np.float64) @ ref.q8_dequant_ref(wq, ws).astype(np.float64)[:, :k].T
    err_row = np.linalg.norm(ig.q8_gemm(x, wq, ws, k, 1, act="row") - truth)
    err_blk = np.linalg.norm(ig.q8_gemm(x, wq, ws, k, 1, act="blk") - truth)
    assert err_blk <= 0.5 * err_row, (err_blk, err_row)
