import numpy as np
import pytest

import little_gemm as ig
from little_gemm import reference as ref
from conftest import assert_close

SHAPES = [
    (1, 16, 8), (1, 37, 70), (1, 1, 1), (2, 5, 33), (3, 17, 64), (5, 40, 100),
    (6, 16, 256), (7, 50, 19), (13, 100, 300), (96, 48, 257), (97, 33, 40),
    (100, 683, 256), (5, 256, 683), (1, 8192, 256), (16, 1366, 256),
    # K above one 1024-wide chunk exercises the accumulate-into-C path
    (7, 33, 1025), (97, 40, 2100), (1, 20, 3000),
]


def test_pack_matches_numpy_and_roundtrips(rng):
    for n, k in [(1, 1), (15, 7), (16, 16), (17, 33), (683, 256), (256, 683)]:
        w = rng.standard_normal((n, k), dtype=np.float32)
        packed = ig.f32_pack(w)
        assert packed.size == ig.lib.little_f32_packed_floats(n, k)
        np.testing.assert_array_equal(packed, ref.f32_pack_ref(w))
        np.testing.assert_array_equal(ig.f32_unpack(packed, n, k), w)
        np.testing.assert_array_equal(ref.f32_unpack_ref(packed, n, k), w)


PACK_SHAPES = [(1, 1), (7, 3), (8, 8), (15, 9), (16, 16), (17, 33), (40, 65),
               (683, 256), (256, 683), (2044, 37)]


@pytest.mark.parametrize("threads", [1, 4])
def test_pack_variants_match_the_reference_layout(rng, threads):
    """Catches a wrong lane or a dropped tail in the 8x8 transpose and the slice copy."""
    for n, k in PACK_SHAPES:
        w = rng.standard_normal((n, k), dtype=np.float32)
        np.testing.assert_array_equal(ig.f32_pack(w, threads), ref.f32_pack_ref(w))
        np.testing.assert_array_equal(
            ig.f32_pack_t(w, threads), ref.f32_pack_ref(np.ascontiguousarray(w.T)))


@pytest.mark.parametrize("threads", [1, 4])
def test_transpose_matches_numpy(rng, threads):
    for r, c in PACK_SHAPES + [(9, 1), (1, 9), (64, 64)]:
        a = rng.standard_normal((r, c), dtype=np.float32)
        out = ig.f32_transpose(a, threads)
        assert out.flags.c_contiguous and out.shape == (c, r)
        np.testing.assert_array_equal(out, a.T)


def test_backward_operands_give_the_linear_gradients(rng):
    """dX and dW built from pack_t and transpose match numpy, the training use."""
    m, n, k = 150, 70, 41
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    dy = rng.standard_normal((m, n), dtype=np.float32)
    dx = ig.f32_gemm(dy, ig.f32_pack_t(w), k, 2)
    dw = ig.f32_gemm(ig.f32_transpose(dy, 2), ig.f32_pack_t(x), k, 2)
    assert_close(dx, dy @ w, rtol=2e-4, atol_frac=2e-4)
    assert_close(dw, dy.T @ x, rtol=2e-4, atol_frac=2e-4)


@pytest.mark.parametrize("m,n,k", SHAPES)
@pytest.mark.parametrize("threads", [1, 3])
def test_gemm_matches_numpy(rng, m, n, k, threads):
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    y = ig.f32_gemm(x, ig.f32_pack(w), n, threads)
    assert y.shape == (m, n)
    assert_close(y, ref.matmul_ref(x, w))
    # numpy fp32 matmul agrees too
    assert_close(y, x @ w.T, rtol=2e-4, atol_frac=2e-4)


@pytest.mark.parametrize("m", [1, 4, 33])
def test_thread_count_does_not_change_bits(rng, m):
    n, k = 300, 257
    x = rng.standard_normal((m, k), dtype=np.float32)
    packed = ig.f32_pack(rng.standard_normal((n, k), dtype=np.float32))
    base = ig.f32_gemm(x, packed, n, 1)
    for t in (2, 4, 7, 16):
        np.testing.assert_array_equal(ig.f32_gemm(x, packed, n, t), base)


def test_gemv_and_gemm_paths_agree(rng):
    n, k = 200, 300
    x = rng.standard_normal((1, k), dtype=np.float32)
    packed = ig.f32_pack(rng.standard_normal((n, k), dtype=np.float32))
    y1 = ig.f32_gemm(x, packed, n, 1)
    y2 = ig.f32_gemm(np.vstack([x, x]), packed, n, 1)[0:1]
    assert_close(y1, y2, rtol=1e-5, atol_frac=1e-5)


def test_degenerate_sizes(rng):
    w = rng.standard_normal((20, 8), dtype=np.float32)
    packed = ig.f32_pack(w)
    y = ig.f32_gemm(np.zeros((0, 8), dtype=np.float32), packed, 20)
    assert y.shape == (0, 20)
    # k == 0 gives zeros
    y = np.full((3, 5), 7.0, dtype=np.float32)
    x = np.zeros((3, 0), dtype=np.float32)
    rc = ig.lib.little_f32_gemm(ig.ptr(x), 3, ig.ptr(packed), 5, 0, ig.ptr(y), 1)
    assert rc == 0 and not y.any()
    assert ig.lib.little_f32_gemm(None, 1, None, 1, 1, None, 1) == -1
