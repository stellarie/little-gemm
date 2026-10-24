import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def assert_close(y, ref, rtol=3e-5, atol_frac=3e-5):
    """Compare against a float64 reference. The absolute floor scales with the
    largest reference value, so near-zero outputs do not dominate the check."""
    y = np.asarray(y, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    atol = atol_frac * max(np.abs(ref).max(), 1e-30)
    np.testing.assert_allclose(y, ref, rtol=rtol, atol=atol)
