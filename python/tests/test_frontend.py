"""The blocked-sgemm matcher must return exactly the OpenCV BFMatcher matches."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from sfm_py.frontend import match_pair, match_pair_blas  # noqa: E402


def unit_rows(rng, n, d=128):
    x = rng.random((n, d), dtype=np.float32)
    x = x / x.sum(axis=1, keepdims=True)  # RootSIFT: L1-normalize, then sqrt
    return np.sqrt(x).astype(np.float32)


@pytest.mark.parametrize("n1,n2", [(500, 700), (2100, 1300), (3, 2)])
def test_blas_matches_equal_bfmatcher(n1, n2):
    rng = np.random.default_rng(n1 + n2)
    d1 = unit_rows(rng, n1)
    # Correlated second set so that many pairs pass the ratio test.
    d2 = unit_rows(rng, n2)
    k = min(n1, n2) // 2
    d2[:k] = d1[:k] + 0.01 * rng.standard_normal((k, 128)).astype(np.float32)
    d2[:k] /= np.linalg.norm(d2[:k], axis=1, keepdims=True)
    a = {tuple(m) for m in match_pair(d1, d2, 0.8)}
    b = {tuple(m) for m in match_pair_blas(d1, d2, 0.8)}
    assert a == b
    if n1 > 10:
        assert len(a) > k // 2
