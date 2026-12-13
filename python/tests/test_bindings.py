"""Tests of the pybind11 module; skipped when it has not been built (make build)."""

import numpy as np
import pytest

sfm = pytest.importorskip("sfm_py._sfm")


def two_views(rng, n):
    """Points in front of two cameras; camera 2 is rotated 0.2 rad about y."""
    X = rng.uniform(-1, 1, size=(n, 3)) + [0, 0, 5]
    angle = 0.2
    R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    t = np.array([-1.0, 0.1, 0.2])
    x1 = X[:, :2] / X[:, 2:]
    X2 = X @ R.T + t
    x2 = X2[:, :2] / X2[:, 2:]
    return X, R, t, x1, x2


def test_so3_round_trip():
    w = np.array([0.1, -0.4, 0.3])
    assert np.allclose(sfm.so3_log(sfm.so3_exp(w)), w)


def test_five_point_and_ransac_recover_the_pose():
    rng = np.random.default_rng(0)
    X, R, t, x1, x2 = two_views(rng, 200)
    E_true = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    E_true /= np.linalg.norm(E_true)
    sols = sfm.essential_5point(x1[:5], x2[:5])
    assert min(min(np.linalg.norm(E - E_true), np.linalg.norm(E + E_true)) for E in sols) < 1e-6

    x2_noisy = x2.copy()
    x2_noisy[:60] = rng.uniform(-0.3, 0.3, size=(60, 2))  # 30% outliers
    E, mask, iters = sfm.essential_ransac(x1, x2_noisy, 1e-3)
    assert E is not None and sum(mask[60:]) >= 138 and iters > 0
    Rp, tp, n_front = sfm.recover_pose(E, x1[60:], x2[60:])
    # Uniform outliers within the threshold bias the inlier refit slightly (~0.05 deg).
    assert np.allclose(Rp, R, atol=5e-3)
    # The translation direction is weakly constrained here (depth range 4-6, baseline 1) and
    # there is no nonlinear polish of E after the 8-point refit: allow ~0.6 deg.
    assert np.allclose(tp, t / np.linalg.norm(t), atol=1e-2)


def test_triangulation():
    rng = np.random.default_rng(1)
    X, R, t, x1, x2 = two_views(rng, 5)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t[:, None]])
    for i in range(5):
        Xi = sfm.triangulate([P1, P2], np.stack([x1[i], x2[i]]))
        assert np.allclose(Xi, X[i], atol=1e-8)
