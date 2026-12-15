"""Round-3 baselines on synthetic inputs with a known answer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import baselines  # noqa: E402
from z4pilot.data import rz  # noqa: E402


def _table(o, rng, missing=()):
    n = len(o)
    T = rng.integers(0, 10, (n, n, 4))
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) not in missing:
                T[i, j, (o[i] - o[j]) % 4] = 50 + rng.integers(0, 100)
    return T


def test_imc_mst_relative_and_gauge():
    rng = np.random.default_rng(0)
    for _ in range(50):
        o = rng.integers(0, 4, 12)
        T = _table(o, rng)
        est = baselines.imc_mst(T)
        rel = (est - o) % 4
        assert len(set(rel.tolist())) == 1  # correct up to one gauge
        # the kept photo (offset 0) has the largest summed inliers
        best = np.triu(T.max(2), 1)
        best = np.where(best >= 20, best, 0)
        s = best + best.T
        root = int(np.argmax(s.sum(1)))
        assert est[root] == 0


def test_mst_cls_uses_classifier_gauge():
    rng = np.random.default_rng(1)
    o = rng.integers(0, 4, 12)
    T = _table(o, rng)
    lp = np.full((12, 4), np.log(0.1))
    lp[np.arange(12), o] = np.log(0.7)
    assert np.array_equal(baselines.imc_mst(T, lp), o)


def test_imc_mst_isolated_photo_kept():
    rng = np.random.default_rng(2)
    o = rng.integers(0, 4, 5)
    T = _table(o, rng, missing={(0, j) for j in range(1, 5)})
    est = baselines.imc_mst(T)
    assert est[0] == 0


def test_imc_mst_two_components():
    rng = np.random.default_rng(4)
    o = rng.integers(0, 4, 12)
    cut = {(i, j) for i in range(6) for j in range(6, 12)}
    T = _table(o, rng, missing=cut)
    est = baselines.imc_mst(T)
    for comp in (range(6), range(6, 12)):
        rel = (est[list(comp)] - o[list(comp)]) % 4
        assert len(set(rel.tolist())) == 1
    lp = np.full((12, 4), np.log(0.1))
    lp[np.arange(12), o] = np.log(0.7)
    assert np.array_equal(baselines.imc_mst(T, lp), o)


def test_cls10():
    lp = np.log(np.full((12, 4), 0.1))
    lp[:, 0] = 0.0
    lp[3, 2] = 1.0  # 1 of 12 predicted turned: below 10%? 1 < 1.2, so keep all
    assert not baselines.cls10(lp).any()
    lp[5, 1] = 1.0  # 2 of 12 >= 1.2: apply
    k = baselines.cls10(lp)
    assert k[3] == 2 and k[5] == 1 and k.sum() == 3


def _upright_cams(rng, n=12):
    """Upright cameras looking roughly horizontally (world y-down, OpenCV), random yaw and small pitch."""
    R = []
    for _ in range(n):
        yaw, pitch = rng.uniform(-np.pi, np.pi), rng.uniform(-0.3, 0.3)
        Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
        R.append(Rx @ Ry)
    return np.stack(R)


def test_ffroll_and_g3t_recover_turns():
    rng = np.random.default_rng(3)
    for _ in range(20):
        R = _upright_cams(rng)
        o = np.zeros(12, int)
        pick = rng.choice(12, 3, replace=False)
        o[pick] = rng.integers(1, 4, 3)
        R_in = np.stack([rz(k) @ r for k, r in zip(o, R)])  # photo as given = upright turned by o
        assert np.array_equal(baselines.ffroll(R_in), o)
        # G3T: gravity frame = an upright world frame (y-down); g2c of the photo as given
        assert np.array_equal(baselines.g3t_offsets(R_in), o)
