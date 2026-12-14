"""IGPS pilot: BA marginal covariance with unconstrained cameras / disconnected components.

Regression test for the crash of job 979552 (kicker, IGPS round 0 -> State for round 1):
two cameras were registered by the mapper but had no 3D-point observations, so the reduced
camera system had 7 + 2x6 null modes while the old code removed only 7 and divided by 0.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "igps"))
igps = pytest.importorskip("igps")

SAVED = igps.PREP / "crash_979552" / "kicker_IGPS_r0"  # copy of the round-0 model job 979552 crashed on


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = igps.skew(a)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _problem(n_cams, groups, n_pts=60, seed=0):
    """Cameras on an arc looking at the origin; each group of cameras shares its own points."""
    rng = np.random.default_rng(seed)
    poses = {}
    for k in range(n_cams):
        R = _rot([0, 1, 0], 0.15 * k)
        C = R.T @ np.array([0.0, 0.0, -5.0])
        poses[k] = (R, -R @ C)
    X, obs = [], []
    for g in groups:
        for _ in range(n_pts):
            p = rng.normal(size=3)
            pid = len(X)
            X.append(p)
            for k in g:
                R, t = poses[k]
                xc = R @ p + t
                obs.append((k, pid, 500 * xc[0] / xc[2] + 320, 500 * xc[1] / xc[2] + 240))
    scene = SimpleNamespace(images=[{"f": 500.0}] * n_cams)
    return scene, poses, np.array(X), np.array(obs, float)


def _old_covariance(S):
    w, V = np.linalg.eigh(S)
    keep = np.arange(len(w)) >= 7
    with np.errstate(all="ignore"):
        return (V[:, keep] / w[keep]) @ V[:, keep].T


def test_connected_matches_old_formula():
    scene, poses, X, obs = _problem(5, [[0, 1, 2, 3, 4]])
    S, reg = igps.reduced_camera_system(scene, poses, X, obs)
    comps, unc = igps.camera_components(reg, obs)
    assert comps == [[0, 1, 2, 3, 4]] and unc == []
    new = igps.marginal_covariance(S, [list(range(5))])
    np.testing.assert_allclose(new, _old_covariance(S), rtol=0, atol=1e-12 * np.abs(new).max())


def test_unobserved_camera_reproduces_crash_and_is_fixed():
    scene, poses, X, obs = _problem(5, [[0, 1, 2, 3]])  # camera 4 registered, no observations
    S, reg = igps.reduced_camera_system(scene, poses, X, obs)
    old = _old_covariance(S)
    comps, unc = igps.camera_components(reg, obs)
    assert comps == [[0, 1, 2, 3]] and unc == [4]
    new = igps.marginal_covariance(S, [[0, 1, 2, 3]])
    assert np.isfinite(new).all()
    # the old formula inverts null modes: inf/NaN (exact zeros) or round-off garbage (tiny ones)
    assert not np.isfinite(old).all() or np.abs(old).max() > 1e6 * np.abs(new).max()
    assert np.all(new[24:, :] == 0)  # not part of any component: State gives it the prior


def test_two_components_block_diagonal():
    scene, poses, X, obs = _problem(6, [[0, 1, 2], [3, 4, 5]])
    S, reg = igps.reduced_camera_system(scene, poses, X, obs)
    comps, unc = igps.camera_components(reg, obs)
    assert comps == [[0, 1, 2], [3, 4, 5]] and unc == []
    new = igps.marginal_covariance(S, comps)
    assert np.isfinite(new).all()
    assert np.all(new[:18, 18:] == 0)
    # each block is the gauge-free pseudo-inverse of its own component
    for g in comps:
        idx = np.concatenate([np.arange(6 * k, 6 * k + 6) for k in g])
        Sb, Cb = S[np.ix_(idx, idx)], new[np.ix_(idx, idx)]
        np.testing.assert_allclose(Sb @ Cb @ Sb, Sb, rtol=0, atol=1e-6 * np.abs(Sb).max())


@pytest.mark.skipif(not SAVED.exists(), reason="saved kicker IGPS round-0 model not available")
def test_saved_kicker_state():
    scene = igps.Scene("kicker", 4)
    poses, X, obs = igps.load_model(scene, SAVED)
    S, reg = igps.reduced_camera_system(scene, poses, X, obs)
    old = _old_covariance(S)
    assert not np.isfinite(old).all()
    with pytest.raises(np.linalg.LinAlgError):
        Sig = np.zeros((6 * scene.N, 6 * scene.N))
        idx = np.concatenate([np.arange(6 * k, 6 * k + 6) for k in reg])
        Sig[np.ix_(idx, idx)] = old
        for k in range(scene.N):
            np.linalg.eigvalsh(Sig[6 * k:6 * k + 3, 6 * k:6 * k + 3])
    st = igps.State(scene, SAVED, set())
    assert st.unconstrained == [0, 9]
    assert not st.registered[0] and not st.registered[9]
    assert np.isfinite(st.Sig).all()
    prior = np.r_[np.full(3, igps.PRIOR_ROT ** 2), np.full(3, (igps.PRIOR_T_FRAC * st.radius) ** 2)]
    np.testing.assert_allclose(np.diag(st.Sig)[:6], prior)
