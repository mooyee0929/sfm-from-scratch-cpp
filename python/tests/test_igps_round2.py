"""IGPS pilot, round 2 (PILOT.md, Amendment B): connectivity-aware selection and the
warm-started mapper (`sfm map --warm-start / --verified-cache / --save-verified`).

The mapper tests run the built CLI (build/sfm or $SFM_BIN) on a small synthetic scene and are
skipped when it is not built."""

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "igps"))
igps = pytest.importorskip("igps")
from sfm_py.colmap import qvec_to_rotmat, read_images_text  # noqa: E402

SFM = Path(os.environ.get("SFM_BIN", ROOT / "build" / "sfm"))
needs_sfm = pytest.mark.skipif(not SFM.exists(), reason="sfm CLI not built")


# ----------------------------------------------------------------------------- selection

def test_component_labels_singletons():
    lab = igps.component_labels(6, [[0, 1, 2], [4, 5]])
    assert list(lab) == [0, 0, 0, 2, 1, 1]


def test_bridge_pairs_connected_is_empty():
    lab = np.zeros(4, int)
    cands = [(0, 1), (2, 3)]
    assert igps.bridge_pairs(lab, cands, lambda p: 1.0, 3) == []


def test_bridge_pairs_round_robin_and_scores():
    # components: A = {0,1,2,3} (largest), B = {4,5}, C = {6}
    lab = igps.component_labels(7, [[0, 1, 2, 3], [4, 5]])
    score = {(0, 4): 0.9, (1, 4): 0.8, (2, 5): 0.7, (3, 6): 0.5, (0, 6): 0.4, (4, 6): 0.95,
             (1, 2): 5.0, (1, 5): 0.0}
    cands = sorted(score)
    got = igps.bridge_pairs(lab, cands, lambda p: score[p], 4)
    # B's turn: (4,6) 0.95; C's turn: (4,6) taken -> (3,6); B: (0,4); C: (0,6)
    assert got == [(4, 6), (3, 6), (0, 4), (0, 6)]
    assert (1, 2) not in got  # within a component
    assert (1, 5) not in igps.bridge_pairs(lab, cands, lambda p: score[p], 10)  # score 0 never bridges
    assert len(igps.bridge_pairs(lab, cands, lambda p: score[p], 10)) == 6
    assert igps.crosses_components(lab, [(1, 2), (2, 5)]) and not igps.crosses_components(lab, [(1, 2)])


def _sym_blocks(cands, rng):
    D = {}
    for p in cands:
        A = rng.normal(size=(12, 12))
        D[p] = A @ A.T * 0.1
    return D


def test_greedy_batch_forced_first_and_unchanged_without():
    rng = np.random.default_rng(0)
    N = 5
    A = rng.normal(size=(6 * N, 6 * N))
    Sig = A @ A.T / (6 * N) + np.eye(6 * N)
    cands = [(i, j) for i in range(N) for j in range(i + 1, N)]
    D = _sym_blocks(cands, rng)
    plain = igps.greedy_batch(Sig, cands, D, 4)
    assert plain[0] == cands[int(np.argmax(igps.gains(Sig, cands, D)))]
    assert igps.greedy_batch(Sig, cands, D, 4, forced=()) == plain
    forced = [(0, 3), (2, 4)]
    got = igps.greedy_batch(Sig, cands, D, 4, forced=forced)
    assert got[:2] == forced and len(got) == 4 and len(set(got)) == 4
    # the greedy picks after the forced ones see Σ updated by the forced pairs
    S2 = igps._woodbury(igps._woodbury(Sig, forced[0], D), forced[1], D)
    rest = [p for p in cands if p not in forced]
    assert got[2] == rest[int(np.argmax(igps.gains(S2, rest, D)))]


def test_rotmat_to_qvec_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = qvec_to_rotmat(q)
        np.testing.assert_allclose(qvec_to_rotmat(igps.rotmat_to_qvec(R)), R, atol=1e-10)


# ----------------------------------------------------------------------------- mapper

W, H, F = 640, 480, 500.0


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = igps.skew(a)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _scene(n_cams=8, n_pts=1500, seed=0):
    """Cameras on an arc looking at a cloud around the origin. Returns GT poses and, per image,
    keypoints (projections + 0.3 px noise, plus 30% random clutter) and the point id of each."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, size=(n_pts, 3))
    poses, kps, ids = [], [], []
    for k in range(n_cams):
        R = _rot([0, 1, 0], 0.12 * k - 0.4)
        C = R.T @ np.array([0.0, 0.0, -6.0])
        t = -R @ C
        poses.append((R, t))
        Xc = X @ R.T + t
        uv = F * Xc[:, :2] / Xc[:, 2:] + [W / 2, H / 2]
        vis = np.flatnonzero((uv[:, 0] > 2) & (uv[:, 0] < W - 2) & (uv[:, 1] > 2) & (uv[:, 1] < H - 2)
                             & (rng.random(n_pts) < 0.85))
        clutter = rng.uniform([0, 0], [W, H], size=(int(0.3 * len(vis)), 2))
        kp = np.vstack([uv[vis] + rng.normal(scale=0.3, size=(len(vis), 2)), clutter])
        pid = np.r_[vis, -np.ones(len(clutter), int)]
        perm = rng.permutation(len(kp))
        kps.append(kp[perm])
        ids.append(pid[perm])
    return poses, kps, ids


def _matches(ids, i, j, rng, outlier_frac=0.15):
    a = {p: n for n, p in enumerate(ids[i]) if p >= 0}
    m = [(a[p], n) for n, p in enumerate(ids[j]) if p >= 0 and p in a]
    n_out = int(outlier_frac * len(m))
    m += list(zip(rng.integers(0, len(ids[i]), n_out), rng.integers(0, len(ids[j]), n_out)))
    return np.array(m, np.uint32).reshape(-1, 2)


def _write_features(path, kps, pairs):
    with open(path, "wb") as f:
        f.write(b"SFMF" + struct.pack("<II", 1, len(kps)))
        for k, kp in enumerate(kps):
            name = f"img{k:02d}.jpg".encode()
            f.write(struct.pack("<I", len(name)) + name)
            f.write(struct.pack("<IIdddII", W, H, F, W / 2, H / 2, 0, len(kp)))
            f.write(kp.astype("<f4").tobytes())
            f.write(np.full((len(kp), 3), 128, np.uint8).tobytes())
        f.write(struct.pack("<I", len(pairs)))
        for (i, j), m in pairs.items():
            f.write(struct.pack("<III", i, j, len(m)) + m.astype("<u4").tobytes())


def _write_poses(d, poses):
    d.mkdir(parents=True, exist_ok=True)
    (d / "cameras.txt").write_text(f"1 SIMPLE_PINHOLE {W} {H} {F} {W / 2} {H / 2}\n")
    L = []
    for k, (R, t) in enumerate(poses):
        q = igps.rotmat_to_qvec(R)
        L.append(f"{k + 1} {' '.join(f'{v:.17g}' for v in q)} {' '.join(f'{v:.17g}' for v in t)} 1 img{k:02d}.jpg\n\n")
    (d / "images.txt").write_text("".join(L))
    (d / "points3D.txt").write_text("")


def _perturb(poses, deg, rng):
    out = []
    for R, t in poses:
        dR = _rot(rng.normal(size=3), math.radians(deg))
        out.append((dR @ R, t + rng.normal(scale=0.02, size=3)))
    return out


def _run(tmp, feats, out, *extra):
    cmd = [str(SFM), "map", str(feats), "-o", str(out), "--threads", "2", "--quiet"] + list(extra)
    for kv in ["hybrid_rounds=3", "hybrid_round_iterations=15", "final_refinements=1", "ba_cauchy=1",
               "tri_min_angle_deg=1.0", "ransac_msac=1", "ransac_lo=1", "complete_tracks=1",
               "local_ba_iterations=10"]:
        cmd += ["--opt", kv]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads((out / "stats.json").read_text())


def _rot_err_deg(model, gt):
    imgs = read_images_text(model / "images.txt")
    errs = {}
    names = sorted(im.name for im in imgs.values())
    est = {im.name: im.R for im in imgs.values()}
    # relative rotations w.r.t. the first registered image (gauge free)
    r0 = names[0]
    k0 = int(r0[3:5])
    for n in names:
        k = int(n[3:5])
        Rrel_est = est[n] @ est[r0].T
        Rrel_gt = gt[k][0] @ gt[k0][0].T
        c = np.clip((np.trace(Rrel_est.T @ Rrel_gt) - 1) / 2, -1, 1)
        errs[k] = math.degrees(math.acos(c))
    return errs


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("igps_warm")
    rng = np.random.default_rng(3)
    poses, kps, ids = _scene()
    n = len(poses)
    chain = {(i, i + 1): _matches(ids, i, i + 1, rng) for i in range(n - 1)}
    more = dict(chain)
    for i in range(n):
        for j in range(i + 2, min(n, i + 4)):
            more[(i, j)] = _matches(ids, i, j, rng)
    # a pair with too few (random) matches: fails verification, recorded without inliers
    more[(0, n - 1)] = np.array(list(zip(rng.integers(0, len(kps[0]), 10),
                                         rng.integers(0, len(kps[n - 1]), 10))), np.uint32)
    init = tmp / "init"
    _write_poses(init, _perturb(poses, 1.5, rng))
    f1, f2 = tmp / "chain.bin", tmp / "more.bin"
    _write_features(f1, kps, chain)
    _write_features(f2, kps, more)
    return dict(tmp=tmp, poses=poses, init=init, f1=f1, f2=f2, chain=chain, more=more, n=n)


@needs_sfm
def test_save_and_reuse_verified(synth):
    tmp = synth["tmp"]
    m0 = tmp / "cold_chain"
    st0 = _run(tmp, synth["f1"], m0, "--init-poses", str(synth["init"]), "--save-verified", str(m0 / "verified.bin"))
    assert st0["warm_start"] == 0 and st0["num_pairs_cached"] == 0
    assert (m0 / "verified.bin").exists()
    m1 = tmp / "cold_more_cached"
    st1 = _run(tmp, synth["f2"], m1, "--init-poses", str(synth["init"]), "--verified-cache", str(m0 / "verified.bin"),
               "--save-verified", str(m1 / "verified.bin"))
    assert st1["num_pairs_cached"] == len(synth["chain"])
    # the saved cache lists every database pair; the random pair fails verification
    buf = (m1 / "verified.bin").read_bytes()
    assert buf[:4] == b"SFMV"
    (count,) = struct.unpack_from("<I", buf, 8)
    assert count == len(synth["more"])
    off, ninl = 12, {}
    for _ in range(count):
        i, j, _h, k = struct.unpack_from("<IIII", buf, off)
        off += 16 + 8 * k
        ninl[(i, j)] = k
    assert ninl[(0, synth["n"] - 1)] == 0
    assert all(ninl[p] > 100 for p in synth["chain"])


@needs_sfm
def test_warm_start_keeps_state_and_is_accurate(synth):
    tmp = synth["tmp"]
    m0 = tmp / "cold_chain2"
    _run(tmp, synth["f1"], m0, "--init-poses", str(synth["init"]), "--save-verified", str(m0 / "verified.bin"))
    cold = tmp / "cold_more"
    stc = _run(tmp, synth["f2"], cold, "--init-poses", str(synth["init"]))
    warm = tmp / "warm_more"
    stw = _run(tmp, synth["f2"], warm, "--init-poses", str(synth["init"]), "--warm-start", str(m0),
               "--verified-cache", str(m0 / "verified.bin"), "--save-verified", str(warm / "verified.bin"))
    assert stw["warm_start"] == 1
    assert stw["num_warm_images"] == synth["n"]
    assert stw["num_warm_points"] > 1000
    assert stw["num_pairs_cached"] == len(synth["chain"])
    assert stw["num_registered"] == synth["n"]
    assert stw["num_global_ba"] < stc["num_global_ba"]
    ew, ec = _rot_err_deg(warm, synth["poses"]), _rot_err_deg(cold, synth["poses"])
    assert max(ew.values()) < 0.1
    assert max(ew.values()) < max(ec.values()) + 0.05
    # the warm model is as complete as the cold one on the same pairs, and has more
    # observations than the chain model it started from (longer tracks)
    obs = lambda st: st["num_points"] * st["mean_track_length"]  # noqa: E731
    assert obs(stw) > 0.98 * obs(stc)
    assert obs(stw) > obs(json.loads((m0 / "stats.json").read_text()))


@needs_sfm
def test_warm_start_registers_missing_image(synth):
    """An image absent from the previous model goes through PnP registration."""
    tmp = synth["tmp"]
    m0 = tmp / "cold_chain3"
    _run(tmp, synth["f1"], m0, "--init-poses", str(synth["init"]))
    # drop image 5 from the previous model (images.txt has 2 lines per image)
    L = (m0 / "images.txt").read_text().splitlines(keepends=True)
    keep, k = [], 0
    while k < len(L):
        if L[k].startswith("#"):
            keep.append(L[k])
            k += 1
            continue
        if not L[k].rstrip().endswith("img05.jpg"):
            keep += L[k:k + 2]
        k += 2
    prev = tmp / "prev_wo5"
    prev.mkdir()
    (prev / "images.txt").write_text("".join(keep))
    for fn in ("cameras.txt", "points3D.txt"):
        (prev / fn).write_text((m0 / fn).read_text())
    warm = tmp / "warm_wo5"
    stw = _run(tmp, synth["f2"], warm, "--init-poses", str(synth["init"]), "--warm-start", str(prev))
    assert stw["num_warm_images"] == synth["n"] - 1
    assert stw["num_registered"] == synth["n"]
    assert _rot_err_deg(warm, synth["poses"])[5] < 0.1
