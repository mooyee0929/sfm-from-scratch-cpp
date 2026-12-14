"""IGPS pilot: pose accuracy vs number of matched pairs on ETH3D, for five pair selectors.

  python scripts/igps/igps.py --scenes pipes meadow ... [--selectors EXH RET FFO IGPS ORACLE]

Selectors, protocol and decision rule: PILOT.md (pre-registered). "Matching" a pair
reveals its cached exhaustive raw matches (`blas` features) to the mapper, which
always runs the `hybrid_best` configuration from the cached π³ poses.

Round 2 (PILOT.md, Amendment B) adds the closed-loop arms of ARMS2 (connectivity-aware
selection and/or warm-started mapping) and mapper-seed repeats: a selector name may end in
"_s<seed>" (e.g. IGPS2_s1, RET_s2, EXH_s1); EXH2 re-times the seed-0 exhaustive run.

Writes results/igps/runs/<scene>.json (resumable; one entry per selector and budget).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from sfm_py.colmap import qvec_to_rotmat, read_images_text  # noqa: E402
from sfm_py.metrics import pairwise_errors, pose_auc, umeyama  # noqa: E402

SCR = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang")
DATA, WORK, PREP = SCR / "eth3d", SCR / "sfm_improve", SCR / "igps_pilot"
SFM_BIN = os.environ.get("SFM_BIN", str(ROOT / "build" / "sfm"))
FRACS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
MAPPER = []
for kv in ["hybrid_rounds=3", "hybrid_round_iterations=15", "final_refinements=1", "ba_cauchy=1",
           "tri_min_angle_deg=1.0", "ransac_msac=1", "ransac_lo=1", "complete_tracks=1",
           "local_ba_iterations=10"]:  # = hybrid_best in scripts/bench_improve.py
    MAPPER += ["--opt", kv]

N_FF_POINTS = 1500      # π³ depth samples per image
N_PAIR_POINTS = 100     # per direction, for the predicted Fisher block
PRIOR_ROT = math.radians(5.0)
PRIOR_T_FRAC = 0.1
FLAG_K = 3.0


# ----------------------------------------------------------------------------- scene data

class Scene:
    def __init__(self, name: str, threads: int):
        self.name, self.threads = name, threads
        self.feat_path = WORK / name / "blas" / "features.bin"
        self._read_features()
        self.N = len(self.images)
        self.all_pairs = [(i, j) for i in range(self.N) for j in range(i + 1, self.N)]
        self.P = len(self.all_pairs)
        self.budgets = {f: max(self.N - 1, int(round(f * self.P))) for f in FRACS}
        self.calib = DATA / name / "dslr_calibration_undistorted"
        self.init_poses = WORK / name / "pi3_poses"
        fe = json.loads((WORK / name / "blas" / "features.json").read_text())
        self.match_seconds_per_pair = fe["match_seconds"] / fe["num_pairs_total"]
        r = np.load(PREP / name / "retrieval.npz")
        assert list(r["names"]) == self.names
        self.ret_score = r["score"].astype(np.float64)
        self.has_pi3 = (PREP / name / "pi3_depth.npz").exists()
        if self.has_pi3:
            self._load_pi3()

    def _read_features(self) -> None:
        buf = self.feat_path.read_bytes()
        off = 4
        _v, n = struct.unpack_from("<II", buf, off)
        off += 8
        self.images = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<I", buf, off)
            off += 4
            name = buf[off:off + ln].decode()
            off += ln
            w, h, f, cx, cy, _g, nk = struct.unpack_from("<IIdddII", buf, off)
            off += struct.calcsize("<IIdddII")
            xy = np.frombuffer(buf, "<f4", 2 * nk, off).reshape(-1, 2).astype(np.float64)
            off += 8 * nk + 3 * nk
            self.images.append(dict(name=name, w=w, h=h, f=f, cx=cx, cy=cy, xy=xy))
        self.header = buf[:off]
        (npairs,) = struct.unpack_from("<I", buf, off)
        off += 4
        self.pair_order, self.pair_bytes, self.matches = [], {}, {}
        for _ in range(npairs):
            i, j, m = struct.unpack_from("<III", buf, off)
            start = off
            off += 12
            self.matches[(i, j)] = np.frombuffer(buf, "<u4", 2 * m, off).reshape(-1, 2).astype(np.int64)
            off += 8 * m
            self.pair_order.append((i, j))
            self.pair_bytes[(i, j)] = buf[start:off]
        self.names = [im["name"] for im in self.images]

    def _load_pi3(self) -> None:
        d = np.load(PREP / self.name / "pi3_depth.npz")
        assert list(d["names"]) == self.names
        self.pi3_c2w = d["c2w"]
        depth, conf = d["depth"].astype(np.float64), d["conf"].astype(np.float64)
        Hin, Win = (int(x) for x in d["input_hw"])
        st = int(d["stride"])
        self.depth, self.dstride, self.in_hw = depth, st, (Hin, Win)
        rng = np.random.default_rng(0)
        self.ff_cam = []  # per image: (M,3) points in its own camera frame, π³ scale, GT intrinsics rays
        h2, w2 = depth.shape[1:]
        vv, uu = np.meshgrid(np.arange(h2), np.arange(w2), indexing="ij")
        for k, im in enumerate(self.images):
            z, c = depth[k].ravel(), conf[k].ravel()
            ok = (z > 0) & (c >= np.quantile(c, 0.3))
            idx = np.flatnonzero(ok)
            idx = rng.choice(idx, min(N_FF_POINTS, len(idx)), replace=False)
            u = (uu.ravel()[idx] * st + 0.5) * im["w"] / Win
            v = (vv.ravel()[idx] * st + 0.5) * im["h"] / Hin
            X = np.stack([(u - im["cx"]) / im["f"], (v - im["cy"]) / im["f"], np.ones_like(u)], 1) * z[idx, None]
            self.ff_cam.append(X)
        w2c = np.linalg.inv(self.pi3_c2w)
        self.pi3_R, self.pi3_t = w2c[:, :3, :3], w2c[:, :3, 3]

    # π³ depth of image j at feature pixels (u, v): nearest sample of the stride grid
    def depth_at(self, j: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        im = self.images[j]
        Hin, Win = self.in_hw
        c = np.clip((u * Win / im["w"] / self.dstride).astype(int), 0, self.depth.shape[2] - 1)
        r = np.clip((v * Hin / im["h"] / self.dstride).astype(int), 0, self.depth.shape[1] - 1)
        return self.depth[j, r, c]

    def write_subset(self, pairs: set, path: Path) -> int:
        kept = [p for p in self.pair_order if p in pairs]
        with open(path, "wb") as f:
            f.write(self.header)
            f.write(struct.pack("<I", len(kept)))
            for p in kept:
                f.write(self.pair_bytes[p])
        return len(kept)


# ----------------------------------------------------------------------------- mapper + eval

def gt_poses(scene: Scene) -> dict:
    return {im.name: (im.R, im.tvec) for im in read_images_text(scene.calib / "images.txt").values()}


def evaluate(scene: Scene, model_dir: Path) -> dict:
    gt = gt_poses(scene)
    est = {}
    if (model_dir / "images.txt").exists():
        est = {im.name: (im.R, im.tvec) for im in read_images_text(model_dir / "images.txt").values()
               if im.name in gt}
    a1, a3, a5, a10 = pose_auc(pairwise_errors(gt, est), (1.0, 3.0, 5.0, 10.0))
    return {"auc1": a1, "auc3": a3, "auc5": a5, "auc10": a10, "num_registered": len(est),
            "num_images": len(gt)}


def run_mapper(scene: Scene, pairs: set, out: Path, seed: int = 0, init_poses: Path | None = None,
               warm: Path | None = None, cache: Path | None = None, save_verified: bool = False) -> dict:
    """One mapper run on the matches of `pairs`. Round-1 call: run_mapper(scene, pairs, out).
    Round 2: seed (RANSAC seeds), init_poses (instead of the π³ poses), warm (previous model
    to warm-start from), cache (verified-pair cache of the previous round), save_verified."""
    out.mkdir(parents=True, exist_ok=True)
    feats = out / "features.bin"
    n_cached = scene.write_subset(pairs, feats)
    cmd = [SFM_BIN, "map", str(feats), "-o", str(out), "--init-poses", str(init_poses or scene.init_poses),
           "--threads", str(scene.threads)] + MAPPER
    if seed:
        cmd += ["--opt", f"seed={seed}"]
    if warm is not None:
        cmd += ["--warm-start", str(warm)]
    if cache is not None and cache.exists():
        cmd += ["--verified-cache", str(cache)]
    if save_verified:
        cmd += ["--save-verified", str(out / "verified.bin")]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (out / "log.txt").write_text(" ".join(cmd) + "\n" + proc.stdout + "\n" + proc.stderr)
    feats.unlink()
    ev = evaluate(scene, out)
    ev.update(num_pairs=len(pairs), num_pairs_with_matches=n_cached, mapper_seconds=wall,
              returncode=proc.returncode)
    if (out / "stats.json").exists():
        st = json.loads((out / "stats.json").read_text())
        ev["mapper_stats"] = {k: st.get(k) for k in ("num_pairs_verified", "num_pairs_cached", "warm_start",
                                                     "num_warm_images", "num_warm_points", "num_global_ba",
                                                     "num_local_ba", "seconds_global_ba", "seconds_mapper")}
    return ev


def write_init_poses(scene: Scene, R: np.ndarray, t: np.ndarray, out: Path) -> Path:
    """COLMAP text model with the given world->camera poses of all N images (no points), used
    as --init-poses of a re-anchoring round. cameras.txt is copied from the π³ pose model (the
    mapper reads only names and poses from it)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text((scene.init_poses / "cameras.txt").read_text())
    cam_of = {im.name: im.camera_id for im in read_images_text(scene.init_poses / "images.txt").values()}
    L = []
    for k, name in enumerate(scene.names):
        q = rotmat_to_qvec(R[k])
        L.append(f"{k + 1} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} "
                 f"{t[k][0]:.17g} {t[k][1]:.17g} {t[k][2]:.17g} {cam_of.get(name, 1)} {name}\n\n")
    (out / "images.txt").write_text("".join(L))
    (out / "points3D.txt").write_text("")
    return out


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z), w >= 0; inverse of sfm_py.colmap.qvec_to_rotmat."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


def load_model(scene: Scene, model_dir: Path):
    """Registered poses (idx -> R, t) and observations (cam, point, x, y) of a mapper output."""
    if not (model_dir / "images.txt").exists():
        return {}, np.zeros((0, 3)), np.zeros((0, 4))
    idx_of = {n: k for k, n in enumerate(scene.names)}
    imgs = read_images_text(model_dir / "images.txt")
    id2idx = {im.id: idx_of[im.name] for im in imgs.values()}
    poses = {id2idx[im.id]: (im.R, im.tvec.copy()) for im in imgs.values()}
    X, obs = [], []
    with open(model_dir / "points3D.txt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            e = line.split()
            pid = len(X)
            X.append([float(e[1]), float(e[2]), float(e[3])])
            tr = np.array(e[8:], dtype=np.int64).reshape(-1, 2)
            for iid, kp in tr:
                k = id2idx[int(iid)]
                x, y = scene.images[k]["xy"][kp]
                obs.append((k, pid, x, y))
    return poses, np.array(X).reshape(-1, 3), np.array(obs).reshape(-1, 4)


# ----------------------------------------------------------------------------- geometry

def skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def jacobians(R, t, X, f):
    """Projection Jacobians for left perturbation (w, v) of world->camera: Xc' = exp(w)Xc + v."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    P = np.zeros((len(X), 2, 3))
    P[:, 0, 0] = P[:, 1, 1] = f / z
    P[:, 0, 2] = -f * Xc[:, 0] / z ** 2
    P[:, 1, 2] = -f * Xc[:, 1] / z ** 2
    Jc = np.concatenate([P @ -skew(Xc), P], axis=2)  # (M,2,6)
    JX = P @ R  # (M,2,3)
    return Jc, JX, Xc


def schur2_sum(Ja, JXa, Jb, JXb) -> np.ndarray:
    """Sum over points seen in two cameras of the 12x12 camera information after marginalising the point."""
    if len(Ja) == 0:
        return np.zeros((12, 12))
    Hxx = np.einsum("mki,mkj->mij", JXa, JXa) + np.einsum("mki,mkj->mij", JXb, JXb)
    Hxx += 1e-9 * np.eye(3)
    Hcx = np.concatenate([np.einsum("mki,mkj->mij", Ja, JXa), np.einsum("mki,mkj->mij", Jb, JXb)], 1)
    Hcc = np.zeros((len(Ja), 12, 12))
    Hcc[:, :6, :6] = np.einsum("mki,mkj->mij", Ja, Ja)
    Hcc[:, 6:, 6:] = np.einsum("mki,mkj->mij", Jb, Jb)
    return (Hcc - Hcx @ np.linalg.solve(Hxx, np.transpose(Hcx, (0, 2, 1)))).sum(0)


def reduced_camera_system(scene: Scene, poses: dict, X: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, list]:
    reg = sorted(poses)
    col = {k: n for n, k in enumerate(reg)}
    cam = obs[:, 0].astype(int)
    pid = obs[:, 1].astype(int)
    Jc = np.zeros((len(obs), 2, 6))
    JX = np.zeros((len(obs), 2, 3))
    for k in reg:
        m = cam == k
        R, t = poses[k]
        Jc[m], JX[m], _ = jacobians(R, t, X[pid[m]], scene.images[k]["f"])
    nC, nP = 6 * len(reg), 3 * len(X)
    Hcc = np.zeros((nC, nC))
    blk = np.einsum("mki,mkj->mij", Jc, Jc)
    for k in reg:
        c = 6 * col[k]
        Hcc[c:c + 6, c:c + 6] = blk[cam == k].sum(0)
    B = np.einsum("mki,mkj->mij", Jc, JX)  # (M,6,3)
    rows = (6 * np.array([col[c] for c in cam]))[:, None, None] + np.arange(6)[None, :, None]
    cols = (3 * pid)[:, None, None] + np.arange(3)[None, None, :]
    rows, cols = np.broadcast_to(rows, B.shape), np.broadcast_to(cols, B.shape)
    Hcx = sp.csr_matrix((B.ravel(), (rows.ravel(), cols.ravel())), shape=(nC, nP))
    Hxx = np.zeros((len(X), 3, 3))
    np.add.at(Hxx, pid, np.einsum("mki,mkj->mij", JX, JX))
    Hxx_inv = np.linalg.inv(Hxx + 1e-9 * np.eye(3))
    r = (3 * np.arange(len(X)))[:, None, None] + np.arange(3)[None, :, None]
    c = (3 * np.arange(len(X)))[:, None, None] + np.arange(3)[None, None, :]
    Hinv = sp.csr_matrix((Hxx_inv.ravel(), (np.broadcast_to(r, Hxx_inv.shape).ravel(),
                                             np.broadcast_to(c, Hxx_inv.shape).ravel())), shape=(nP, nP))
    S = Hcc - (Hcx @ Hinv @ Hcx.T).toarray()
    return 0.5 * (S + S.T), reg


def camera_components(reg: list, obs: np.ndarray) -> tuple[list, list]:
    """Connected components of the registered cameras, linked when they observe a common 3D point.

    Returns (components with >= 2 cameras, as lists of camera indices sorted by size descending,
    unconstrained cameras). A camera is unconstrained when no 3D point of the model links it to
    another camera (in particular: registered but with zero observations); BA carries no
    information on its pose."""
    pos = {k: n for n, k in enumerate(reg)}
    parent = list(range(len(reg)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for k, p in zip(obs[:, 0].astype(int), obs[:, 1].astype(int)):
        a = pos[k]
        if p in first:
            ra, rb = find(a), find(first[p])
            if ra != rb:
                parent[ra] = rb
        else:
            first[p] = a
    groups = {}
    for n in range(len(reg)):
        groups.setdefault(find(n), []).append(reg[n])
    comps = sorted((g for g in groups.values() if len(g) >= 2), key=lambda g: (-len(g), g[0]))
    unc = sorted(g[0] for g in groups.values() if len(g) == 1)
    return comps, unc


EIG_FLOOR_REL = 1e-12


def marginal_covariance(S: np.ndarray, comps_cols: list) -> np.ndarray:
    """Σ = pinv(S) without the gauge modes, block-diagonal over the camera components.

    S is the reduced camera system (6 columns per camera); comps_cols lists, per connected
    component, the camera column positions in S. Cross-component blocks of S are exactly zero,
    and every component has its own 7-DoF similarity gauge, so each component is inverted on its
    own with its 7 smallest eigenmodes removed. Remaining eigenvalues are floored at
    EIG_FLOOR_REL x the component's largest one (a damped inverse; it only acts on modes that are
    numerically null, i.e. real non-gauge degeneracies, which then get a large but finite
    variance instead of 1/0)."""
    Sig = np.zeros_like(S)
    for cols in comps_cols:
        idx = np.concatenate([np.arange(6 * n, 6 * n + 6) for n in cols])
        w, V = np.linalg.eigh(S[np.ix_(idx, idx)])
        w, V = w[7:], V[:, 7:]
        w = np.maximum(w, EIG_FLOOR_REL * w[-1])
        Sig[np.ix_(idx, idx)] = (V / w) @ V.T
    return Sig


# ----------------------------------------------------------------------------- the IGPS state

class State:
    """Poses of all N cameras in the BA frame (aligned π³ for unregistered ones), the joint
    covariance Σ (6N x 6N) and the per-pair evidence used by the selectors."""

    def __init__(self, scene: Scene, model_dir: Path, selected: set):
        self.scene = scene
        N = scene.N
        poses, X, obs = load_model(scene, model_dir)
        # Cameras that no 3D point links to another camera carry no BA information (the mapper
        # can keep such a camera registered at its π³-initialised pose with all its points
        # filtered). They are treated like unregistered cameras: aligned π³ pose + prior σ.
        comps, self.unconstrained = camera_components(sorted(poses), obs) if poses else ([], [])
        if self.unconstrained:
            for k in self.unconstrained:
                poses.pop(k)
            obs = obs[~np.isin(obs[:, 0].astype(int), self.unconstrained)]
        self.num_components = len(comps)
        self.components = comps
        C_pi3 = np.array([-scene.pi3_R[k].T @ scene.pi3_t[k] for k in range(N)])
        if len(poses) >= 3:
            reg = sorted(poses)
            C_ba = np.array([-poses[k][0].T @ poses[k][1] for k in reg])
            s, Rs, ts = umeyama(C_pi3[reg], C_ba)
        else:
            s, Rs, ts = 1.0, np.eye(3), np.zeros(3)
        self.s = s
        self.R = np.zeros((N, 3, 3))
        self.t = np.zeros((N, 3))
        self.registered = np.zeros(N, bool)
        disc = np.full(N, np.nan)
        for k in range(N):
            Ra = scene.pi3_R[k] @ Rs.T
            Ca = s * Rs @ C_pi3[k] + ts
            if k in poses:
                self.R[k], self.t[k] = poses[k]
                self.registered[k] = True
                cc = np.clip((np.trace(Ra.T @ poses[k][0]) - 1) / 2, -1, 1)
                disc[k] = math.acos(cc)
            else:
                self.R[k], self.t[k] = Ra, -Ra @ Ca
        centers = np.array([-self.R[k].T @ self.t[k] for k in range(N)])
        self.radius = float(np.median(np.linalg.norm(centers - centers.mean(0), axis=1))) + 1e-9
        Sig = np.zeros((6 * N, 6 * N))
        prior = np.r_[np.full(3, PRIOR_ROT ** 2), np.full(3, (PRIOR_T_FRAC * self.radius) ** 2)]
        self.flagged = []
        if comps:
            S, reg = reduced_camera_system(scene, poses, X, obs)
            col = {k: n for n, k in enumerate(reg)}
            Sr = marginal_covariance(S, [[col[k] for k in g] for g in comps])
            idx = np.concatenate([np.arange(6 * k, 6 * k + 6) for k in reg])
            Sig[np.ix_(idx, idx)] = Sr
            # A smaller component's placement relative to the largest one is not constrained by
            # any match (it comes from the π³ initialisation only): add the unregistered prior.
            for g in comps[1:]:
                for k in g:
                    Sig[6 * k:6 * k + 6, 6 * k:6 * k + 6] += np.diag(prior)
            sig_ba = np.array([math.sqrt(max(np.linalg.eigvalsh(Sig[6 * k:6 * k + 3, 6 * k:6 * k + 3]).max(), 0))
                               for k in range(N)])
            d = disc[self.registered]
            sig_ff = 1.4826 * float(np.median(d)) + 1e-12
            for k in reg:
                z = disc[k] / math.sqrt(sig_ff ** 2 + sig_ba[k] ** 2)
                if z > FLAG_K:
                    self.flagged.append(int(k))
                    c = 6 * k
                    Sig[c:c + 3, c:c + 3] += disc[k] ** 2 * np.eye(3)
                    Sig[c + 3:c + 6, c + 3:c + 6] += (disc[k] * self.radius) ** 2 * np.eye(3)
        for k in range(N):
            if not self.registered[k]:
                c = 6 * k
                Sig[c:c + 6, c:c + 6] = np.diag(prior)
        self.Sig = Sig
        self.disc_deg = np.degrees(disc)
        self.label = component_labels(N, comps)
        # co-observed points per matched pair (evidence for the inlier regression)
        self.coobs = {}
        if len(obs):
            cams_of = {}
            for k, p in zip(obs[:, 0].astype(int), obs[:, 1].astype(int)):
                cams_of.setdefault(p, []).append(k)
            cnt = np.zeros((N, N))
            for cs in cams_of.values():
                cs = sorted(set(cs))
                for a in range(len(cs)):
                    for b in range(a + 1, len(cs)):
                        cnt[cs[a], cs[b]] += 1
            self.coobs = cnt
        else:
            self.coobs = np.zeros((N, N))
        self.selected = set(selected)

    def axis_angle_deg(self, i, j) -> float:
        c = np.clip(self.R[i][2] @ self.R[j][2], -1, 1)
        return math.degrees(math.acos(c))

    # -- predicted Fisher block from π³ depth (no access to the pair's matches)
    def ff_visible(self, i, j):
        sc = self.scene
        Xw = (self.s * sc.ff_cam[i] - self.t[i]) @ self.R[i]  # R^T (sX - t)
        Xc = Xw @ self.R[j].T + self.t[j]
        im = sc.images[j]
        z = Xc[:, 2]
        ok = z > 1e-6
        u = im["f"] * Xc[:, 0] / np.where(ok, z, 1) + im["cx"]
        v = im["f"] * Xc[:, 1] / np.where(ok, z, 1) + im["cy"]
        ok &= (u >= 0) & (u < im["w"]) & (v >= 0) & (v < im["h"])
        ok[ok] &= z[ok] <= 1.15 * self.s * sc.depth_at(j, u[ok], v[ok])
        return Xw[ok], ok.mean() if len(ok) else 0.0

    def predicted_blocks(self, cands, ov):
        """ΔS_ij (12x12) = expected inliers x mean 2-view Schur block over FF-visible points."""
        sc = self.scene
        rng = np.random.default_rng(1)
        # inlier regression on the matched pairs: log(1+coobs) ~ a + b log(o+0.01) + c angle
        A, y = [], []
        for (i, j) in self.selected:
            A.append([1.0, math.log(ov[i, j] + 0.01), self.axis_angle_deg(i, j)])
            y.append(math.log1p(self.coobs[i, j]))
        A, y = np.array(A), np.array(y)
        coef = (np.linalg.lstsq(A, y, rcond=None)[0] if (y > 0).sum() >= 5
                else np.array([math.log(200), 1.0, 0.0]))
        D, nhat = {}, {}
        for (i, j) in cands:
            pts = []
            for a, b in ((i, j), (j, i)):
                Xw, _ = self.ff_visible(a, b)
                if len(Xw) > N_PAIR_POINTS:
                    Xw = Xw[rng.choice(len(Xw), N_PAIR_POINTS, replace=False)]
                pts.append(Xw)
            Xw = np.concatenate(pts)
            n = max(0.0, math.expm1(coef @ [1.0, math.log(ov[i, j] + 0.01), self.axis_angle_deg(i, j)]))
            nhat[(i, j)] = n
            if len(Xw) == 0 or n <= 0:
                D[(i, j)] = np.zeros((12, 12))
                continue
            Xw = self._in_front(i, j, Xw)
            if len(Xw) == 0:
                D[(i, j)] = np.zeros((12, 12))
                continue
            Ja, JXa, _ = jacobians(self.R[i], self.t[i], Xw, sc.images[i]["f"])
            Jb, JXb, _ = jacobians(self.R[j], self.t[j], Xw, sc.images[j]["f"])
            D[(i, j)] = schur2_sum(Ja, JXa, Jb, JXb) * (n / len(Xw))
        return D, nhat, coef

    def _in_front(self, i, j, Xw):
        zi = (Xw @ self.R[i].T + self.t[i])[:, 2]
        zj = (Xw @ self.R[j].T + self.t[j])[:, 2]
        return Xw[(zi > 1e-6) & (zj > 1e-6)]

    # -- oracle Fisher block from the pair's real matches
    def oracle_blocks(self, cands):
        sc = self.scene
        D, ninl = {}, {}
        for (i, j) in cands:
            m = sc.matches.get((i, j))
            if m is None or len(m) == 0:
                D[(i, j)], ninl[(i, j)] = np.zeros((12, 12)), 0
                continue
            Xw = self._triangulate(i, j, sc.images[i]["xy"][m[:, 0]], sc.images[j]["xy"][m[:, 1]])
            ninl[(i, j)] = len(Xw)
            if len(Xw) == 0:
                D[(i, j)] = np.zeros((12, 12))
                continue
            Ja, JXa, _ = jacobians(self.R[i], self.t[i], Xw, sc.images[i]["f"])
            Jb, JXb, _ = jacobians(self.R[j], self.t[j], Xw, sc.images[j]["f"])
            D[(i, j)] = schur2_sum(Ja, JXa, Jb, JXb)
        return D, ninl

    def _triangulate(self, i, j, xi, xj):
        sc = self.scene
        out = []
        rays, cents = [], []
        for k, x in ((i, xi), (j, xj)):
            im = sc.images[k]
            d = np.stack([(x[:, 0] - im["cx"]) / im["f"], (x[:, 1] - im["cy"]) / im["f"], np.ones(len(x))], 1)
            d = d @ self.R[k]  # world directions R^T d
            rays.append(d / np.linalg.norm(d, axis=1, keepdims=True))
            cents.append(-self.R[k].T @ self.t[k])
        d1, d2 = rays
        c1, c2 = cents
        # midpoint of the closest points of the two rays
        b = c2 - c1
        a11, a22, a12 = (d1 * d1).sum(1), (d2 * d2).sum(1), (d1 * d2).sum(1)
        r1, r2 = d1 @ b, d2 @ b
        den = a11 * a22 - a12 ** 2
        ok = den > 1e-12
        s1 = np.where(ok, (r1 * a22 - r2 * a12) / np.where(ok, den, 1), 0)
        s2 = np.where(ok, (r1 * a12 - r2 * a11) / np.where(ok, den, 1), 0)
        X = 0.5 * ((c1 + s1[:, None] * d1) + (c2 + s2[:, None] * d2))
        ang = np.degrees(np.arccos(np.clip(a12, -1, 1)))
        ok &= ang >= 1.0
        for k, x in ((i, xi), (j, xj)):
            im = sc.images[k]
            Xc = X @ self.R[k].T + self.t[k]
            z = Xc[:, 2]
            ok &= z > 1e-6
            u = im["f"] * Xc[:, 0] / np.where(z > 1e-6, z, 1) + im["cx"]
            v = im["f"] * Xc[:, 1] / np.where(z > 1e-6, z, 1) + im["cy"]
            ok &= np.hypot(u - x[:, 0], v - x[:, 1]) < 4.0
        return X[ok]


def gains(Sig, cands, D):
    if not cands:
        return np.zeros(0)
    idx = np.array([np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)] for i, j in cands])
    Sb = Sig[idx[:, :, None], idx[:, None, :]]
    Db = np.stack([D[p] for p in cands])
    M = np.eye(12) + Db @ Sb
    sign, ld = np.linalg.slogdet(M)
    return np.where(sign > 0, ld, 0.0)


def _woodbury(Sig, p, D):
    i, j = p
    idx = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
    U = Sig[:, idx]
    K = Sig[np.ix_(idx, idx)]
    Sig = Sig - U @ np.linalg.solve(np.eye(12) + D[p] @ K, D[p]) @ U.T
    return 0.5 * (Sig + Sig.T)


def greedy_batch(Sig, cands, D, k, forced=()):
    """k pairs: the `forced` ones first (their information is folded into Σ), then greedy by
    gain with Woodbury updates. Without `forced` this is the round-1 selection."""
    Sig = Sig.copy()
    forced = list(forced)[:k]
    for p in forced:
        Sig = _woodbury(Sig, p, D)
    fs = set(forced)
    cands = [p for p in cands if p not in fs]
    picked = list(forced)
    for _ in range(min(k - len(forced), len(cands))):
        g = gains(Sig, cands, D)
        b = int(np.argmax(g))
        p = cands.pop(b)
        picked.append(p)
        i, j = p
        idx = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
        U = Sig[:, idx]
        K = Sig[np.ix_(idx, idx)]
        Dp = D[p]
        Sig -= U @ np.linalg.solve(np.eye(12) + Dp @ K, Dp) @ U.T
        Sig = 0.5 * (Sig + Sig.T)
    return picked


# ----------------------------------------------------------------------------- round 2: connectivity

def component_labels(N: int, comps: list) -> np.ndarray:
    """Track-graph component of every camera (0 = largest). Cameras outside every component of
    >= 2 cameras (unregistered, or registered without a 3D point shared with another camera)
    are singletons."""
    lab = np.full(N, -1)
    for n, g in enumerate(comps):
        lab[list(g)] = n
    nxt = len(comps)
    for k in range(N):
        if lab[k] < 0:
            lab[k] = nxt
            nxt += 1
    return lab


def bridge_pairs(label: np.ndarray, cands: list, score, r: int) -> list:
    """Up to r unselected pairs that bridge track-graph components (PILOT.md, Amendment B (a)).

    The components other than the largest one (by size, ties by smallest camera index; with
    `label` from component_labels the largest has label 0) take turns; each turn adds that
    component's highest-scoring candidate pair with exactly one camera in it (score > 0 only,
    ties by pair). Returns [] when the graph is connected."""
    if r <= 0:
        return []
    groups = {}
    for k, l in enumerate(label):
        groups.setdefault(int(l), []).append(k)
    if len(groups) <= 1:
        return []
    order = sorted(groups, key=lambda l: (-len(groups[l]), min(groups[l])))
    queues = {}
    for l in order[1:]:
        q = [p for p in cands if (label[p[0]] == l) != (label[p[1]] == l) and score(p) > 0]
        queues[l] = sorted(q, key=lambda p: (-score(p), p))
    picked, seen = [], set()
    while len(picked) < r and any(queues.values()):
        for l in order[1:]:
            q = queues[l]
            while q and q[0] in seen:
                q.pop(0)
            if q and len(picked) < r:
                p = q.pop(0)
                seen.add(p)
                picked.append(p)
    return picked


def crosses_components(label: np.ndarray, pairs) -> bool:
    return any(label[i] != label[j] for i, j in pairs)


# ----------------------------------------------------------------------------- selectors

def ff_overlap_pi3(scene: Scene) -> np.ndarray:
    """o_ij from π³ alone (π³ poses and depth), symmetric."""
    N = scene.N
    o = np.zeros((N, N))
    for i in range(N):
        Xw = (scene.ff_cam[i] - scene.pi3_t[i]) @ scene.pi3_R[i]
        for j in range(N):
            if i == j:
                continue
            Xc = Xw @ scene.pi3_R[j].T + scene.pi3_t[j]
            im = scene.images[j]
            z = Xc[:, 2]
            ok = z > 1e-6
            u = im["f"] * Xc[:, 0] / np.where(ok, z, 1) + im["cx"]
            v = im["f"] * Xc[:, 1] / np.where(ok, z, 1) + im["cy"]
            ok &= (u >= 0) & (u < im["w"]) & (v >= 0) & (v < im["h"])
            ok[ok] &= z[ok] <= 1.15 * scene.depth_at(j, u[ok], v[ok])
            o[i, j] = ok.mean()
    return 0.5 * (o + o.T)


def round_robin(score: np.ndarray, B: int) -> list:
    N = len(score)
    order = [[int(p) for p in np.argsort(-score[i], kind="stable") if p != i] for i in range(N)]
    sel, out = set(), []
    for r in range(N - 1):
        cand = sorted(((score[i, order[i][r]], i, order[i][r]) for i in range(N)), key=lambda x: (-x[0], x[1]))
        for _, i, p in cand:
            e = (min(i, p), max(i, p))
            if e not in sel:
                sel.add(e)
                out.append(e)
                if len(out) == B:
                    return out
    return out


def max_spanning_tree(w: np.ndarray) -> list:
    N = len(w)
    w = w + 1e-6
    inT = np.zeros(N, bool)
    inT[0] = True
    best, par = w[0].copy(), np.zeros(N, int)
    edges = []
    for _ in range(N - 1):
        cand = np.where(inT, -np.inf, best)
        j = int(np.argmax(cand))
        edges.append((min(j, par[j]), max(j, par[j])))
        inT[j] = True
        upd = (w[j] > best) & ~inT
        best[upd], par[upd] = w[j][upd], j
    return edges


# ----------------------------------------------------------------------------- driver

def closed_loop(scene: Scene, kind: str, ov: np.ndarray, work: Path, res: dict, log) -> None:
    levels = sorted(set(scene.budgets.values()))
    sel = set(max_spanning_tree(ov))
    rnd = 0
    rounds = []
    while True:
        t0 = time.perf_counter()
        ev = run_mapper(scene, sel, work / f"{kind}_r{rnd}")
        for f, B in scene.budgets.items():
            if B == len(sel):
                res[f"{kind}@{f}"] = ev
        log(f"{kind} round {rnd}: {len(sel)} pairs AUC@5 {ev['auc5']:.3f} reg {ev['num_registered']}/{scene.N}")
        nxt = [L for L in levels if L > len(sel)]
        if not nxt:
            break
        t1 = time.perf_counter()
        st = State(scene, work / f"{kind}_r{rnd}", sel)
        cands = [p for p in scene.all_pairs if p not in sel]
        info = {"round": rnd, "num_pairs": len(sel), "flagged": st.flagged,
                "num_registered": int(st.registered.sum()), "unconstrained": st.unconstrained,
                "num_components": st.num_components}
        if kind == "IGPS" or rnd == 0:
            Dp, nhat, coef = st.predicted_blocks(cands, ov)
            info["inlier_regression"] = list(map(float, coef))
        if kind == "ORACLE" or rnd == 0:
            Do, ninl = st.oracle_blocks(cands)
        if rnd == 0:
            gp, go = gains(st.Sig, cands, Dp), gains(st.Sig, cands, Do)
            info["spearman_gain"] = float(spearmanr(gp, go).statistic)
            info["spearman_inliers"] = float(spearmanr([nhat[p] for p in cands], [ninl[p] for p in cands]).statistic)
            info["spearman_overlap_vs_oracle_gain"] = float(spearmanr([ov[p] for p in cands], go).statistic)
        D = Dp if kind == "IGPS" else Do
        k = min(nxt[0] - len(sel), max(math.ceil(scene.N / 2), math.ceil(0.25 * len(sel))))
        sel |= set(greedy_batch(st.Sig, cands, D, k))
        info["select_seconds"] = time.perf_counter() - t1
        info["mapper_seconds"] = ev["mapper_seconds"]
        rounds.append(info)
        rnd += 1
    res[f"{kind}_rounds"] = rounds


# Round-2 closed-loop arms (PILOT.md, Amendment B). gain: predicted (π³) or oracle (real
# matches) Fisher blocks; bridge: score of the connectivity reservation (None: off); warm:
# warm-started / re-anchored mapping instead of re-mapping from the π³ poses every round.
ARMS2 = {
    "IGPS2": dict(gain="pred", bridge="ov", warm=True),      # primary
    "IGPS2B": dict(gain="pred", bridge="ov", warm=False),    # ablation: (a) only
    "IGPS2W": dict(gain="pred", bridge=None, warm=True),     # ablation: (b) only
    "IGPS2R": dict(gain="pred", bridge="ret", warm=True),    # exploratory: retrieval bridge score
    "ORACLE2": dict(gain="oracle", bridge="matches", warm=True),
}
BRIDGE_FRAC = 1.0 / 3.0


def split_seed(name: str) -> tuple[str, int]:
    if "_s" in name:
        base, s = name.rsplit("_s", 1)
        return base, int(s)
    return name, 0


def closed_loop2(scene: Scene, name: str, ov: np.ndarray, work: Path, res: dict, log,
                 max_frac: float = 1.0) -> None:
    """Round-2 closed loop of arm `name` (ARMS2 key, optionally with a _s<seed> suffix), run up
    to the budget levels f <= max_frac (stopping early does not change the earlier rounds)."""
    base, seed = split_seed(name)
    cfg = ARMS2[base]
    levels = sorted(set(B for f, B in scene.budgets.items() if f <= max_frac + 1e-9))
    sel = set(max_spanning_tree(ov))
    rnd = 0
    rounds = []
    mode = "cold"
    prev = None
    scored = set()  # pairs whose bridge score was looked up (charged for "ret")
    if cfg["bridge"] == "ov":
        bscore = lambda p: ov[p]  # noqa: E731
    elif cfg["bridge"] == "ret":
        bscore = lambda p: (scored.add(p), scene.ret_score[p])[1]  # noqa: E731
    elif cfg["bridge"] == "matches":
        bscore = lambda p: len(scene.matches.get(p, ()))  # noqa: E731
    else:
        bscore = None
    while True:
        out = work / f"{name}_r{rnd}"
        if not cfg["warm"]:
            ev = run_mapper(scene, sel, out, seed=seed)
        elif mode == "cold":
            ev = run_mapper(scene, sel, out, seed=seed, save_verified=True)
        elif mode == "warm":
            ev = run_mapper(scene, sel, out, seed=seed, warm=prev, cache=prev / "verified.bin",
                            save_verified=True)
        else:  # re-anchor: shrinking-gate schedule from the current poses
            ev = run_mapper(scene, sel, out, seed=seed, init_poses=anchor, cache=prev / "verified.bin",
                            save_verified=True)
        ev["mode"] = mode
        # disk: a model is needed until the next round has been mapped from it. Keep the models
        # at budget levels of the seed-0 IGPS2 / ORACLE2 runs; drop the others (stats/log stay).
        if rnd > 0:
            keep = seed == 0 and base in ("IGPS2", "ORACLE2") and prev_n in scene.budgets.values()
            if not keep:
                for fn in ("images.txt", "points3D.txt"):
                    (work / f"{name}_r{rnd - 1}" / fn).unlink(missing_ok=True)
        prev_n = len(sel)
        for f, B in scene.budgets.items():
            if B == len(sel) and f <= max_frac + 1e-9:
                res[f"{name}@{f}"] = ev
        log(f"{name} round {rnd} ({mode}): {len(sel)} pairs AUC@5 {ev['auc5']:.3f} reg {ev['num_registered']}/{scene.N}"
            f" {ev['mapper_seconds']:.1f}s")
        nxt = [L for L in levels if L > len(sel)]
        if not nxt:
            break
        t1 = time.perf_counter()
        st = State(scene, out, sel)
        cands = [p for p in scene.all_pairs if p not in sel]
        info = {"round": rnd, "num_pairs": len(sel), "flagged": st.flagged, "mode": mode,
                "num_registered": int(st.registered.sum()), "unconstrained": st.unconstrained,
                "num_components": st.num_components,
                "num_singletons": int(st.label.max() + 1 - st.num_components)}
        if cfg["gain"] == "pred" or rnd == 0:
            Dp, nhat, coef = st.predicted_blocks(cands, ov)
            info["inlier_regression"] = list(map(float, coef))
        if cfg["gain"] == "oracle" or rnd == 0:
            Do, ninl = st.oracle_blocks(cands)
        if rnd == 0:
            gp, go = gains(st.Sig, cands, Dp), gains(st.Sig, cands, Do)
            info["spearman_gain"] = float(spearmanr(gp, go).statistic)
            info["spearman_inliers"] = float(spearmanr([nhat[p] for p in cands], [ninl[p] for p in cands]).statistic)
            info["spearman_overlap_vs_oracle_gain"] = float(spearmanr([ov[p] for p in cands], go).statistic)
        D = Dp if cfg["gain"] == "pred" else Do
        k = min(nxt[0] - len(sel), max(math.ceil(scene.N / 2), math.ceil(0.25 * len(sel))))
        forced = []
        if bscore is not None:
            n_before = len(scored)
            forced = bridge_pairs(st.label, cands, bscore, math.ceil(BRIDGE_FRAC * k))
            info["bridge_scored_new"] = len(scored) - n_before
        batch = greedy_batch(st.Sig, cands, D, k, forced=forced)
        info["bridge_pairs"] = [list(p) for p in forced]
        sel |= set(batch)
        if cfg["warm"]:
            prev = out
            if crosses_components(st.label, batch):
                mode = "reanchor"
                anchor = write_init_poses(scene, st.R, st.t, work / f"{name}_r{rnd + 1}_init")
            else:
                mode = "warm"
        info["select_seconds"] = time.perf_counter() - t1
        info["mapper_seconds"] = ev["mapper_seconds"]
        rounds.append(info)
        rnd += 1
    res[f"{name}_rounds"] = rounds
    res[f"{name}_scored_pairs"] = len(scored)


SEED_FRACS = (0.10, 0.20)  # budgets of the seed repeats of the open-loop selectors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--selectors", nargs="+", default=["EXH", "RET", "FFO", "IGPS", "ORACLE"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--work", type=Path, default=PREP / "runs")
    ap.add_argument("--max-frac", type=float, default=1.0, help="round-2 closed loops: last budget level")
    a = ap.parse_args()
    out_dir = ROOT / "results" / "igps" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.scenes:
        path = out_dir / f"{name}.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        scene = Scene(name, a.threads)
        work = a.work / name

        def log(msg):
            print(f"[{name}] {msg}", flush=True)

        t0 = time.perf_counter()
        ov = ff_overlap_pi3(scene) if scene.has_pi3 else None
        res.setdefault("meta", {}).update({"N": scene.N, "P": scene.P, "budgets": scene.budgets,
                                           "match_seconds_per_pair": scene.match_seconds_per_pair})
        if ov is not None:
            res["meta"]["ff_overlap_seconds"] = time.perf_counter() - t0
        for s in a.selectors:
            base, seed = split_seed(s)
            if base in ARMS2:
                if f"{s}_rounds" not in res:
                    closed_loop2(scene, s, ov, work, res, log, a.max_frac)
            elif s == "EXH2" or (base == "EXH" and seed):
                if f"{s}@1.0" not in res:
                    res[f"{s}@1.0"] = run_mapper(scene, set(scene.pair_order), work / s, seed=seed)
                    log(f"{s} AUC@5 {res[f'{s}@1.0']['auc5']:.3f} {res[f'{s}@1.0']['mapper_seconds']:.1f}s")
            elif base in ("RET", "FFO") and seed:
                score = scene.ret_score if base == "RET" else ov
                for f in SEED_FRACS:
                    if f"{s}@{f}" in res:
                        continue
                    B = scene.budgets[f]
                    res[f"{s}@{f}"] = run_mapper(scene, set(round_robin(score, B)), work / f"{s}_{f}", seed=seed)
                    log(f"{s}@{f}: {B} pairs AUC@5 {res[f'{s}@{f}']['auc5']:.3f}")
            elif s == "EXH":
                if "EXH@1.0" not in res:
                    res["EXH@1.0"] = run_mapper(scene, set(scene.pair_order), work / "EXH")
                    log(f"EXH AUC@5 {res['EXH@1.0']['auc5']:.3f}")
            elif s in ("RET", "FFO"):
                score = scene.ret_score if s == "RET" else ov
                for f, B in scene.budgets.items():
                    if f"{s}@{f}" in res:
                        continue
                    res[f"{s}@{f}"] = run_mapper(scene, set(round_robin(score, B)), work / f"{s}_{f}")
                    log(f"{s}@{f}: {B} pairs AUC@5 {res[f'{s}@{f}']['auc5']:.3f}")
                    path.write_text(json.dumps(res, indent=1))
            elif s in ("IGPS", "ORACLE"):
                if f"{s}_rounds" in res:
                    continue
                closed_loop(scene, s, ov, work, res, log)
            path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
