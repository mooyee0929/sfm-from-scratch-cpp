"""Scenes, ground truth, natural (stored) roll of each photo, and the 12-photo sets.

Rotation convention used everywhere in this pilot: an integer k in Z4 means
np.rot90(image, k), i.e. k x 90 degrees counter-clockwise. For the camera, turning the
image by k is a rotation about the optical axis, w2c R' = Rz(k) R, t' = Rz(k) t, with
Rz(1) = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] (x' = y, y' = -x in camera coordinates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import colmap_bin, eth3d

ETH3D_ROOT = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d")
M360_ROOT = Path.home() / "data/360_v2"
ETH3D_SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
                "playground", "relief", "relief_2", "terrace", "terrains"]
M360_SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
TNT_ROOT = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/tnt/TNT_GOF/TrainingSet")
TNT_SCENES = ["Barn", "Caterpillar", "Courthouse", "Ignatius", "Meetingroom", "Truck"]
DTU_ROOT = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/dtu")  # HF mirror turandai/gaussian-surfels-dtu
DTU_SCENES = [f"scan{i}" for i in (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)]

RZ1 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rz(k: int) -> np.ndarray:
    return np.linalg.matrix_power(RZ1, int(k) % 4)


@dataclass
class Scene:
    dataset: str
    name: str
    names: list[str]
    paths: list[Path]
    R: np.ndarray  # (N, 3, 3) w2c of the stored image
    t: np.ndarray  # (N, 3)
    upright: np.ndarray = field(default=None)  # (N,) k such that rot90(stored, k) is upright
    up_margin: np.ndarray = field(default=None)  # |in-plane up| (small = camera looks up/down)


def load_scene(dataset: str, name: str) -> Scene:
    if dataset == "eth3d":
        cams, frames, _ = eth3d.load_scene(ETH3D_ROOT / name)
        img_dir = ETH3D_ROOT / name / "images" / "dslr_images_undistorted"
    elif dataset == "tnt":
        frames = colmap_bin.read_images_bin(TNT_ROOT / name / "sparse" / "0" / "images.bin")
        img_dir = TNT_ROOT / name / "images"
    elif dataset == "dtu":
        return _load_dtu(name)
    else:
        frames = colmap_bin.read_images_bin(M360_ROOT / name / "sparse" / "0" / "images.bin")
        img_dir = M360_ROOT / name / "images_4"
    sc = Scene(dataset, name, [f.name for f in frames], [img_dir / f.name for f in frames],
               np.stack([f.R for f in frames]), np.stack([f.t for f in frames]))
    sc.upright, sc.up_margin = natural_roll(sc.R)
    return sc


def _load_dtu(name: str) -> Scene:
    """DTU (IDR/NeuS release): image/<000000>.png and cameras.npz with world_mat_<i> = K [R|t]."""
    import cv2

    d = DTU_ROOT / name
    cams = np.load(d / "cameras.npz")
    names = sorted(p.name for p in (d / "image").glob("*.png"))
    Rs, ts = [], []
    for n in names:
        K, R, C = cv2.decomposeProjectionMatrix(cams[f"world_mat_{int(Path(n).stem)}"][:3, :4])[:3]
        D = np.diag(np.sign(np.diag(K)))
        R = D @ R
        assert np.linalg.det(R) > 0
        C = C[:3, 0] / C[3, 0]
        Rs.append(R), ts.append(-R @ C)
    sc = Scene("dtu", name, names, [d / "image" / n for n in names], np.stack(Rs), np.stack(ts))
    sc.upright, sc.up_margin = natural_roll(sc.R)
    return sc


def natural_roll(R: np.ndarray, iters: int = 5):
    """Per camera, the k that makes rot90(stored, k) upright, from GT poses only.

    World 'up' is estimated as the mean camera up vector (-y axis) of the cameras judged
    upright, starting from all cameras (most photos are taken upright). Each camera's roll
    is the Z4 element that best aligns the projected world up with image up (0, -1).
    """
    k = np.zeros(len(R), int)
    for _ in range(iters):
        ups = np.einsum("nab,a->nb", R, np.array([0.0, -1.0, 0.0]))  # R^T (0,-1,0): camera up in world
        sel = k == 0
        g = ups[sel].mean(0)
        g /= np.linalg.norm(g)
        u = np.einsum("nab,b->na", R, g)  # world up in camera coordinates
        best = np.zeros(len(R), int)
        score = np.full(len(R), -np.inf)
        for kk in range(4):
            v = u @ rz(kk).T  # up direction after turning the image by kk
            s = -v[:, 1] / (np.linalg.norm(v[:, :2], axis=1) + 1e-12)
            better = s > score
            best[better], score[better] = kk, s[better]
        if np.array_equal(best, k):
            break
        k = best
    margin = np.linalg.norm(u[:, :2], axis=1)
    return k, margin


def make_sets(n: int, n_views: int = 12, n_sets: int = 3) -> list[list[int]]:
    """n_sets sets of n_views photos evenly spaced in capture (name) order, with offsets."""
    if n < n_views:
        return []
    sets = []
    for s in range(n_sets):
        off = s / n_sets
        idx = np.floor((np.arange(n_views) + off) * n / n_views).astype(int)
        idx = np.clip(idx, 0, n - 1)
        if len(set(idx.tolist())) == n_views and idx.tolist() not in sets:
            sets.append(idx.tolist())
    return sets
