"""Learned front-end: ALIKED keypoints + LightGlue matching on the GPU.

Writes the same binary feature file as sfm_py.frontend (SIFT), so the C++
mapper runs unchanged on it:

  python -m sfm_py.learned IMAGES -o features.bin --calibration DIR [--num-keypoints 8000]

Needs torch with CUDA and LightGlue (https://github.com/cvg/LightGlue,
Apache-2.0; cloned into third_party/LightGlue). The ALIKED weights are BSD-3-Clause
(https://github.com/Shiaoming/ALIKED), the ALIKED-LightGlue weights Apache-2.0.
Both are downloaded by torch.hub on first use.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .colmap import read_cameras_text, read_images_text
from .frontend import ImageFeatures, exif_focal_px, list_images, write_feature_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "LightGlue"))


def load_calibration(calibration: Path):
    cams = read_cameras_text(calibration / "cameras.txt")
    calib, group = {}, {}
    for im in read_images_text(calibration / "images.txt").values():
        c = cams[im.camera_id]
        group[im.name] = im.camera_id
        if c.model == "PINHOLE":
            calib[im.name] = tuple(c.params[:4])
        elif c.model == "SIMPLE_PINHOLE":
            f, cx, cy = c.params[:3]
            calib[im.name] = (f, f, cx, cy)
        else:
            raise ValueError(f"unsupported calibration model {c.model}")
    return calib, group


def unrotate(kp: np.ndarray, rot: int, w: int, h: int) -> np.ndarray:
    """Keypoints (pixel-centre origin) of the w x h image rotated by rot x 90 degrees
    counter-clockwise (np.rot90) -> coordinates in the upright image."""
    x, y = kp[:, 0], kp[:, 1]
    if rot == 0:
        return kp.copy()
    if rot == 1:
        return np.stack([w - 1 - y, x], 1)
    if rot == 2:
        return np.stack([w - 1 - x, h - 1 - y], 1)
    return np.stack([y, h - 1 - x], 1)


def image_rolls(n: int, edges: list[tuple[int, int, int, int]]) -> list[int]:
    """Roll r (multiples of 90 degrees) per image from pairwise relations: an edge
    (i, j, weight, k) says image j turned by k matches image i, i.e. r_j - r_i = k (mod 4).
    Edges are taken strongest first (maximum spanning forest); the first image of each
    connected component gets r = 0."""
    parent = list(range(n))
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, k in sorted(edges, key=lambda e: -e[2]):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            adj[i].append((j, k))
            adj[j].append((i, -k))
    roll = [-1] * n
    for s in range(n):
        if roll[s] >= 0:
            continue
        roll[s] = 0
        stack = [s]
        while stack:
            x = stack.pop()
            for y, k in adj[x]:
                if roll[y] < 0:
                    roll[y] = (roll[x] + k) % 4
                    stack.append(y)
    return roll


def _match(matcher, f0: dict, f1: dict) -> np.ndarray:
    r = matcher({"image0": f0, "image1": f1})
    return r["matches"][0].cpu().numpy().astype(np.uint32)


def _image_features(name: str, img: np.ndarray, sx: float, sy: float, scale: float, kp: np.ndarray,
                    calib, group: int, path: Path) -> ImageFeatures:
    h, w = img.shape[:2]
    xi = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
    colors = img[yi, xi, ::-1].copy()
    xy = kp + 0.5  # corner origin, as in the SIFT front-end
    if calib is not None:
        fx, fy, cx, cy = calib
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        if abs(fx - fy) > 1e-9:
            xy[:, 1] = cy + (xy[:, 1] - cy) * (fx / fy)
        focal = fx
    else:
        h0, w0 = round(h / sy), round(w / sx)
        focal = exif_focal_px(path, w0, h0) * scale
        cx, cy = w / 2.0, h / 2.0
    return ImageFeatures(name, w, h, focal, cx, cy, group, xy.astype(np.float32), colors.astype(np.uint8))


def run(image_dir: Path, out: Path, calibration: Path | None, max_size: int, num_keypoints: int,
        min_matches: int, rotations: bool = False, rotation_trigger: int = 200,
        rotation_min_matches: int = 100) -> dict:
    import torch
    from lightglue import ALIKED, LightGlue

    t0 = time.perf_counter()
    paths = {str(p.relative_to(image_dir)): p for p in list_images(image_dir)}
    if calibration is not None:
        calib, group = load_calibration(calibration)
        names = sorted(n for n in calib if n in paths)
    else:
        calib, group = {}, {}
        names = sorted(paths)
    device = torch.device("cuda")
    extractor = ALIKED(max_num_keypoints=num_keypoints, detection_threshold=-1).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)
    torch.cuda.synchronize()
    t_models = time.perf_counter()

    images = []     # per image: (resized BGR image, sx, sy, scale)
    lg_inputs = []  # per image: {rotation: LightGlue input dict}
    lg_kp = []      # per image: {rotation: (N, 2) keypoints in the upright image, pixel-centre origin}
    for n in names:
        img = cv2.imread(str(paths[n]), cv2.IMREAD_COLOR)
        h0, w0 = img.shape[:2]
        scale = min(1.0, max_size / max(h0, w0))
        if scale < 1.0:
            img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        inputs, kps = {}, {}
        for rot in (0, 1, 2, 3) if rotations else (0,):
            r = np.ascontiguousarray(np.rot90(img, rot))  # rot x 90 degrees counter-clockwise
            rgb = torch.from_numpy(r[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(device)
            with torch.no_grad():
                f = extractor.extract(rgb, resize=None)
            inputs[rot] = f
            kps[rot] = unrotate(f["keypoints"][0].cpu().numpy().astype(np.float32), rot, w, h)
        images.append((img, w / w0, h / h0, scale))
        lg_inputs.append(inputs)
        lg_kp.append(kps)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    # Matches of a pair refer to image i's upright keypoints and to one keypoint set of
    # image j: the upright set, or (test-time rotation) the set extracted from j rotated
    # by 90/180/270 degrees when that gives clearly more matches. Image j's keypoint list
    # is its upright set followed by the rotated sets in the order they are first used.
    candidates = []  # (i, j, matches, rotation of j)
    for i, j in itertools.combinations(range(len(names)), 2):
        with torch.no_grad():
            m = _match(matcher, lg_inputs[i][0], lg_inputs[j][0])
            best = 0
            if rotations and len(m) < rotation_trigger:
                for rot in (1, 2, 3):
                    mr = _match(matcher, lg_inputs[i][0], lg_inputs[j][rot])
                    if len(mr) >= max(2 * len(m), rotation_min_matches):
                        m, best = mr, rot
        if len(m) >= min_matches:
            candidates.append((i, j, m, best))
    num_dropped = 0
    if rotations:
        # Repetitive structure (a grid of windows) also matches a rotated view. Give every
        # image one roll from a maximum spanning forest of the strongest pairs, and drop
        # pairs whose rotation contradicts the rolls of their two images.
        roll = image_rolls(len(names), [(i, j, len(m), k) for i, j, m, k in candidates])
        kept = [c for c in candidates if (roll[c[1]] - roll[c[0]]) % 4 == c[3]]
        num_dropped = len(candidates) - len(kept)
        candidates = kept
    used = [[0] for _ in names]
    pairs = []
    num_rotated = 0
    for i, j, m, best in candidates:
        if best:
            num_rotated += 1
            if best not in used[j]:
                used[j].append(best)
            m = m.copy()
            m[:, 1] += sum(len(lg_kp[j][r]) for r in used[j][:used[j].index(best)])
        pairs.append((i, j, m))
    feats = [_image_features(n, *images[k], np.concatenate([lg_kp[k][r] for r in used[k]]),
                             calib.get(n), group.get(n, k), paths[n])
             for k, n in enumerate(names)]
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    write_feature_file(out, feats, pairs)
    n_pairs = len(feats) * (len(feats) - 1) // 2
    return {
        "num_images": len(feats),
        "mean_keypoints": float(np.mean([len(f.keypoints) for f in feats])) if feats else 0.0,
        "num_pairs_kept": len(pairs),
        "num_pairs_total": n_pairs,
        "model_load_seconds": t_models - t0,
        "extract_seconds": t1 - t_models,
        "match_seconds": t2 - t1,
        "matcher": "aliked+lightglue" + ("+rot" if rotations else ""),
        "num_rotated_pairs": num_rotated,
        "num_pairs_dropped_by_roll": num_dropped,
        "gpu": torch.cuda.get_device_name(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=None)
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--num-keypoints", type=int, default=8000)
    ap.add_argument("--min-matches", type=int, default=15)
    ap.add_argument("--rotations", action="store_true",
                    help="test-time rotation: also match against the image rotated by 90/180/270 degrees "
                         "when the upright match is weak (ALIKED and LightGlue are not rotation invariant)")
    ap.add_argument("--rotation-trigger", type=int, default=200,
                    help="try rotations when the upright match has fewer matches than this")
    a = ap.parse_args()
    stats = run(a.images, a.out, a.calibration, a.max_size, a.num_keypoints, a.min_matches,
                a.rotations, a.rotation_trigger)
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
