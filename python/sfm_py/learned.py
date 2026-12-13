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


def run(image_dir: Path, out: Path, calibration: Path | None, max_size: int, num_keypoints: int,
        min_matches: int) -> dict:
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

    feats: list[ImageFeatures] = []
    lg_inputs = []
    for k, n in enumerate(names):
        img = cv2.imread(str(paths[n]), cv2.IMREAD_COLOR)
        h0, w0 = img.shape[:2]
        scale = min(1.0, max_size / max(h0, w0))
        if scale < 1.0:
            img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        sx, sy = w / w0, h / h0
        rgb = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(device)
        with torch.no_grad():
            f = extractor.extract(rgb, resize=None)
        kp = f["keypoints"][0].cpu().numpy().astype(np.float32)  # pixel-centre origin
        xi = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
        colors = img[yi, xi, ::-1].copy()
        xy = kp + 0.5  # corner origin, as in the SIFT front-end
        if n in calib:
            fx, fy, cx, cy = calib[n]
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
            if abs(fx - fy) > 1e-9:
                xy[:, 1] = cy + (xy[:, 1] - cy) * (fx / fy)
            focal = fx
        else:
            focal = exif_focal_px(paths[n], w0, h0) * scale
            cx, cy = w / 2.0, h / 2.0
        feats.append(ImageFeatures(n, w, h, focal, cx, cy, group.get(n, k), xy,
                                   colors.astype(np.uint8)))
        lg_inputs.append(f)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    pairs = []
    for i, j in itertools.combinations(range(len(feats)), 2):
        with torch.no_grad():
            r = matcher({"image0": lg_inputs[i], "image1": lg_inputs[j]})
        m = r["matches"][0].cpu().numpy().astype(np.uint32)
        if len(m) >= min_matches:
            pairs.append((i, j, m))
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
        "matcher": "aliked+lightglue",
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
    a = ap.parse_args()
    stats = run(a.images, a.out, a.calibration, a.max_size, a.num_keypoints, a.min_matches)
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
