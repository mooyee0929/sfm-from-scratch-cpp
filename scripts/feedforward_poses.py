"""Camera poses of all images of a scene from one π³ forward pass, as a COLMAP text model.

The model is the input of `sfm map --init-poses` (the hybrid pipeline): SIFT
tracks and our bundle adjuster then refine these poses globally instead of
growing a model image by image.

  python scripts/feedforward_poses.py --images data/eth3d/pipes/images \
      --calibration data/eth3d/pipes/dslr_calibration_undistorted -o out/pipes_pi3

π³ (Wang et al. 2025, https://github.com/yyfz233/Pi3, code and weights
BSD-2-Clause) is cloned into third_party/Pi3. On a V100 it runs in fp16 (no
bf16). Only image names and poses are written; cameras.txt holds the ground
truth intrinsics, which the mapper reads from features.bin anyway.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "third_party" / "Pi3"))

from sfm_py.colmap import read_images_text  # noqa: E402


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def load_images(paths: list[Path], width: int):
    import torch
    from PIL import Image

    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w0, h0 = im.size
        w = width
        h = max(14, int(round(width * h0 / w0 / 14)) * 14)
        im = im.resize((w, h), Image.Resampling.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0)
    return torch.stack(imgs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True,
                    help="COLMAP model giving the image names (e.g. ETH3D dslr_calibration_undistorted)")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=518)
    args = ap.parse_args()

    import torch
    from pi3.models.pi3 import Pi3

    names = sorted(im.name for im in read_images_text(args.calibration / "images.txt").values())
    t0 = time.perf_counter()
    imgs = load_images([args.images / n for n in names], args.width).cuda()
    t1 = time.perf_counter()
    model = Pi3.from_pretrained("yyfz233/Pi3").cuda().eval()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):  # V100: no bf16
        pred = model(imgs[None])
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    c2w = pred["camera_poses"][0].double().cpu().numpy()
    w2c = np.linalg.inv(c2w)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cameras.txt").write_text((args.calibration / "cameras.txt").read_text())
    gt = {im.name: im for im in read_images_text(args.calibration / "images.txt").values()}
    lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "#   (no 2D points)"]
    for k, n in enumerate(names):
        q = rotmat_to_quat(w2c[k, :3, :3])
        t = w2c[k, :3, 3]
        lines.append(f"{k + 1} {q[0]:.12g} {q[1]:.12g} {q[2]:.12g} {q[3]:.12g} "
                     f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {gt[n].camera_id} {n}")
        lines.append("")
    (args.out / "images.txt").write_text("\n".join(lines) + "\n")
    (args.out / "points3D.txt").write_text("# no points\n")
    stats = {"num_images": len(names), "input_size": list(imgs.shape[-2:]),
             "load_seconds": t1 - t0, "model_load_seconds": t2 - t1, "inference_seconds": t3 - t2,
             "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
             "gpu": torch.cuda.get_device_name()}
    (args.out / "pi3_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
