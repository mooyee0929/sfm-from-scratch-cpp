"""Camera poses of all images of a scene from one π³ forward pass, as a COLMAP text model.

The model is the input of `sfm map --init-poses` (the hybrid pipeline): SIFT
tracks and our bundle adjuster then refine these poses globally instead of
growing a model image by image.

  python scripts/feedforward_poses.py --data DATA --work WORK --scenes pipes meadow ...

reads DATA/<scene>/{images,dslr_calibration_undistorted} and writes
WORK/<scene>/pi3_poses/. The model is loaded once for all scenes.

  python scripts/feedforward_poses.py --images DIR --out OUT

does the same for one folder of images without calibration (e.g. phone photos):
every image in DIR, sorted by name; cameras.txt then holds a placeholder camera.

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
        im = Image.open(p)
        w0, h0 = im.size
        w = width
        h = max(14, int(round(width * h0 / w0 / 14)) * 14)
        im.draft("RGB", (2 * w, 2 * h))  # JPEG: decode at a reduced DCT scale, still >= 2x the target
        im = im.convert("RGB")
        im = im.resize((w, h), Image.Resampling.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0)
    return torch.stack(imgs)


def run_scene(model, images: Path, calibration: Path | None, out: Path, width: int) -> dict:
    import torch

    if calibration is not None:
        names = sorted(im.name for im in read_images_text(calibration / "images.txt").values())
    else:
        names = sorted(p.name for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    imgs = load_images([images / n for n in names], width).cuda()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):  # V100: no bf16
        pred = model(imgs[None])
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    c2w = pred["camera_poses"][0].double().cpu().numpy()
    w2c = np.linalg.inv(c2w)

    out.mkdir(parents=True, exist_ok=True)
    if calibration is not None:
        (out / "cameras.txt").write_text((calibration / "cameras.txt").read_text())
        camera_id = {im.name: im.camera_id for im in read_images_text(calibration / "images.txt").values()}
    else:
        # Placeholder intrinsics: the mapper takes them from features.bin, not from here.
        from PIL import Image

        with Image.open(images / names[0]) as im:
            w, h = im.size
        (out / "cameras.txt").write_text(f"1 SIMPLE_PINHOLE {w} {h} {1.2 * max(w, h)} {w / 2} {h / 2}\n")
        camera_id = {n: 1 for n in names}
    lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "#   (no 2D points)"]
    for k, n in enumerate(names):
        q = rotmat_to_quat(w2c[k, :3, :3])
        t = w2c[k, :3, 3]
        lines.append(f"{k + 1} {q[0]:.12g} {q[1]:.12g} {q[2]:.12g} {q[3]:.12g} "
                     f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {camera_id[n]} {n}")
        lines.append("")
    (out / "images.txt").write_text("\n".join(lines) + "\n")
    (out / "points3D.txt").write_text("# no points\n")
    return {"num_images": len(names), "input_size": list(imgs.shape[-2:]),
            "load_seconds": t1 - t0, "inference_seconds": t2 - t1,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
            "gpu": torch.cuda.get_device_name()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--scenes", nargs="+", default=[])
    ap.add_argument("--images", type=Path, default=None, help="one uncalibrated image folder")
    ap.add_argument("--out", type=Path, default=None, help="output model folder for --images")
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--out-name", default="pi3_poses", help="output dir name under WORK/<scene>")
    args = ap.parse_args()
    if (args.images is None) == (not args.scenes) or (args.images is not None and args.out is None):
        ap.error("give either --data/--work/--scenes or --images/--out")

    import torch
    from pi3.models.pi3 import Pi3

    t0 = time.perf_counter()
    model = Pi3.from_pretrained("yyfz233/Pi3").cuda().eval()
    torch.cuda.synchronize()
    model_load = time.perf_counter() - t0
    if args.images is not None:
        stats = run_scene(model, args.images, None, args.out, args.width)
        stats["model_load_seconds"] = model_load
        (args.out / "pi3_stats.json").write_text(json.dumps(stats, indent=2))
        print(args.images, stats, flush=True)
    for s in args.scenes:
        sd = args.data / s
        out = args.work / s / args.out_name
        stats = run_scene(model, sd / "images", sd / "dslr_calibration_undistorted", out, args.width)
        stats["model_load_seconds"] = model_load  # once per process, not per scene
        (out / "pi3_stats.json").write_text(json.dumps(stats, indent=2))
        print(s, stats, flush=True)


if __name__ == "__main__":
    main()
