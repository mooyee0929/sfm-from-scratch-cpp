"""ETH3D high-res multi-view evaluation: ours vs COLMAP (pycolmap) on the same images.

Both pipelines get the ground-truth intrinsics (undistorted PINHOLE cameras),
images downscaled to 1600 px for feature extraction, at most 12k SIFT features and
exhaustive matching, and keep intrinsics fixed. Poses are compared with the
ETH3D ground truth through pairwise relative pose AUC@5/10 deg and the camera
centre error after a similarity alignment.

  python scripts/eval_eth3d.py --scenes pipes meadow ... [--skip-colmap]
Writes results/eth3d.json (merged with existing entries).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sfm_py.colmap import read_cameras_text, read_images_text, read_points3d_count  # noqa: E402
from sfm_py.metrics import center_errors, pairwise_errors, pose_auc  # noqa: E402


def load_poses(model_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    imgs = read_images_text(model_dir / "images.txt")
    return {im.name: (im.R, im.tvec) for im in imgs.values()}


def evaluate(gt_dir: Path, model_dir: Path) -> dict:
    gt = load_poses(gt_dir)
    est = load_poses(model_dir) if (model_dir / "images.txt").exists() else {}
    est = {k: v for k, v in est.items() if k in gt}
    errs = pairwise_errors(gt, est)
    auc5, auc10 = pose_auc(errs, (5.0, 10.0))
    gc = {k: -R.T @ t for k, (R, t) in gt.items()}
    ec = {k: -R.T @ t for k, (R, t) in est.items()}
    ce = center_errors(gc, ec)
    return {
        "num_gt_images": len(gt),
        "num_registered": len(est),
        "num_points": read_points3d_count(model_dir / "points3D.txt"),
        "auc5": auc5,
        "auc10": auc10,
        "median_pair_error_deg": float(np.median(errs)) if len(errs) else None,
        "median_center_error_m": float(np.median(ce)) if len(ce) else None,
        "mean_center_error_m": float(np.mean(ce)) if len(ce) else None,
    }


def run_ours(scene_dir: Path, out: Path, threads: int, uncalibrated: bool = False) -> dict:
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, SFM_PYTHON=sys.executable)
    cmd = [str(ROOT / "build" / "sfm"), "reconstruct", str(scene_dir / "images"), "-o", str(out),
           "--threads", str(threads)]
    if uncalibrated:
        cmd += ["--refine-intrinsics"]
    else:
        cmd += ["--calibration", str(scene_dir / "dslr_calibration_undistorted")]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (out / "log.txt").write_text(proc.stdout + "\n" + proc.stderr)
    stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    stats["wall_seconds"] = wall
    stats["returncode"] = proc.returncode
    return stats


def focal_errors(gt_dir: Path, model_dir: Path) -> dict:
    """Relative error of the recovered focal length per camera of the model.

    Each model camera is matched to the ground-truth camera of its images; the
    ground-truth fx is scaled to the model camera's (resized) width."""
    gt_cams = read_cameras_text(gt_dir / "cameras.txt")
    gt_imgs = {im.name: im for im in read_images_text(gt_dir / "images.txt").values()}
    cams = read_cameras_text(model_dir / "cameras.txt")
    imgs = read_images_text(model_dir / "images.txt")
    errs = []
    for cid, cam in cams.items():
        names = [im.name for im in imgs.values() if im.camera_id == cid and im.name in gt_imgs]
        if not names:
            continue
        g = gt_cams[gt_imgs[names[0]].camera_id]
        f_gt = g.params[0] * cam.width / g.width
        errs.append(abs(cam.params[0] - f_gt) / f_gt)
    return {"max_rel_focal_error": max(errs) if errs else None,
            "mean_rel_focal_error": float(np.mean(errs)) if errs else None,
            "num_cameras": len(errs)}


def run_colmap(scene_dir: Path, out: Path, threads: int) -> dict:
    import pycolmap

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    calib = scene_dir / "dslr_calibration_undistorted"
    cams = read_cameras_text(calib / "cameras.txt")
    gt_imgs = read_images_text(calib / "images.txt")
    db = out / "database.db"
    fe = pycolmap.FeatureExtractionOptions()
    fe.max_image_size = 1600
    fe.num_threads = threads
    fe.sift.max_num_features = 12000
    t0 = time.perf_counter()
    # One extraction call per ground-truth camera, so that every physical
    # camera gets its own (fixed) PINHOLE intrinsics, as in our pipeline.
    for cam_id, cam in sorted(cams.items()):
        assert cam.model == "PINHOLE", f"unsupported calibration model {cam.model}"
        names = sorted(im.name for im in gt_imgs.values() if im.camera_id == cam_id)
        if not names:
            continue
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "PINHOLE"
        reader.camera_params = ",".join(str(p) for p in cam.params)
        pycolmap.extract_features(db, scene_dir / "images", image_names=names,
                                  camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                                  extraction_options=fe, device=pycolmap.Device.cpu)
    t1 = time.perf_counter()
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = threads
    pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    t2 = time.perf_counter()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    # COLMAP default: if the first initial pair yields a tiny model, the mapper
    # tries further pairs; we keep the model with the most registered images.
    opts.multiple_models = True
    recs = pycolmap.incremental_mapping(db, scene_dir / "images", out / "sparse", opts)
    t3 = time.perf_counter()
    best = None
    if recs:
        best = max(recs.values(), key=lambda r: r.num_reg_images())
        model_dir = out / "model"
        model_dir.mkdir()
        best.write_text(str(model_dir))
    return {"extract_seconds": t1 - t0, "match_seconds": t2 - t1, "mapper_seconds": t3 - t2,
            "wall_seconds": t3 - t0, "num_models": len(recs) if recs else 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "eth3d")
    ap.add_argument("--work", type=Path, default=ROOT / "work" / "eth3d")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "eth3d.json")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-colmap", action="store_true")
    ap.add_argument("--skip-ours", action="store_true")
    ap.add_argument("--uncalibrated", action="store_true",
                    help="run only ours without calibration (focal search + intrinsics refinement); "
                         "default output results/eth3d_uncalibrated.json")
    args = ap.parse_args()

    scenes = args.scenes or sorted(p.name for p in args.data.iterdir() if p.is_dir())
    if args.uncalibrated:
        args.skip_colmap = True
        if args.out == ap.get_default("out"):
            args.out = ROOT / "results" / "eth3d_uncalibrated.json"
    results = json.loads(args.out.read_text()) if args.out.exists() else {"scenes": {}}
    for scene in scenes:
        sd = args.data / scene
        gt_dir = sd / "dslr_calibration_undistorted"
        entry = results["scenes"].setdefault(scene, {})
        if args.uncalibrated:
            model = args.work / scene / "ours_uncalibrated"
            stats = run_ours(sd, model, args.threads, uncalibrated=True)
            ev = evaluate(gt_dir, model)
            if (model / "cameras.txt").exists():
                ev.update(focal_errors(gt_dir, model))
            entry["ours_uncalibrated"] = {"run": stats, "eval": ev}
            print(scene, "ours_uncalibrated", ev, flush=True)
        elif not args.skip_ours:
            stats = run_ours(sd, args.work / scene / "ours", args.threads)
            entry["ours"] = {"run": stats, "eval": evaluate(gt_dir, args.work / scene / "ours")}
            print(scene, "ours", entry["ours"]["eval"], flush=True)
        if not args.skip_colmap:
            stats = run_colmap(sd, args.work / scene / "colmap", args.threads)
            entry["colmap"] = {"run": stats,
                               "eval": evaluate(gt_dir, args.work / scene / "colmap" / "model")}
            print(scene, "colmap", entry["colmap"]["eval"], flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    try:
        import pycolmap
        results["meta"] = {"pycolmap_version": pycolmap.__version__}
    except ImportError:
        pass
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
