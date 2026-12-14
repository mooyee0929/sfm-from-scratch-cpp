"""Phone demo: uncalibrated photos in, three reconstructions and their agreement out.

There is no ground truth for a phone capture, so the pipelines are compared with
each other: our incremental SfM (fast config), the hybrid (π³ poses + our global
BA) and COLMAP 4 through pycolmap.

  python scripts/phone_demo.py prepare SRC DST [--max-size 1600]
      Downscaled copies of the photos. Only the camera EXIF tags are kept
      (make, model, orientation, focal length, 35 mm equivalent), so GPS and
      other metadata never leave the original files. FocalLengthIn35mmFilm is
      relative to the image width, so it stays valid after resizing; the focal
      length in pixels of the copies is written to DST/focal.json.
  python scripts/phone_demo.py colmap IMAGES OUT [--threads 8]
      COLMAP 4 (pycolmap): SIFT at the same size and feature cap as ours,
      exhaustive matching, incremental mapper. One shared SIMPLE_RADIAL camera
      whose focal starts at the same EXIF prior ours uses, refined in BA.
  python scripts/phone_demo.py compare --model NAME=DIR ... --ref NAME --out JSON
      Registered images, points, reprojection error, focal, and agreement of
      every model with the reference: per-image rotation and camera-centre
      differences after a similarity (Umeyama) alignment, and pairwise relative
      rotation and translation-direction differences (alignment-free).
  python scripts/phone_demo.py undistort MODEL IMAGES OUT
      COLMAP's undistorter: OUT/images (PINHOLE, undistorted), OUT/sparse/0
      (text), plus OUT/images_2 at half size, the scene layout a 3DGS trainer reads.
  python scripts/phone_demo.py strip IMAGES OUT --names A B C ...
      A small row of input photos for the README (no EXIF).
  python scripts/phone_demo.py stamp STATS T0 T1 [--frontend STATS] [--pi3 PI3_STATS]
      Adds the measured end-to-end wall time to a run's stats.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sfm_py.colmap import read_cameras_text, read_images_text  # noqa: E402
from sfm_py.metrics import pairwise_errors, pose_auc, rotation_angle_deg, umeyama, vector_angle_deg  # noqa: E402
from sfm_py.metrics import relative_pose  # noqa: E402

# EXIF tags copied to the downscaled images; everything else (GPS, maker notes, ...) is dropped.
IFD0_KEEP = {0x010F: "Make", 0x0110: "Model", 0x0112: "Orientation"}
EXIF_KEEP = {0x920A: "FocalLength", 0xA405: "FocalLengthIn35mmFilm", 0xA433: "LensMake",
             0xA434: "LensModel"}


def cmd_prepare(a) -> None:
    from PIL import Image

    a.dst.mkdir(parents=True, exist_ok=True)
    srcs = sorted(p for p in a.src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    info = {}
    for p in srcs:
        with Image.open(p) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
            if exif.get(0x0112, 1) != 1:
                raise ValueError(f"{p.name}: EXIF orientation {exif.get(0x0112)} is not handled")
            w0, h0 = im.size
            s = min(1.0, a.max_size / max(w0, h0))
            w, h = round(w0 * s), round(h0 * s)
            im.draft("RGB", (w, h))  # JPEG: decode at the smallest DCT scale still >= the target
            small = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        out_exif = Image.Exif()
        for tag in IFD0_KEEP:
            if tag in exif:
                out_exif[tag] = exif[tag]
        out_sub = out_exif.get_ifd(0x8769)
        for tag in EXIF_KEEP:
            if tag in sub:
                out_sub[tag] = sub[tag]
        small.save(a.dst / p.name, quality=95, exif=out_exif.tobytes())
        f35 = float(sub.get(0xA405, 0) or 0)
        info[p.name] = {"original_size": [w0, h0], "size": [w, h],
                        "focal_mm": float(sub.get(0x920A, 0) or 0), "focal_35mm": f35,
                        # same rule as sfm_py.frontend.exif_focal_px: f35 / 36 mm * image width
                        "focal_px": f35 / 36.0 * max(w, h) if f35 else 0.0}
    (a.dst / "focal.json").write_text(json.dumps(info, indent=2))
    f = sorted({round(v["focal_px"], 3) for v in info.values()})
    print(f"wrote {len(info)} images to {a.dst}, focal prior {f} px")


def cmd_colmap(a) -> None:
    import pycolmap
    from PIL import Image

    from sfm_py.frontend import exif_focal_px

    out = a.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names = sorted(p.name for p in a.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    with Image.open(a.images / names[0]) as im:
        w, h = im.size
    f = exif_focal_px(a.images / names[0], w, h)
    db = out / "database.db"
    fe = pycolmap.FeatureExtractionOptions()
    fe.max_image_size = 1600
    fe.num_threads = a.threads
    fe.sift.max_num_features = 12000
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.camera_params = f"{f},{w / 2},{h / 2},0"
    t0 = time.perf_counter()
    pycolmap.extract_features(db, a.images, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=fe, device=pycolmap.Device.cpu)
    t1 = time.perf_counter()
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = a.threads
    pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    t2 = time.perf_counter()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = a.threads
    opts.multiple_models = True  # default: keep trying other initial pairs; we keep the largest model
    recs = pycolmap.incremental_mapping(db, a.images, out / "sparse", opts)
    t3 = time.perf_counter()
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    model = out / "model"
    model.mkdir()
    best.write_text(str(model))
    obs = sum(p.track.length() for p in best.points3D.values())
    stats = {"num_images": len(names), "num_registered": best.num_reg_images(),
             "num_points": best.num_points3D(), "mean_reproj_error_px": best.compute_mean_reprojection_error(),
             "mean_track_length": obs / max(1, best.num_points3D()), "num_models": len(recs),
             "focal_prior_px": f, "seconds_extract": t1 - t0, "seconds_match": t2 - t1,
             "seconds_mapper": t3 - t2, "wall_seconds": t3 - t0, "threads": a.threads,
             "pycolmap": pycolmap.__version__}
    (model / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


def load_model(d: Path) -> dict:
    cams = read_cameras_text(d / "cameras.txt")
    imgs = read_images_text(d / "images.txt")
    poses = {im.name: (im.R, im.tvec) for im in imgs.values()}
    focal = [cams[im.camera_id].params[0] for im in imgs.values()]
    stats = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
    return {"poses": poses, "focal": float(np.median(focal)), "models": sorted({c.model for c in cams.values()}),
            "k1": float(np.median([cams[im.camera_id].params[3] for im in imgs.values()]))
            if all(len(cams[im.camera_id].params) > 3 for im in imgs.values()) else None,
            "stats": stats}


def agreement(ref: dict, est: dict) -> dict:
    """Differences of est to ref on their common images (ref plays the role of ground truth)."""
    common = sorted(set(ref) & set(est))
    if len(common) < 3:
        return {"num_common": len(common)}
    cr = np.stack([-ref[n][0].T @ ref[n][1] for n in common])
    ce = np.stack([-est[n][0].T @ est[n][1] for n in common])
    s, R, t = umeyama(ce, cr)
    # est world -> ref world: x_ref = s R x_est + t, so the aligned world->camera rotation is R_est R^T.
    rot = np.array([rotation_angle_deg(ref[n][0], est[n][0] @ R.T) for n in common])
    cerr = np.linalg.norm((s * (R @ ce.T)).T + t - cr, axis=1)
    scale = np.median(np.linalg.norm(cr - cr.mean(0), axis=1))  # median camera distance to the centroid
    # Pairwise, alignment-free (the quantities pose AUC is computed from).
    prot, ptra = [], []
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            Rr, tr = relative_pose(*ref[common[i]], *ref[common[j]])
            Re, te = relative_pose(*est[common[i]], *est[common[j]])
            prot.append(rotation_angle_deg(Rr, Re))
            ptra.append(vector_angle_deg(tr, te))
    prot, ptra = np.array(prot), np.array(ptra)
    errs = pairwise_errors({n: ref[n] for n in common}, {n: est[n] for n in common})
    auc5, auc10 = pose_auc(errs, (5.0, 10.0))
    return {
        "num_common": len(common),
        "aligned_rotation_deg": {"median": float(np.median(rot)), "mean": float(rot.mean()), "max": float(rot.max())},
        "aligned_center_rel": {"median": float(np.median(cerr) / scale), "max": float(cerr.max() / scale)},
        "pair_rotation_deg": {"median": float(np.median(prot)), "max": float(prot.max())},
        "pair_translation_dir_deg": {"median": float(np.median(ptra)), "p90": float(np.percentile(ptra, 90)),
                                     "max": float(ptra.max())},
        "auc5_vs_ref": auc5, "auc10_vs_ref": auc10,
    }


def cmd_compare(a) -> None:
    models = {}
    for spec in a.model:
        name, d = spec.split("=", 1)
        models[name] = load_model(Path(d))
    res = {"reference": a.ref, "pipelines": {}, "agreement": {}}
    for name, m in models.items():
        st = m["stats"]
        res["pipelines"][name] = {
            "num_images": st.get("num_images"), "num_registered": len(m["poses"]),
            "num_points": st.get("num_points"), "mean_reproj_error_px": st.get("mean_reproj_error_px"),
            "mean_track_length": st.get("mean_track_length"), "focal_px": m["focal"], "k1": m["k1"],
            "camera_models": m["models"], "stats": st}
    names = list(models)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            # The reference (if any) is always the first of the pair.
            r, e = (y, x) if y == a.ref else (x, y)
            res["agreement"][f"{e} vs {r}"] = agreement(models[r]["poses"], models[e]["poses"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    for k, v in res["pipelines"].items():
        print(f"{k:10s} {v['num_registered']}/{v['num_images']} images, {v['num_points']} points, "
              f"reproj {v['mean_reproj_error_px']}, f {v['focal_px']:.1f}")
    for k, v in res["agreement"].items():
        if "aligned_rotation_deg" in v:
            print(f"{k:22s} rot {v['aligned_rotation_deg']['median']:.3f} deg (max {v['aligned_rotation_deg']['max']:.3f}), "
                  f"pair tdir {v['pair_translation_dir_deg']['median']:.3f} deg "
                  f"(max {v['pair_translation_dir_deg']['max']:.3f}), centre {100 * v['aligned_center_rel']['median']:.2f}%")


def cmd_undistort(a) -> None:
    import pycolmap
    from PIL import Image

    tmp = a.out / "_undistort"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "_in").mkdir(parents=True)
    pycolmap.Reconstruction(str(a.model)).write_binary(str(tmp / "_in"))
    pycolmap.undistort_images(str(tmp / "out"), str(tmp / "_in"), str(a.images), output_type="COLMAP")
    for sub in ("images", "sparse/0", "images_2"):
        if (a.out / sub).exists():
            shutil.rmtree(a.out / sub)
    shutil.move(str(tmp / "out" / "images"), str(a.out / "images"))
    (a.out / "sparse" / "0").mkdir(parents=True)
    pycolmap.Reconstruction(str(tmp / "out" / "sparse")).write_text(str(a.out / "sparse" / "0"))
    shutil.rmtree(tmp)
    (a.out / "images_2").mkdir()
    for p in sorted((a.out / "images").iterdir()):
        with Image.open(p) as im:
            im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS).save(
                a.out / "images_2" / p.name, quality=95)
    cams = read_cameras_text(a.out / "sparse" / "0" / "cameras.txt")
    print(f"undistorted into {a.out}: " + ", ".join(f"{c.model} {c.width}x{c.height} {c.params}" for c in cams.values()))


def cmd_strip(a) -> None:
    from PIL import Image

    tiles = []
    for n in a.names:
        with Image.open(a.images / n) as im:
            im = im.convert("RGB")
            tiles.append(im.resize((a.tile_width, round(im.height * a.tile_width / im.width)),
                                   Image.Resampling.LANCZOS))
    gap = 6
    W = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    H = max(t.height for t in tiles)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + gap
    a.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(a.out, quality=82, optimize=True, progressive=True)  # no exif= argument: no metadata
    print(f"wrote {a.out} {W}x{H}, {a.out.stat().st_size / 1e3:.0f} kB")


def cmd_stamp(a) -> None:
    """Adds the measured wall time to a stats.json. For a mapper-only run that reuses another
    run's features, the end-to-end time also counts that front-end (and π³, for the hybrid)."""
    s = json.loads(a.stats.read_text())
    s["mapper_wall_seconds" if (a.frontend or a.pi3) else "run_wall_seconds"] = a.t1 - a.t0
    total = a.t1 - a.t0
    if a.frontend:
        s["frontend_seconds_reused"] = json.loads(a.frontend.read_text())["seconds_frontend"]
        total += s["frontend_seconds_reused"]
    if a.pi3:
        s["pi3"] = json.loads(a.pi3.read_text())
        total += s["pi3"]["model_load_seconds"] + s["pi3"]["load_seconds"] + s["pi3"]["inference_seconds"]
    s["wall_seconds"] = total
    s["threads"] = a.threads
    a.stats.write_text(json.dumps(s, indent=2))
    print(f"{a.stats.parent.name}: {total:.1f} s end to end")


def cmd_choose(a) -> None:
    """Prints the candidate with the most registered images, ties broken by reprojection error."""
    p = json.loads(a.compare.read_text())["pipelines"]
    print(min(a.names, key=lambda n: (-p[n]["num_registered"], p[n]["mean_reproj_error_px"])))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--max-size", type=int, default=1600)
    p = sub.add_parser("colmap")
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("compare")
    p.add_argument("--model", action="append", required=True, help="NAME=DIR (COLMAP text model)")
    p.add_argument("--ref", default=None)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("undistort")
    p.add_argument("model", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("strip")
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--tile-width", type=int, default=240)
    p = sub.add_parser("stamp")
    p.add_argument("stats", type=Path)
    p.add_argument("t0", type=float)
    p.add_argument("t1", type=float)
    p.add_argument("--frontend", type=Path, default=None, help="stats.json whose front-end was reused")
    p.add_argument("--pi3", type=Path, default=None, help="pi3_stats.json of the initial poses")
    p.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("choose")
    p.add_argument("compare", type=Path)
    p.add_argument("names", nargs="+")
    a = ap.parse_args()
    {"choose": cmd_choose, "stamp": cmd_stamp, "prepare": cmd_prepare, "colmap": cmd_colmap, "compare": cmd_compare,
     "undistort": cmd_undistort, "strip": cmd_strip}[a.cmd](a)


if __name__ == "__main__":
    main()
