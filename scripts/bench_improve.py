"""ETH3D benchmark for the improvement study: one named configuration per run.

Every configuration is a front-end setting plus a list of mapper options. A
configuration whose front-end matches an earlier one can reuse that run's
features.bin (mapper-only ablations), so only the mapper changes.

  python scripts/bench_improve.py --config blas [--scenes ...] [--data DIR] [--threads 8]
  python scripts/bench_improve.py --list

Writes results/improve/<config>.json: per scene the stage times (front-end
extraction and matching, mapper stages), the run statistics and the pose
evaluation of scripts/eval_eth3d.py.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

from eval_eth3d import evaluate, run_colmap  # noqa: E402

SFM_BIN = os.environ.get("SFM_BIN", str(ROOT / "build" / "sfm"))
SCRATCH_DATA = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d")

# name -> dict(frontend=[args] | reuse=<config>, mapper=[--opt key=value ...], note=str)
CONFIGS: dict[str, dict] = {
    "baseline": dict(frontend=["--matcher", "bf"], mapper=[],
                     note="the merged pipeline: OpenCV BFMatcher, default mapper"),
    "blas": dict(frontend=["--matcher", "blas"], mapper=[],
                 note="blocked-sgemm matcher (bit-identical matches), default mapper"),
    "colmap": dict(note="COLMAP 4 (pycolmap) CPU SIFT, exhaustive matching, incremental mapper"),
}
# COLMAP's multi-threaded matching and RANSAC are not deterministic: repeat it to show the spread.
for _r in (2, 3):
    CONFIGS[f"colmap_r{_r}"] = dict(note=f"COLMAP 4, repeat {_r} of the same run")


def add_config(name: str, reuse: str, mapper: list[str], note: str, init: str | None = None) -> None:
    # run_config clears WORK/<scene>/<name>, so a reused feature dir must have another name
    assert name != reuse, f"config {name} would delete the features it reuses"
    CONFIGS[name] = dict(reuse=reuse, mapper=mapper, note=note)
    if init:
        CONFIGS[name]["init"] = init


def opts(*kv: str) -> list[str]:
    out = []
    for x in kv:
        out += ["--opt", x]
    return out


# Mapper-only ablations on the SIFT (blas) features: one change at a time.
for _name, _o, _note in [
    ("msac", ["ransac_msac=1"], "MSAC scoring in two-view RANSAC"),
    ("lo", ["ransac_lo=1"], "LO-RANSAC in two-view RANSAC"),
    ("msac_lo", ["ransac_msac=1", "ransac_lo=1"], "MSAC + LO-RANSAC"),
    ("complete", ["complete_tracks=1"], "track completion"),
    ("merge", ["merge_tracks=1"], "track merging"),
    ("complete_merge", ["complete_tracks=1", "merge_tracks=1"], "track completion + merging"),
    ("tri1", ["tri_min_angle_deg=1.0"], "min triangulation angle 1.0 deg (default 1.5)"),
    ("tri2", ["tri_min_angle_deg=2.0"], "min triangulation angle 2.0 deg"),
    ("tri3", ["tri_min_angle_deg=3.0"], "min triangulation angle 3.0 deg"),
    ("loss_none", ["ba_huber_px=0"], "plain least squares in BA (default Huber 2 px)"),
    ("loss_huber1", ["ba_huber_px=1"], "Huber 1 px"),
    ("loss_cauchy", ["ba_cauchy=1"], "Cauchy, scale 2 px"),
    ("gba105", ["global_ba_growth=1.05"], "global BA when the model grew 5% (default 15%)"),
    ("gba130", ["global_ba_growth=1.3"], "global BA when the model grew 30%"),
    ("gba150", ["global_ba_growth=1.5"], "global BA when the model grew 50%"),
    ("lba5", ["local_ba_images=5"], "local BA over 5 images (default 8)"),
    ("lba12", ["local_ba_images=12"], "local BA over 12 images"),
    ("lba_it10", ["local_ba_iterations=10"], "10 local BA iterations (default 25)"),
    ("refine5", ["final_refinements=5", "final_change_ratio=0.001"],
     "up to 5 final global BA rounds, stop at <0.1% change (default exactly 2)"),
]:
    add_config(_name, "blas", opts(*_o), _note)

# Hybrid: start from π³ poses (scripts/feedforward_poses.py), refine globally.
add_config("hybrid_pi3", "blas", [], "π³ poses -> triangulate all tracks -> global BA", init="pi3_poses")
add_config("hybrid_pi3_fast", "blas", opts("hybrid_rounds=3", "hybrid_round_iterations=15",
                                           "final_refinements=1"),
           "hybrid with 3 threshold rounds (16x, 4x, 1x), 15 iterations each, one final round",
           init="pi3_poses")
# Combination of the mapper changes that helped on their own (plus the free local BA speed-up).
BEST = opts("ba_cauchy=1", "tri_min_angle_deg=1.0", "ransac_msac=1", "ransac_lo=1",
            "complete_tracks=1", "local_ba_iterations=10")
add_config("best", "blas", BEST, "Cauchy + min angle 1.0 + MSAC/LO + track completion + 10 local BA iterations")
add_config("hybrid_best", "blas", opts("hybrid_rounds=3", "hybrid_round_iterations=15",
                                       "final_refinements=1") + BEST,
           "fast hybrid with the best mapper options", init="pi3_poses")
# Front-end attribution: our mapper on COLMAP's SIFT keypoints and raw matches
# (scripts/colmap_db_to_features.py).
add_config("colmap_feats", "colmap_db_feats", [], "COLMAP keypoints + raw matches, our default mapper")
add_config("colmap_feats_best", "colmap_db_feats", BEST, "COLMAP keypoints + raw matches, best mapper")
# Front-end variants (end-to-end runs).
CONFIGS["sift_c013"] = dict(frontend=["--matcher", "blas", "--contrast-threshold", "0.0133"], mapper=[],
                            note="SIFT contrast threshold 0.0133 (more keypoints), default mapper")
for _k in (10, 20):
    CONFIGS[f"coarse{_k}"] = dict(
        frontend=["--matcher", "blas", "--pair-selection", "coarse", "--coarse-k", str(_k)], mapper=[],
        note=f"retrieval: all pairs on 1024 strongest keypoints, then full matching of each image's {_k} best")
# Learned front-end (ALIKED + LightGlue on the GPU, python -m sfm_py.learned).
add_config("aliked_lg", "aliked_lg_feats", [], "ALIKED + LightGlue features, default mapper")
add_config("aliked_lg_best", "aliked_lg_feats", BEST, "ALIKED + LightGlue features, best mapper")
# ALIKED and LightGlue are not rotation invariant; ETH3D has images shot with the camera
# rotated by 90-180 degrees. Test-time rotation (--rotations) matches those pairs too.
add_config("aliked_lg_rot", "aliked_lg_rot_feats", [], "ALIKED + LightGlue with test-time rotation, default mapper")
add_config("aliked_lg_rot_best", "aliked_lg_rot_feats", BEST,
           "ALIKED + LightGlue with test-time rotation, best mapper")
# Closing the front-end gap to COLMAP: its SIFT implementation and its matching rule.
for _name, _fe, _note in [
        ("sift_angular", ["--matcher", "blas_angular"], "OpenCV SIFT, COLMAP's angular ratio test + 0.7 rad cap"),
        ("sift_pycolmap", ["--matcher", "blas", "--extractor", "pycolmap"], "COLMAP's SIFT (pycolmap), our matcher"),
        ("sift_pycolmap_angular", ["--matcher", "blas_angular", "--extractor", "pycolmap"],
         "COLMAP's SIFT (pycolmap) + COLMAP's angular ratio test")]:
    CONFIGS[_name] = dict(frontend=_fe, mapper=[], note=_note)
add_config("sift_pycolmap_angular_best", "sift_pycolmap_angular", BEST,
           "COLMAP's SIFT + angular ratio test, best mapper")
# The full BEST combination scored below Cauchy alone, so smaller combinations are run too.
CAUCHY_FAST = opts("ba_cauchy=1", "local_ba_iterations=10")
HYBRID_FAST = opts("hybrid_rounds=3", "hybrid_round_iterations=15", "final_refinements=1")
add_config("cauchy_tri1", "blas", opts("ba_cauchy=1", "tri_min_angle_deg=1.0"), "Cauchy + min angle 1.0")
add_config("cauchy_lba10", "blas", CAUCHY_FAST, "Cauchy + 10 local BA iterations")
add_config("hybrid_cauchy", "blas", HYBRID_FAST + opts("ba_cauchy=1"), "fast hybrid with Cauchy loss",
           init="pi3_poses")
# End-to-end candidates: retrieval front-end (features of config coarse20) + the mapper changes.
add_config("final", "coarse20", CAUCHY_FAST, "retrieval top-20 pairs + Cauchy + 10 local BA iterations")
add_config("hybrid_final", "coarse20", HYBRID_FAST + opts("ba_cauchy=1"),
           "retrieval top-20 pairs + π³ init + fast hybrid with Cauchy", init="pi3_poses")
# Accurate end-to-end candidates: COLMAP's SIFT (worker processes) + retrieval + mapper options.
CONFIGS["final_colmap_sift"] = dict(
    frontend=["--matcher", "blas", "--extractor", "pycolmap", "--pair-selection", "coarse", "--coarse-k", "20"],
    mapper=CAUCHY_FAST, note="COLMAP's SIFT + retrieval top-20 + Cauchy + 10 local BA iterations")
add_config("final_colmap_sift_best", "final_colmap_sift", BEST, "COLMAP's SIFT + retrieval top-20 + best mapper")
add_config("hybrid_colmap_sift", "final_colmap_sift", HYBRID_FAST + BEST,
           "COLMAP's SIFT + retrieval top-20 + π³ init + fast hybrid with the best mapper", init="pi3_poses")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def run_config(name: str, scene_dir: Path, work: Path, threads: int) -> dict:
    cfg = CONFIGS[name]
    out = work / scene_dir.name / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, SFM_PYTHON=sys.executable)
    calib = scene_dir / "dslr_calibration_undistorted"
    if "reuse" in cfg:
        feats = work / scene_dir.name / cfg["reuse"] / "features.bin"
        if not feats.exists():
            raise FileNotFoundError(f"{feats}: run config {cfg['reuse']} first")
        cmd = [SFM_BIN, "map", str(feats), "-o", str(out)]
        if cfg.get("init"):
            cmd += ["--init-poses", str(work / scene_dir.name / cfg["init"])]
        frontend_stats = json.loads(feats.with_suffix(".json").read_text())
        frontend_stats["reused_from"] = cfg["reuse"]
    else:
        cmd = [SFM_BIN, "reconstruct", str(scene_dir / "images"), "-o", str(out),
               "--calibration", str(calib)]
        for a in cfg["frontend"]:
            cmd += ["--frontend-arg", a]
        frontend_stats = None
    cmd += ["--threads", str(threads)] + cfg["mapper"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (out / "log.txt").write_text(" ".join(cmd) + "\n" + proc.stdout + "\n" + proc.stderr)
    stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    if frontend_stats is None and (out / "features.json").exists():
        frontend_stats = json.loads((out / "features.json").read_text())
    stats["frontend"] = frontend_stats
    if cfg.get("init"):
        init_stats = work / scene_dir.name / cfg["init"] / "pi3_stats.json"
        stats["init_stats"] = json.loads(init_stats.read_text()) if init_stats.exists() else None
    stats["wall_seconds"] = wall
    stats["returncode"] = proc.returncode
    return {"run": stats, "eval": evaluate(calib, out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--data", type=Path, default=SCRATCH_DATA if SCRATCH_DATA.exists()
                    else ROOT / "data" / "eth3d")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get(
        "SFM_WORK", "/scratch/cse584f26_class_root/cse584f26_class/fsyang/sfm_improve")))
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, v in CONFIGS.items():
            print(f"{k:28s} {v.get('note', '')}")
        return
    scenes = args.scenes or sorted(p.name for p in args.data.iterdir()
                                   if (p / "dslr_calibration_undistorted").is_dir())
    meta = {"host": platform.node(), "threads": args.threads, "commit": git_commit(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "cpus": os.environ.get("SLURM_CPUS_PER_TASK")}
    out_dir = ROOT / "results" / "improve"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.config:
        path = out_dir / f"{name}.json"
        res = json.loads(path.read_text()) if path.exists() else {"scenes": {}}
        res["config"] = {k: v for k, v in CONFIGS.get(name, {}).items()}
        res["meta"] = meta
        for scene in scenes:
            sd = args.data / scene
            if name == "colmap" or name.startswith("colmap_r"):
                model = args.work / scene / name
                run = run_colmap(sd, model, args.threads)
                entry = {"run": run, "eval": evaluate(sd / "dslr_calibration_undistorted",
                                                      model / "model")}
            else:
                entry = run_config(name, sd, args.work, args.threads)
            res["scenes"][scene] = entry
            ev = entry["eval"]
            print(f"{name} {scene}: {ev['num_registered']}/{ev['num_gt_images']} "
                  f"AUC@5 {ev['auc5']:.3f} wall {entry['run'].get('wall_seconds', 0):.1f}s", flush=True)
            path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
