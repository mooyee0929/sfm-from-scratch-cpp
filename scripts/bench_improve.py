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

SCRATCH_DATA = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d")

# name -> dict(frontend=[args] | reuse=<config>, mapper=[--opt key=value ...], note=str)
CONFIGS: dict[str, dict] = {
    "baseline": dict(frontend=["--matcher", "bf"], mapper=[],
                     note="the merged pipeline: OpenCV BFMatcher, default mapper"),
    "blas": dict(frontend=["--matcher", "blas"], mapper=[],
                 note="blocked-sgemm matcher (bit-identical matches), default mapper"),
    "colmap": dict(note="COLMAP 4 (pycolmap) CPU SIFT, exhaustive matching, incremental mapper"),
}


def add_config(name: str, reuse: str, mapper: list[str], note: str) -> None:
    CONFIGS[name] = dict(reuse=reuse, mapper=mapper, note=note)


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
        cmd = [str(ROOT / "build" / "sfm"), "map", str(feats), "-o", str(out)]
        frontend_stats = json.loads(feats.with_suffix(".json").read_text())
        frontend_stats["reused_from"] = cfg["reuse"]
    else:
        cmd = [str(ROOT / "build" / "sfm"), "reconstruct", str(scene_dir / "images"), "-o", str(out),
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
            if name == "colmap":
                model = args.work / scene / "colmap"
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
