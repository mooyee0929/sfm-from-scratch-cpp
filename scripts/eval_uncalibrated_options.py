"""Uncalibrated ETH3D with and without the shared-intrinsics mapper options.

Runs `sfm reconstruct --refine-intrinsics` once per scene (the uncalibrated mode of
results/eth3d_uncalibrated.json), then the mapper again on the same features with
  final_shared_ba=1                       (one last global BA with the shared camera fixed)
  mean_distortion=1 + final_shared_ba=1   (as used for the phone demo)
and evaluates all three against the ETH3D ground truth.

  python scripts/eval_uncalibrated_options.py --data DATA --work WORK [--scenes ...]
writes results/phone/eth3d_uncalibrated_options.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

from eval_eth3d import evaluate, focal_errors  # noqa: E402

VARIANTS = {
    "final_shared_ba": ["--opt", "final_shared_ba=1"],
    "mean_distortion+final_shared_ba": ["--opt", "mean_distortion=1", "--opt", "final_shared_ba=1"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--scenes", nargs="*",
                    default=["courtyard", "meadow", "office", "pipes", "relief", "terrace"])
    ap.add_argument("--sfm", default=os.environ.get("SFM_BIN", str(ROOT / "build" / "sfm")))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phone" / "eth3d_uncalibrated_options.json")
    a = ap.parse_args()
    env = dict(os.environ, SFM_PYTHON=sys.executable)
    res: dict = {"scenes": {}}
    for sc in a.scenes:
        gt = a.data / sc / "dslr_calibration_undistorted"
        runs = {"default": a.work / sc / "default"}
        subprocess.run([a.sfm, "reconstruct", str(a.data / sc / "images"), "-o", str(runs["default"]),
                        "--refine-intrinsics", "--threads", str(a.threads), "--quiet"],
                       env=env, check=False, capture_output=True)
        for name, opts in VARIANTS.items():
            runs[name] = a.work / sc / name.replace("+", "_")
            subprocess.run([a.sfm, "map", str(runs["default"] / "features.bin"), "-o", str(runs[name]),
                            "--refine-intrinsics", "--threads", str(a.threads), "--quiet"] + opts,
                           check=False, capture_output=True)
        res["scenes"][sc] = {}
        for name, m in runs.items():
            ev = evaluate(gt, m)
            if (m / "cameras.txt").exists():
                ev.update(focal_errors(gt, m))
            st = json.loads((m / "stats.json").read_text()) if (m / "stats.json").exists() else {}
            ev["mean_reproj_error_px"] = st.get("mean_reproj_error_px")
            res["scenes"][sc][name] = ev
            print(f"{sc:10s} {name:32s} {ev['num_registered']}/{ev['num_gt_images']} AUC@5 {ev['auc5']:.3f} "
                  f"reproj {ev['mean_reproj_error_px']} px", flush=True)
    names = ["default", *VARIANTS]
    res["mean_auc5"] = {n: sum(res["scenes"][s][n]["auc5"] for s in a.scenes) / len(a.scenes) for n in names}
    print(res["mean_auc5"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
