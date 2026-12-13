"""Render results/RESULTS.md from results/bal.json and results/eth3d.json.

Every number in the tables comes from those files; nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return "inf"
        return f"{x:.{nd}f}"
    return str(x)


def bal_section() -> list[str]:
    path = RES / "bal.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    meta = data["meta"]
    lines = [
        "## Bundle adjustment on BAL (ours vs Ceres)",
        "",
        f"Ceres {meta['ceres_version']} through pycolmap {meta['pycolmap_version']}'s bundle adjuster "
        "(Levenberg-Marquardt, no robust loss, focal + k1 + k2 refined, 1 thread, 50 iterations, "
        "function tolerance 1e-6). Same initial problems; costs are 0.5 * sum |r|^2 (px^2). "
        "Time is solver time, single thread; `sparse` = sparse Schur (ours: Eigen SimplicialLDLT on the "
        "reduced camera system; Ceres: SPARSE_SCHUR + SuiteSparse), `dense` = dense Schur.",
        "",
        "| problem | cams | points | obs | initial cost | ours final | Ceres final | rel. diff | "
        "ours iters | Ceres iters | ours dense / sparse (s) | Ceres dense / sparse (s) | Jacobian max rel. err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["rows"]:
        o, od = r["ours_sparse"], r["ours_dense"]
        c, cd = r["ceres_sparse_schur"], r["ceres_dense_schur"]
        rel = (o["final_cost"] - c["final_cost"]) / c["final_cost"]
        lines.append(
            f"| {r['problem'].replace('-pre.txt', '')} | {o['num_cameras']} | {o['num_points']} | "
            f"{o['num_observations']} | {o['initial_cost']:.4e} | {o['final_cost']:.6e} | "
            f"{c['final_cost']:.6e} | {rel:+.1e} | {o['iterations']} | {c['iterations']} | "
            f"{od['total_seconds']:.2f} / {o['total_seconds']:.2f} | "
            f"{cd['ceres_total_seconds']:.2f} / {c['ceres_total_seconds']:.2f} | "
            f"{o['jacobian_check']['max_rel_error']:.1e} |")
    lines.append("")
    return lines


def eth3d_section() -> list[str]:
    path = RES / "eth3d.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    lines = [
        "## Incremental SfM on ETH3D high-res (ours vs COLMAP)",
        "",
        "Undistorted DSLR images, ground-truth intrinsics given to both pipelines and kept fixed, "
        "features extracted at 1600 px (at most 12k SIFT), exhaustive matching. AUC of the pairwise "
        "relative pose error max(rotation, translation direction) in degrees; unregistered images "
        "count as failures. Centre error: camera centres after a similarity alignment to the "
        "ground truth (metres).",
        "",
        "COLMAP is run twice: `colmap` uses its default mapper settings (`multiple_models=True`, the "
        "model with the most registered images is kept); `colmap-1model` is an earlier run with "
        "`multiple_models=False`, where a poor first initial pair ends the reconstruction (office, "
        "terrace). COLMAP's multi-threaded matching and RANSAC are not deterministic, so its "
        "numbers vary between runs (see pipes); ours uses fixed RANSAC seeds (on pipes, two runs "
        "gave the same AUC@5 of 0.959). On the scenes where COLMAP registers as many images as ours "
        "(courtyard, meadow, relief, terrace), COLMAP is more accurate (AUC@5 higher by 0.008 to "
        "0.053) and 3-7x faster end to end; the higher mean for ours comes from registering every "
        "image on office and pipes.",
        "",
        "| scene | images | method | registered | points | AUC@5 | AUC@10 | median centre err (m) | time (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    sums = {}
    for scene, entry in sorted(data["scenes"].items()):
        for method in ("ours", "colmap", "colmap-1model"):
            if method not in entry:
                continue
            ev, run = entry[method]["eval"], entry[method]["run"]
            lines.append(
                f"| {scene} | {ev['num_gt_images']} | {method} | {ev['num_registered']} | "
                f"{ev['num_points']} | {fmt(ev['auc5'])} | {fmt(ev['auc10'])} | "
                f"{fmt(ev['median_center_error_m'], 4)} | {fmt(run.get('wall_seconds'), 0)} |")
            s = sums.setdefault(method, {"auc5": 0.0, "auc10": 0.0, "n": 0, "reg": 0, "imgs": 0})
            s["auc5"] += ev["auc5"]
            s["auc10"] += ev["auc10"]
            s["reg"] += ev["num_registered"]
            s["imgs"] += ev["num_gt_images"]
            s["n"] += 1
    for method, s in sums.items():
        lines.append(
            f"| **mean** | {s['imgs']} | {method} | {s['reg']} | | {s['auc5'] / s['n']:.3f} | "
            f"{s['auc10'] / s['n']:.3f} | | |")
    lines.append("")
    return lines


def uncalibrated_section() -> list[str]:
    path = RES / "eth3d_uncalibrated.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    lines = [
        "## ETH3D without calibration (ours)",
        "",
        "Same images, but no intrinsics are given: the focal length is found by a log-grid search "
        "maximizing 5-point inliers on the best-matched pairs, then f and k1 are refined in global BA "
        "(images with the same size share a camera). Focal error is relative to the ground-truth fx.",
        "",
        "| scene | images | registered | AUC@5 | AUC@10 | median centre err (m) | max focal err | search factor |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, entry in sorted(data["scenes"].items()):
        if "ours_uncalibrated" not in entry:
            continue
        ev, run = entry["ours_uncalibrated"]["eval"], entry["ours_uncalibrated"]["run"]
        mf = ev.get("max_rel_focal_error")
        lines.append(
            f"| {scene} | {ev['num_gt_images']} | {ev['num_registered']} | {fmt(ev['auc5'])} | "
            f"{fmt(ev['auc10'])} | {fmt(ev['median_center_error_m'], 4)} | "
            f"{'-' if mf is None else f'{100 * mf:.2f}%'} | {fmt(run.get('focal_search_factor'))} |")
    lines.append("")
    return lines


def main() -> None:
    lines = ["# Results", "", "Generated by `scripts/render_results.py` from `results/*.json`.", ""]
    lines += bal_section()
    lines += eth3d_section()
    lines += uncalibrated_section()
    (RES / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
