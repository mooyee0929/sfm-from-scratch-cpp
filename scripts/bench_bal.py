"""BAL benchmark: our bundle adjuster vs Ceres (through pycolmap's Ceres BA).

For each BAL problem:
  * run build/bal_bench with the dense and the sparse Schur solver (1 thread),
  * export the same initial problem as a COLMAP model (RADIAL camera, mirrored
    so depths are positive; residuals are identical) and solve it with
    COLMAP's Ceres bundle adjuster using matching settings: Levenberg-Marquardt,
    DENSE_SCHUR / SPARSE_SCHUR, 1 thread, 50 iterations, function tolerance
    1e-6, no robust loss, no gauge fixing, focal + k1 + k2 refined.

Writes results/bal.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pycolmap
import pyceres

ROOT = Path(__file__).resolve().parents[1]


def run_ours(binary: Path, problem: Path, solver: str) -> dict:
    out = subprocess.run(
        [str(binary), str(problem), "--solver", solver, "--threads", "1"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()[-1]
    return json.loads(out)


def run_ceres(binary: Path, problem: Path, linear_solver: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        exported = json.loads(subprocess.run(
            [str(binary), str(problem), "--export-colmap", tmp],
            check=True, capture_output=True, text=True,
        ).stdout.strip())
        rec = pycolmap.Reconstruction(tmp)

    opts = pycolmap.BundleAdjustmentOptions()
    opts.refine_focal_length = True
    opts.refine_principal_point = False
    opts.refine_extra_params = True
    opts.print_summary = False
    ceres = opts.ceres
    ceres.loss_function_type = pycolmap.LossFunctionType.TRIVIAL
    ceres.auto_select_solver_type = False
    so = ceres.solver_options
    so.linear_solver_type = getattr(pyceres.LinearSolverType, linear_solver)
    so.num_threads = 1
    so.max_num_iterations = 50
    so.function_tolerance = 1e-6
    so.gradient_tolerance = 1e-10
    so.parameter_tolerance = 1e-8
    so.minimizer_progress_to_stdout = False
    ceres.min_num_residuals_for_cpu_multi_threading = 2**31 - 1

    config = pycolmap.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.UNSPECIFIED)

    t0 = time.perf_counter()
    adjuster = pycolmap.create_default_bundle_adjuster(opts, config, rec)
    t_setup = time.perf_counter() - t0
    summary = adjuster.solve()
    total = time.perf_counter() - t0
    ceres_summary = getattr(summary, "ceres_summary", summary)
    get = lambda name: getattr(ceres_summary, name, None)
    return {
        "solver": linear_solver.lower(),
        "initial_cost_ours_eval": exported["initial_cost"],
        "initial_cost": get("initial_cost"),
        "final_cost": get("final_cost"),
        "iterations": (get("num_successful_steps") or 0) + (get("num_unsuccessful_steps") or 0),
        "successful_steps": get("num_successful_steps"),
        "termination": str(get("termination_type")),
        "ceres_total_seconds": get("total_time_in_seconds"),
        "wall_seconds_including_setup": total,
        "setup_seconds": t_setup,
        "summary_type": type(summary).__name__,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "bal")
    ap.add_argument("--binary", type=Path, default=ROOT / "build" / "bal_bench")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bal.json")
    ap.add_argument("--problems", nargs="*", default=None)
    args = ap.parse_args()

    problems = sorted(args.data.glob("problem-*.txt"))
    if args.problems:
        problems = [p for p in problems if any(k in p.name for k in args.problems)]
    rows = []
    for prob in problems:
        row = {"problem": prob.name}
        for solver in ("dense", "sparse"):
            row[f"ours_{solver}"] = run_ours(args.binary, prob, solver)
        for solver in ("DENSE_SCHUR", "SPARSE_SCHUR"):
            row[f"ceres_{solver.lower()}"] = run_ceres(args.binary, prob, solver)
        rows.append(row)
        o, c = row["ours_sparse"], row["ceres_sparse_schur"]
        print(f"{prob.name}: ours {o['final_cost']:.6e} in {o['total_seconds']:.2f}s | "
              f"ceres {c['final_cost']:.6e} in {c['ceres_total_seconds']:.2f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "pycolmap_version": pycolmap.__version__,
        "ceres_version": pyceres.__ceres_version__,
        "threads": 1,
        "note": "Ceres runs through pycolmap's COLMAP bundle adjuster (quaternion pose manifold, "
                "RADIAL camera). Costs are 0.5 * sum |r|^2 in pixels^2.",
    }
    args.out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
