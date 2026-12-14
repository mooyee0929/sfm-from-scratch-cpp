# sfm-from-scratch-cpp: usage and design notes

Incremental structure from motion in C++17. OpenCV is used only on the
Python side, to extract and match SIFT features. Everything geometric (Lie
groups, two-view geometry, P3P, triangulation, bundle adjustment and the
mapper) is written here on top of Eigen. Measured results are in
[`results/RESULTS.md`](../results/RESULTS.md).

## Build and test

Requirements: CMake ≥ 3.18, a C++17 compiler and Eigen 3.4. Catch2 is
fetched by CMake. On the Python side you need numpy, opencv-python-headless,
pillow and pybind11 (plus pytest/scipy for tests, pycolmap/pyceres for the
baselines).

```bash
make build            # Release build of the library, CLI, benchmarks, tests and bindings
make test             # ctest (Catch2) + pytest
```

On Great Lakes: `module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1`
and a venv with the packages above. Run heavy jobs through `slurm/*.sbatch`.

## Run

```bash
# Images -> COLMAP text model (cameras.txt, images.txt, points3D.txt) + stats.json
build/sfm reconstruct path/to/images -o out/model
# With known intrinsics (COLMAP cameras.txt + images.txt, e.g. ETH3D):
build/sfm reconstruct data/eth3d/pipes/images -o out/pipes \
    --calibration data/eth3d/pipes/dslr_calibration_undistorted
# Unknown intrinsics (e.g. phone photos): EXIF focal prior if present, otherwise a grid
# search for the focal length; f and k1 are then refined in global BA:
build/sfm reconstruct my_photos -o out/phone --refine-intrinsics
# ...or give the focal length (pixels of the original image) yourself:
build/sfm reconstruct my_photos -o out/phone --refine-intrinsics --focal-px 3000
# Mapper only, on an existing feature file:
build/sfm map out/pipes/features.bin -o out/pipes_again
# Rotating GIF of a model:
python scripts/render_gif.py out/pipes -o pipes.gif
```

Options added by the improvement study (all off by default, so the default
pipeline is unchanged):

```bash
# Mapper options by name, any number of times (see set_option in apps/sfm_cli.cpp):
build/sfm map out/pipes/features.bin -o out/pipes_cauchy \
    --opt ba_cauchy=1 --opt local_ba_iterations=10
#   ransac_msac, ransac_lo        MSAC scoring / LO-RANSAC in all two-view RANSAC
#   ba_cauchy                     Cauchy instead of Huber loss (scale = ba_huber_px)
#   complete_tracks, merge_tracks track completion / merging after each BA
#   tri_min_angle_deg, local_ba_images, local_ba_iterations, global_ba_growth, ...
#   final_refinements, final_change_ratio, hybrid_rounds, hybrid_round_iterations
#   mean_distortion, final_shared_ba   with --refine-intrinsics: shared camera gets the mean k1/k2,
#                                      then one last global BA with that camera fixed (phone demo)
#   refine_k2                          also refine k2
# Front-end flags are passed through to python -m sfm_py.frontend:
build/sfm reconstruct data/eth3d/pipes/images -o out/pipes_retrieval \
    --calibration data/eth3d/pipes/dslr_calibration_undistorted \
    --frontend-arg --pair-selection --frontend-arg coarse --frontend-arg --coarse-k --frontend-arg 20
#   --matcher blas|bf   blocked-sgemm matcher (default; same matches as OpenCV BFMatcher)
#   --pair-selection exhaustive|coarse, --coarse-k K, --coarse-features N
#   --contrast-threshold T   SIFT contrast threshold (OpenCV default 0.04)
# Hybrid: start from feed-forward poses (a COLMAP text model, e.g. from π³) and refine:
python scripts/feedforward_poses.py --data data/eth3d --work work --scenes pipes   # GPU
build/sfm map out/pipes/features.bin -o out/pipes_hybrid --init-poses work/pipes/pi3_poses
# ...or for a folder of uncalibrated photos:
python scripts/feedforward_poses.py --images my_photos --out work/phone/pi3_poses
```

Phone demo (README, "Phone demo"): downscaled copies with only the camera EXIF tags,
our fast pipeline with and without the shared-intrinsics options, COLMAP, the hybrid, their
agreement, and the undistorted scene for 3DGS:

```bash
python scripts/phone_demo.py prepare data/phone/scene1 data/phone/scene1_1600
sbatch slurm/phone_demo.sbatch          # CPU: ours + COLMAP
sbatch slurm/phone_demo_gpu.sbatch      # GPU: π³, hybrid, compare.json, gs_scene/ (images, images_2, sparse/0)
python scripts/render_gif.py WORK/ours_fast -o assets/phone_light.webp --theme light --auto-up \
    --trajectory --zoom 1.5 --frustum 0.05 --point-size 2
```

The model directory can be used directly as the `sparse/0` folder of a 3DGS
trainer such as gsplat or nerfstudio (COLMAP text format, `SIMPLE_PINHOLE`,
or `RADIAL` with `--refine-intrinsics`). With `--calibration` the
keypoints are expressed in the resized image (max 1600 px), and pixels are
made square by rescaling y about cy by fx / fy. The intrinsics in
`cameras.txt` refer to that resized image.

Python bindings (built by `make build` into `python/sfm_py/_sfm*.so`):

```python
from sfm_py import _sfm
_sfm.bundle_adjust_bal("data/bal/problem-49-7776-pre.txt")        # solver summary dict
_sfm.map_features("out/pipes/features.bin", "out/pipes_py")       # mapper -> COLMAP text
E_list = _sfm.essential_5point(x1[:5], x2[:5])                    # normalized coordinates
```

Docker (clean-machine check: builds and runs all tests during the image build):

```bash
docker build -t sfm-from-scratch .
docker run --rm -v $PWD/data:/work/data sfm-from-scratch sfm reconstruct /work/data/eth3d/pipes/images \
    -o /work/data/out --calibration /work/data/eth3d/pipes/dslr_calibration_undistorted
```

CI: `.github/workflows/ci.yml` builds and tests on Ubuntu and macOS on every push and pull request.
`.github/workflows/docker.yml` builds the Docker image (which runs the tests) and smoke-tests the CLI, the bindings and ctest inside it, on pushes that change the Dockerfile or build files, or by hand (workflow_dispatch).

## Reproduce the numbers

```bash
make data             # BAL (7 problems) + ETH3D (6 scenes), ~2.1 GB
make bench            # results/bal.json, results/eth3d.json -> results/RESULTS.md
```

or on the cluster `sbatch slurm/bench_bal.sbatch` and `sbatch slurm/eval_eth3d.sbatch`,
then `make results`.

The improvement study (README, "Improvements") runs over all 13 ETH3D high-res
training scenes:

```bash
python scripts/bench_improve.py --list                     # every configuration
sbatch slurm/feedforward_poses.sbatch                      # π³ poses (GPU)
sbatch slurm/learned_features.sbatch                       # ALIKED + LightGlue (GPU)
sbatch slurm/bench_improve.sbatch --config blas colmap best hybrid_best ...   # CPU
python scripts/make_improve_figures.py                     # assets/improve_*.png, results/improve/SUMMARY.md
```

The attribution configurations `colmap_feats*` need
`scripts/colmap_db_to_features.py` run on COLMAP's database first.

## Layout

| path | content |
|---|---|
| `include/sfm/lie.hpp` | SO(3)/SE(3) exp/log, left Jacobian, SE3 type |
| `include/sfm/camera.hpp` | pinhole + 2-coefficient radial model (pinhole and BAL sign conventions), analytic reprojection Jacobian |
| `include/sfm/two_view.hpp` | normalized 8-point F/E, 5-point E (action matrix), 4-point H, RANSAC, E decomposition + cheirality |
| `include/sfm/triangulation.hpp` | DLT, Gauss-Newton point refinement, triangulation angle |
| `include/sfm/pnp.hpp` | P3P (quartic from the law-of-cosines system), PnP RANSAC, LM pose refinement |
| `include/sfm/bundle_adjustment.hpp` | LM bundle adjustment: Schur complement (dense / sparse), Huber, parameter masks |
| `include/sfm/incremental_sfm.hpp` | verification, tracks, initialization, registration, local/global BA, filtering |
| `include/sfm/colmap_io.hpp`, `features_io.hpp`, `bal.hpp` | file formats |
| `python/sfm_py/frontend.py` | SIFT extraction + mutual ratio-test matching (OpenCV) |
| `python/sfm_py/metrics.py` | pairwise pose AUC, Umeyama alignment |
| `scripts/` | benchmarks, evaluation, renderers |

## Design decisions

* **Parameterization.** BA updates rotations on the manifold (left
  perturbation, `R <- Exp(dw) R`), translations, intrinsics and points
  additively. The camera block is always 9-dimensional. A constant
  parameter has its Jacobian column zeroed and a unit diagonal, so its
  update is exactly zero. This is how the gauge is fixed (first camera
  fully, one translation component of the second) and how intrinsics are
  held constant.
* **Linear solver.** Points are eliminated with the Schur complement. The
  reduced camera system is assembled block by block with a fixed sparsity
  pattern, then factored with dense LDLT (≤ 50 cameras) or Eigen's
  SimplicialLDLT (AMD ordering, symbolic analysis done once).
* **Damping.** Ceres-style LM: `H + λ diag(H)` with the diagonal clamped to
  [1e-6, 1e32]. λ is updated from the gain ratio with Nielsen's rule.
* **Minimal solvers.** The 5-point solver builds the 10 cubic constraints
  symbolically (a small dense polynomial type over the 20 monomials of
  degree ≤ 3). Gauss-Jordan elimination reduces the cubic monomials to the
  basis of monomials of degree ≤ 2, which gives a 10×10 action matrix for
  multiplication by x. P3P eliminates the depth ratios and is left with a
  quartic, solved through companion-matrix eigenvalues plus Newton polish.
* **Tracks.** Union-find over verified matches, merging the pairs with the
  most inliers first. A merge that would put two keypoints of one image into
  the same track is refused, rather than dropping the whole track afterwards.
* **Unknown focal length.** If an image has no focal prior (no calibration, no EXIF,
  no `--focal-px`), f = factor * max(w, h) is searched over a log grid (0.3 to 3, 31
  steps). The factor that maximizes 5-point RANSAC inliers on the 8 best-matched
  pairs wins. Without calibration, images with the same size and EXIF focal length
  share a camera model. With `--refine-intrinsics`, f and k1 (k2 optionally) are
  freed only in global BA, once at least 5 images are registered.
* **Front-end / back-end split.** C++ OpenCV is not available on the
  development cluster, so feature extraction lives in Python and writes a
  small binary file (`features_io.hpp`). `sfm reconstruct` runs it
  through `$SFM_PYTHON -m sfm_py.frontend`.

## Limitations (known)

* No loop closure, no dense MVS, and no own feature extractor (out of scope by plan).
* Matching is exhaustive brute force, so it is O(N²) in the number of images.
* RANSAC has a simple inlier-refit local optimization. There is no LO-RANSAC
  inner loop and no nonlinear polish of E/F.
* BA has no shared-intrinsics parameter block: with `--refine-intrinsics` every
  image refines its own copy, and images that share a camera model then get the
  mean focal length (and the last refined k1/k2). On the phone scene this left
  k1 = 0.098 (COLMAP: 0.009) and a 1.39 px reprojection error. The opt-in
  `mean_distortion` + `final_shared_ba` average k1/k2 too and finish with a BA that
  holds the shared camera fixed: k1 = 0.013 and 0.49 px. They are off by default,
  so the ETH3D numbers are unchanged; they were not re-run on uncalibrated ETH3D.
* The BAL comparison runs Ceres through COLMAP's bundle adjuster (autodiff
  cost functors, quaternion manifold), not through Ceres' own BAL example.
  Both are single-threaded.
