# sfm-from-scratch-cpp

Incremental structure from motion written from scratch in C++17: photos in, camera poses and a sparse point cloud out.

<table>
  <tr>
    <td width="50%"><img src="assets/eth3d_inputs.jpg" alt="One input photo from each of the six ETH3D scenes"></td>
    <td width="50%"><img src="assets/courtyard.gif" alt="Rotating view of the courtyard reconstruction: coloured sparse points and red camera frusta"></td>
  </tr>
  <tr>
    <td align="center"><sub>Input: ETH3D high-res DSLR photos, 6 scenes, 147 images</sub></td>
    <td align="center"><sub>Output: <code>courtyard</code>, 38/38 cameras registered, 41,920 points</sub></td>
  </tr>
</table>

Every geometric and optimization piece is implemented here on top of Eigen:
- SO(3)/SE(3);
- the 5-point and 8-point solvers with RANSAC;
- essential-matrix decomposition;
- P3P;
- triangulation;
- a Levenberg–Marquardt bundle adjuster with analytic Jacobians, a Schur complement and a Huber loss;
- the incremental mapper.

OpenCV is used only on the Python side, to read images and extract and match SIFT features.

The goal is to show the multi-view geometry and non-linear optimization that sit under 3D reconstruction, SLAM and localization, as clean and tested C++. Results are checked against the standard tools: Ceres for bundle adjustment and COLMAP for the full pipeline.

## Results

### Full pipeline on ETH3D: ours vs COLMAP

<p align="center"><img src="assets/eth3d_auc.png" alt="Bar charts per ETH3D scene: pose AUC at 5 degrees and fraction of images registered, ours vs COLMAP" width="900"></p>

| | images registered | mean AUC@5° | mean AUC@10° |
|---|---:|---:|---:|
| **ours** | **146 / 147** | **0.916** | **0.946** |
| COLMAP (default mapper) | 137 / 147 | 0.816 | 0.829 |

**Setup.** ETH3D high-res undistorted images. Both pipelines get the ground-truth intrinsics and keep them fixed, use SIFT at 1600 px (at most 12k features) and exhaustive matching. AUC is computed on the pairwise relative pose error, and unregistered images count as failures.

**Read this honestly.** The higher mean comes entirely from **office** and **pipes**: there ours registers every image and COLMAP does not. On the four scenes where both register the same images (courtyard, meadow, relief, terrace), **COLMAP is more accurate** (AUC@5 higher by 0.008–0.053) and 3–7× faster end to end. COLMAP's multi-threaded matching and RANSAC are not deterministic, so its numbers vary between runs. Ours uses fixed seeds.

<p align="center"><img src="assets/office_cameras.png" alt="Top-down camera positions on the office scene, ours registers all 26 cameras, COLMAP 20" width="850"></p>

On `office` ours registers all 26 cameras. COLMAP's largest model has 20; the six hollow circles in the figure are the cameras it lost.

<table>
  <tr>
    <td width="50%"><img src="assets/relief.gif" alt="Rotating view of the relief reconstruction"></td>
    <td width="50%"><img src="assets/terrace.gif" alt="Rotating view of the terrace reconstruction"></td>
  </tr>
  <tr>
    <td align="center"><sub><code>relief</code>: 31/31 cameras, AUC@5 0.979</sub></td>
    <td align="center"><sub><code>terrace</code>: 23/23 cameras, AUC@5 0.975</sub></td>
  </tr>
</table>

**Without calibration.** Given no intrinsics, ours finds the focal length by a grid search, then refines f and k1 in global BA. The focal error is at most 1.08% on every scene. Pose accuracy holds on courtyard, relief and terrace (AUC@5 0.88–0.90) but drops sharply on meadow, office and pipes (0.16–0.52). Per-scene numbers are in [`results/RESULTS.md`](results/RESULTS.md).

### Bundle adjustment on BAL: ours vs Ceres

<p align="center"><img src="assets/bal_time.png" alt="Solver time per BAL problem on a log scale, ours vs Ceres 2.2, ours 1.5 to 3 times faster" width="800"></p>

**Setup.** Seven BAL problems, from 7,776 to 64,298 points. Both solvers start from the same initial problem and refine focal, k1 and k2. Both run single-threaded, without a robust loss, with sparse Schur. Ceres 2.2 is called through pycolmap's bundle adjuster.

**Result.** The final costs match Ceres within a relative difference of 3.6e-4 (worst case; most are below 1e-6), with the same iteration count, or one fewer on the two largest problems. Ours is **1.5–3.0× faster**. The analytic Jacobian matches finite differences within 2.1e-10 relative error.

All numbers, including the dense-Schur timings, are in [`results/RESULTS.md`](results/RESULTS.md). It is generated from [`results/bal.json`](results/bal.json) and [`results/eth3d.json`](results/eth3d.json).

## How it works

<p align="center"><img src="assets/pipeline.svg" alt="Pipeline: images and SIFT matching, two-view geometry, initial pair, then an incremental loop of image registration, triangulation and bundle adjustment, output as a COLMAP model" width="900"></p>

| module | what it does |
|---|---|
| [`lie`](include/sfm/lie.hpp), [`camera`](include/sfm/camera.hpp) | SO(3)/SE(3) exp/log, pinhole and radial camera models |
| [`two_view`](include/sfm/two_view.hpp) | normalized 8-point, 5-point (action matrix), homography, RANSAC, E decomposition with cheirality |
| [`triangulation`](include/sfm/triangulation.hpp) | DLT plus non-linear refinement |
| [`pnp`](include/sfm/pnp.hpp) | P3P (quartic via companion matrix), RANSAC, refinement |
| [`bundle_adjustment`](include/sfm/bundle_adjustment.hpp) | LM with analytic Jacobians, Schur complement (dense or sparse), Huber loss |
| [`incremental_sfm`](include/sfm/incremental_sfm.hpp) | initial pair selection, registration, local/global BA, outlier filtering |
| [`colmap_io`](include/sfm/colmap_io.hpp) | COLMAP text output: usable directly as the `sparse/0` input of a 3DGS trainer |

## Build and run

```bash
make build                       # library, CLI, benchmarks, tests and Python bindings
make test                        # Catch2 + pytest
build/sfm reconstruct path/to/images -o out/model                        # unknown intrinsics: add --refine-intrinsics
python scripts/render_gif.py out/model -o model.gif                      # rotating GIF like the ones above
```

You need CMake ≥ 3.18, a C++17 compiler and Eigen 3.4; Catch2 is fetched by CMake. The Python side needs numpy, opencv-python-headless, pillow and pybind11.

GitHub Actions builds and tests on Ubuntu and macOS. Details are in [docs/USAGE.md](docs/USAGE.md): the Python bindings, Docker, and how to reproduce every number (`make data && make bench`).

To regenerate the figures in this README, run `python scripts/make_readme_figures.py`, which makes the charts and the photo grid. The rotating GIFs come from `scripts/render_gif.py work/eth3d/<scene>/ours`.

## Limitations

- **Accuracy:** on the scenes where both pipelines register every image, COLMAP is more accurate. Ours wins on average only because it registers more images on two hard scenes.
- **Speed:** end to end, ours is 3–7× slower than COLMAP. Most of the time is the Python SIFT extraction and exhaustive matching: 720 of 763 s on courtyard. The C++ mapper itself takes 42 s.
- **Scope:** no loop closure, no dense MVS and no feature extractor of our own (by design).
- **Uncalibrated mode:** it is much weaker than the calibrated one on meadow, office and pipes.
- **Docker:** the Dockerfile has not been built yet, because the development cluster has no Docker.
- **Demo:** a phone-captured demo scene is coming soon.

## Data and credits

- **ETH3D** high-res multi-view benchmark (Schöps et al., CVPR 2017), licensed CC BY-NC-SA 4.0. The photos and every figure derived from them in this README (`assets/eth3d_inputs.jpg`, the GIFs, the camera plot) fall under that license.
- **BAL**, Bundle Adjustment in the Large (Agarwal et al., ECCV 2010).
- **Baselines:** COLMAP and Ceres Solver, through pycolmap. They are used only for comparison.

The original project plan, in Chinese, is in [docs/PLAN.zh-TW.md](docs/PLAN.zh-TW.md).
