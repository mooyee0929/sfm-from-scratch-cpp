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

## Phone demo

<p align="center"><img src="assets/phone_inputs.jpg" alt="Five of the 38 input photos of a phone-captured indoor scene: a laundry basket, a suitcase and bags on a wooden floor, seen from around the loop" width="900"></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/phone_dark.webp">
    <img src="assets/phone_light.webp" alt="Rotating view of the phone reconstruction: coloured sparse points of the floor, basket, suitcase and bags, 38 camera frusta in red and the camera path in blue, two loops at different heights" width="500">
  </picture>
  <br>
  <sub>Ours, fast pipeline + shared intrinsics: 38/38 photos registered, 34,600 points, 0.49 px mean reprojection error. The camera path makes two loops around the objects at two heights.</sub>
</p>

**Input.** The input is 38 photos of a phone-captured indoor scene, taken with an iPhone 15 Plus main camera (1×) in two loops around a few objects on a wooden floor. The photos come with no calibration. [`scripts/phone_demo.py prepare`](scripts/phone_demo.py) downscales them from 5712×4284 to 1600×1200 and keeps only the camera EXIF tags. The 35 mm equivalent focal length in EXIF (26 mm) gives a starting focal of 26/36 × 1600 = 1156 px. Every pipeline starts from that value and refines the focal and one radial distortion term in bundle adjustment.

**Setup.** Everything ran on 8 threads of a Xeon Gold 6154, and π³ on one V100. The jobs are [`slurm/phone_demo.sbatch`](slurm/phone_demo.sbatch) (CPU) and [`slurm/phone_demo_gpu.sbatch`](slurm/phone_demo_gpu.sbatch) (GPU). There is no ground truth, so the table gives each pipeline's own statistics, and the next one shows how far the pipelines are from each other.

| pipeline | registered | 3D points | mean reproj. error | focal | k1 | time |
|---|---:|---:|---:|---:|---:|---:|
| ours, fast (as merged) | 38/38 | 25,822 | 1.39 px | 1215 px | 0.098 | 76 s |
| **ours, fast + shared intrinsics** | 38/38 | 34,600 | **0.49 px** | 1217 px | 0.013 | 77 s |
| hybrid: π³ + our BA (as merged) | 38/38 | 32,097 | 1.52 px | 1220 px | 0.044 | 119 s |
| hybrid + shared intrinsics | 38/38 | **34,798** | 0.53 px | 1220 px | 0.012 | 121 s |
| COLMAP 4 (pycolmap) | 38/38 | 17,171 | 0.75 px | 1221 px | 0.009 | 73 s |

How the time splits:
- **Ours.** SIFT takes 9 s and matching 46 s (top-20 retrieval, 436 of 703 pairs). The mapper takes 18–19 s.
- **Hybrid.** It reuses the same features. π³ takes 51 s on the GPU, of which 42 s is loading the model and 7 s is inference at 518×392. Its mapper then takes 11–12 s.
- **COLMAP.** Extraction takes 15 s, matching 36 s and the mapper 23 s.

**Agreement between pipelines.** COLMAP is the reference here. That doesn't make it correct; it is only another estimate. The measures are:
- **Rotation and centre.** Each model is aligned to COLMAP's by a similarity transform on the camera centres. The table then gives the median difference in camera rotation, and the median difference in camera centre. The centre difference is a fraction of the median distance from a camera to the centroid of all cameras.
- **Translation direction.** The angle between the relative translation directions of every image pair (703 pairs). It needs no alignment.

| vs COLMAP | rotation, median | centre, median | translation direction, median / max | pose AUC@5° vs COLMAP |
|---|---:|---:|---:|---:|
| ours, fast (as merged) | 0.38° | 0.77% | 0.37° / 16.0° | 0.847 |
| **ours, fast + shared intrinsics** | **0.08°** | **0.19%** | **0.08° / 1.5°** | **0.964** |
| hybrid (as merged) | 0.10° | 0.37% | 0.22° / 8.0° | 0.899 |
| **hybrid + shared intrinsics** | **0.06°** | **0.13%** | **0.06° / 1.0°** | **0.970** |
| π³ alone (no BA) | 0.39° | 1.11% | 0.51° / 5.1° | 0.817 |

Ours and the hybrid, both with shared intrinsics, are even closer to each other than either is to COLMAP: 0.05° in rotation, 0.08% in centre, and at most 0.56° in translation direction. All numbers are in `results/phone/compare.json`.

**What the phone scene showed: a distortion bug in the uncalibrated mode.** With `--refine-intrinsics`, every image refines its own copy of f and k1 in bundle adjustment. Images that share a camera then get the mean f, but the k1 of whichever image came last. On ETH3D that hardly showed, but here it left k1 = 0.098 against COLMAP's 0.009. The written model then reprojects at 1.39 px, and its translation directions are up to 16° off from COLMAP's. Two opt-in mapper options fix this:
- `mean_distortion` gives the shared camera the mean k1 and k2;
- `final_shared_ba` ends the run with one more global BA that holds the shared camera fixed, so poses and points fit the single camera that is written out.

With both, k1 is 0.013, the error drops to 0.49 px, and the agreement with COLMAP gets 4–5× closer.

**They are not on by default**, because ETH3D disagrees ([`results/phone/eth3d_uncalibrated_options.json`](results/phone/eth3d_uncalibrated_options.json)). There the options were tested in the uncalibrated mode on the 6 scenes of the Results section, with the same features each time:

| uncalibrated ETH3D, mean AUC@5° over 6 scenes | AUC@5° | mean reproj. error | better on |
|---|---:|---:|---:|
| default | 0.625 | 0.65–1.69 px | – |
| `final_shared_ba` | **0.651** | 0.20–0.37 px | 4/6 scenes |
| `mean_distortion` + `final_shared_ba` | 0.521 | 0.20–1.17 px | 2/6 scenes |

- **`final_shared_ba` alone helps on ETH3D.** It gains on office (+0.10), meadow, relief and terrace, and registers the same images.
- **`mean_distortion` hurts on ETH3D.** It changes the k1 that every later registration step sees. Meadow and office then lose images and collapse (AUC@5 0.16 → 0.01 and 0.40 → 0.05).
- **On the phone scene it is the other way round.** `final_shared_ba` alone keeps k1 at 0.098 (0.77 px; 0.44° from COLMAP), and the mean k1 is what fixes it.

The real fix is one shared intrinsics block in the bundle adjuster. Until that exists, the phone demo uses both options.

**For 3DGS.** The *ours, fast + shared intrinsics* model is exported with COLMAP's undistorter (`phone_demo.py undistort`) as `images/`, `images_2/` and `sparse/0` (PINHOLE, 1585×1189). That is the input of the phone scene in [gaussian-splatting-from-scratch](https://github.com/mooyee0929/gaussian-splatting-from-scratch). It was chosen over the hybrid by a fixed rule: more registered images first, then the lower reprojection error. The two models differ by 0.05° in rotation.

## Improvements: measured on 13 ETH3D scenes

This section changes the pipeline one step at a time and measures every change against the pipeline as it was merged. The evaluation covers all 13 ETH3D high-res training scenes (454 images): the 6 scenes above plus electro, facade, kicker, playground, relief_2, terrains and delivery_area.

Every number is end-to-end wall time summed over the 13 scenes, on 8 threads of a Xeon Gold 6254. Our runs use fixed seeds and are deterministic. GPU stages ran on one V100 (16 GB), and their time is shown separately and also included in the total. The full tables are in [`results/improve/SUMMARY.md`](results/improve/SUMMARY.md) and the raw runs in `results/improve/*.json`. COLMAP is the same pycolmap 4.2.1 setup as above: same images, fixed intrinsics, 1600 px, exhaustive matching.

**COLMAP is not deterministic, and one scene dominates the spread.** Across three identical runs, COLMAP's mean AUC@5 ranges from 0.941 to 0.952. Almost all of that comes from **meadow**: run 1 registers all 15 of its images (AUC@5 0.943), runs 2 and 3 register 14 (0.81). One image more or less on a 15-image scene moves the 13-scene mean by 0.01–0.02, as much as most changes below. Without meadow, COLMAP's three runs agree within 0.001 (0.952–0.953).

The tables therefore give the 13-scene mean and also the mean over the other 12 scenes. COLMAP is shown as the mean of its 3 runs with the range, and the per-scene table uses its best run.

### Summary

| pipeline | mean AUC@5° | without meadow | registered | total time | of which GPU |
|---|---:|---:|---:|---:|---:|
| before: merged pipeline (OpenCV BFMatcher) | 0.930 | 0.945 | 448/454 | 93.8 min | – |
| + BLAS matcher (same matches) | 0.930 | 0.945 | 448/454 | 14.8 min | – |
| **fast**: + retrieval (k=20) + Cauchy loss + 10 local-BA iterations | 0.938 | 0.948 | 448/454 | **11.9 min** | – |
| **accurate**: as fast, with COLMAP's SIFT | 0.942 | **0.952** | 448/454 | 17.3 min | – |
| **hybrid**: π³ poses + our global BA, all mapper options | **0.958** | **0.961** | **453/454** | 14.9 min | 3.4 min (π³) |
| hybrid with retrieval and Cauchy loss | 0.955 | 0.959 | 453/454 | **11.4 min** | 3.4 min (π³) |
| COLMAP 4, mean of 3 runs (range) | 0.945 (0.941–0.952) | 0.952 (0.952–0.953) | 449/454 | 17.7 min | – |

- **Speed and accuracy.** The fast pipeline is 7.9× faster than the merged one and 1.5× faster than COLMAP. The accurate pipeline equals COLMAP's accuracy outside meadow, in the same time.
- **The hybrid is the most accurate on every measure.** On meadow, all incremental pipelines, COLMAP's included, register 14 or 15 of 15 images depending on the run.

<p align="center"><img src="assets/improve_speed_accuracy.png" alt="End-to-end time vs mean AUC@5 over 13 ETH3D scenes: the merged pipeline at 94 minutes, the BLAS matcher and fast pipeline at 12 to 15 minutes, the accurate pipeline next to COLMAP at 17 to 18 minutes, the hybrids above COLMAP's range at 15 to 17 minutes, ALIKED+LightGlue at 43 minutes, log time axis" width="760"></p>

### 1. Speed: where the time went, and what changed

<p align="center"><img src="assets/improve_stages.png" alt="Stacked time per stage summed over 13 scenes: matching took 5176 of 5629 seconds before, 459 seconds with the BLAS matcher and 289 seconds with retrieval; COLMAP spends 322 seconds extracting, 307 matching and 436 in the mapper" width="900"></p>

Profiling per stage showed that the C++ mapper was not the bottleneck. **Matching took 92% of the time** (5176 of 5629 s), because OpenCV's brute-force matcher was called once per image pair.

- **BLAS matcher.** RootSIFT descriptors have unit norm, so nearest neighbours come from one matrix product per block of descriptors. The ratio test and the mutual check then use the top-2 of each row and column. Its matches are identical to BFMatcher's, which a test checks. Matching drops from 5176 s to 459 s (11×), and the whole pipeline from 93.8 to 14.8 min (6.3×) with exactly the same AUC.
- **Retrieval-based pair selection.** All pairs are first matched on the 1024 strongest keypoints, then each image keeps its 20 best partners. That cuts the fully matched pairs from 9222 to 5221, and matching time by a further 37%, at an AUC cost of 0.0008. With 10 partners it saves more but costs 0.007 AUC, so k=20 is the setting used.
- **BA scheduling.** 10 instead of 25 local-BA iterations cuts mapper time by 13% at the same AUC. A global BA every +30% of new images instead of every +15% saves 18% but loses 0.001 AUC, so it is not used.

The fast pipeline is 1.5× faster end to end than COLMAP (11.9 vs 17.7 min). COLMAP's own mapper is now the slowest single stage in the comparison (436 s vs our 339 s).

### 2. Accuracy: one mapper change at a time

<p align="center"><img src="assets/improve_ablations.png" alt="Change in mean AUC@5 and mapper time for each mapper option alone: Cauchy loss +0.88 points at +37% time, minimum triangulation angle 1 degree +0.33, MSAC with LO-RANSAC +0.17 at -12% time, minimum angle 3 degrees -3.9 points" width="900"></p>

Each option is run alone on the same features (BLAS matcher), against the default mapper at 0.930:

- **Robust loss** matters most. A Cauchy loss with a 2 px scale gains +0.0088, and Huber with 1 px gains +0.0067. Both make BA slower (+37% and +67%). With no robust loss, BA is 63% faster but loses 0.004.
- **Minimum triangulation angle** 1.0° instead of 1.5° gains +0.0033. 2° loses 0.003, and 3° loses 0.039 and registers 11 fewer images.
- **MSAC scoring with LO-RANSAC** gains +0.0017 and is 12% faster, because better models end RANSAC earlier. **Track completion** gains +0.0014. **Track merging** has no effect here, and neither does a larger local-BA window.
- **The gains do not add up.** All helpful options together reach 0.937, which is *below* Cauchy alone (0.939). The fast and accurate pipelines therefore use only Cauchy with 10 local-BA iterations: 0.939 at +8% mapper time instead of +37%.

### 3. Where the remaining gap to COLMAP is: the front-end, not the mapper

Our mapper was run on **COLMAP's own keypoints and matches**, read from its database by [`scripts/colmap_db_to_features.py`](scripts/colmap_db_to_features.py). The results:

| features | mapper | mean AUC@5° |
|---|---|---:|
| our SIFT (OpenCV) + our matcher | default | 0.930 |
| our SIFT (OpenCV) + our matcher | Cauchy + 10 local-BA iterations | 0.939 |
| COLMAP's keypoints and matches | default | 0.946 |
| COLMAP's keypoints and matches | all options | **0.951** |
| COLMAP end to end (its best run) | COLMAP | 0.952 |

**Given COLMAP's features, our mapper is as accurate as COLMAP**: 0.951 against 0.952 for COLMAP's best run, and above its 3-run mean of 0.945. Of the gap between our default pipeline and COLMAP's best run (0.021), about three quarters (0.016) comes from feature extraction and matching, and one quarter (0.005) from the mapper.

Measured against the ground-truth geometry, COLMAP's front-end gives **57% more correct matches** (Sampson error < 1 px) on the same image pairs. Its correct matches are also **10–25% more precisely located** on every scene (median 0.12 vs 0.13 px over scenes; 0.07 vs 0.08 px on courtyard). The cause is not a setting: DSP, affine shape and upright SIFT are all off in COLMAP's defaults, and the image size, feature cap and peak threshold are the same as ours. What remains is the SIFT implementation (COLMAP's VLFeat-derived SIFT vs OpenCV's) and the matching rule (COLMAP applies the ratio test to descriptor angles and caps the angle at 0.7 rad):

| SIFT | matcher | mapper | mean AUC@5° | extraction time |
|---|---|---|---:|---:|
| OpenCV | ours (ratio test on distances) | default | 0.930 | 85 s |
| OpenCV, lower contrast threshold | ours | default | 0.935 | 83 s |
| OpenCV | COLMAP's rule (ratio test on angles, 0.7 rad cap) | default | 0.919 | 101 s |
| COLMAP's (pycolmap) | ours | default | 0.936 | 1107 s* |
| COLMAP's (pycolmap) | COLMAP's rule | default | 0.936 | 1091 s* |
| COLMAP's (pycolmap) | COLMAP's rule | all options | **0.951** | 1091 s* |

\* At first pycolmap's SIFT ran one image at a time, because it holds Python's GIL. It now runs in worker processes (`--extractor pycolmap`); see the accurate end-to-end run below.

- **The SIFT implementation is the cause.** Our matcher and mapper with COLMAP's SIFT reach 0.951, as accurate as COLMAP's best run.
- **The matching rule is not.** COLMAP's angular ratio test changes nothing with its own SIFT. With OpenCV's SIFT it lets in more false matches and loses 0.011.
- **Lowering OpenCV's contrast threshold** adds 14% more matches but no precision, and only +0.005.

**Accurate end to end.** COLMAP's SIFT now runs in worker processes, which cuts its extraction from 1107 s to 186 s. Combined with retrieval (k=20) and Cauchy loss with 10 local-BA iterations, this gives:
- **Accuracy:** 0.9524 without meadow, against 0.9519–0.9529 over COLMAP's three runs.
- **Time:** 17.3 min against COLMAP's 17.7 min.
- **Meadow:** it registers 14 of 15 images (AUC@5 0.811), like COLMAP's runs 2 and 3, so its 13-scene mean is 0.942.

On the 12 other scenes, every pipeline with COLMAP's SIFT agrees within 0.003, whatever the mapper options. All 13-scene differences between them come from whether meadow's 15th image registers. That is why "all options" scores 0.951 with exhaustive pairs (meadow 15/15) and 0.930 with retrieval (meadow 14/15, AUC@5 0.66).

Adding π³ poses to the accurate front-end (hybrid) gives 0.962 without meadow and registers all 454 images, the best of any pipeline here.

### 4. Learned features: ALIKED + LightGlue

ALIKED keypoints with LightGlue matching ([`python/sfm_py/learned.py`](python/sfm_py/learned.py)) write the same feature file as the SIFT front-end, so the C++ mapper runs unchanged. The setup:
- 8000 keypoints per image at the same 1600 px;
- LightGlue's default match threshold;
- exhaustive pairs;
- one V100.

| front-end | mean AUC@5° | registered | extraction + matching (GPU) | total time |
|---|---:|---:|---:|---:|
| SIFT (OpenCV) + our matcher | 0.930 | 448/454 | – (CPU, 544 s) | 14.8 min |
| ALIKED + LightGlue, upright images only | 0.745 | 417/454 | 970 s | 26.4 min |
| ALIKED + LightGlue, test-time rotation | 0.893 | **454/454** | 1888 s | 43.0 min |

**The first result (0.745) was a property of the model, not a setup bug.** Against the ground-truth geometry, 97% of its matches are within 4 px, so coordinates and intrinsics are right. The failures come from rotation.
- ETH3D has images shot with the camera turned 90–180°, and ALIKED and LightGlue are not rotation invariant. On `relief`, 13 images are sideways or upside down. Between them and the upright images ALIKED+LightGlue find 59 correct matches in total, against 51,000 for SIFT.
- The mapper then joins the two groups with a wrong rotation: AUC@5 0.17 on relief and 0.02 on playground.

**Test-time rotation** (`--rotations`) fixes this:
- Every image is also described at 90°, 180° and 270°. A pair with few upright matches is matched again against the other image's rotated versions.
- The rotated result must clearly win.
- Each image then gets one roll from the strongest pairs, and pairs that contradict it are dropped.

With rotation, relief goes from 0.17 to 0.98 and playground from 0.02 to 0.96, and every image of every scene is registered. The 13-scene mean rises to 0.893, still below SIFT's 0.930.

**Repetitive structure still defeats the learned pipeline.** On facade (8 images) and courtyard (3 images), some cameras end up 90° off. Their links to the rest are upright matches on the repeated grid of windows: a median of 117 per pair, of which only 16% are correct under the ground truth. LightGlue returns these plausible false matches in numbers that pass geometric verification, the rotation trigger and the roll check alike. Fixing this would take a rotation-invariant matcher, or trying all four rotations on every pair, which would roughly quadruple the GPU matching time.

**Where ALIKED is still behind SIFT, and why.** Its keypoints are 2.5–3× less precisely located: the median epipolar error of correct matches is 0.27–0.30 px, against 0.10 px for SIFT. Its reprojection error after BA is twice SIFT's. That costs accuracy on the scenes where poses must be precise, most of all meadow (0.50 vs 0.76 for SIFT) and office. It wins on electro and kicker, where SIFT's incremental reconstruction misses images. With rotation it is also 2.9× slower end to end on a V100 than SIFT on 8 CPU threads (43.0 vs 14.8 min), because LightGlue runs once per pair and again for each rotation tried. Licences: ALIKED weights BSD-3-Clause; LightGlue and its ALIKED weights Apache-2.0.

### 5. Hybrid: feed-forward poses, refined by our bundle adjustment

π³ ([Wang et al. 2025](https://github.com/yyfz/Pi3); code and weights BSD-2-Clause) predicts camera poses for all images of a scene in one forward pass. It runs in fp16 on the V100 at 518 px width. Summed over the 13 scenes, that is 63 s of inference, 102 s of image loading and 41 s of model loading once, with at most 8.1 GB of GPU memory. VGGT-1B was not used, because its weights come under a custom non-commercial licence. π³'s poses alone are not accurate (AUC@5 0.71 on courtyard).

Our refinement ([`refine_from_poses`](src/incremental_sfm.cpp)) proceeds in four steps:
1. It takes the π³ poses and triangulates every track.
2. It runs global BA while the outlier threshold shrinks from 16× to 1× over 3 rounds of 15 iterations.
3. It drops images with too little support and registers them again by PnP.
4. It runs the usual final refinement.

The hybrid gets the best mean AUC@5 of every pipeline here (0.958, 453 of 454 images). Its mapper takes 134 s, against 339 s for our incremental mapper and 436 s for COLMAP's. Its accuracy differs by scene. Per scene, AUC@5 with registered/total images:

| scene | ours, fast | hybrid | COLMAP (best run) |
|---|---|---|---|
| courtyard | 0.974 (38/38) | 0.973 (38/38) | **0.983** (38/38) |
| delivery_area | 0.980 (44/44) | 0.979 (44/44) | **0.984** (44/44) |
| electro | 0.803 (41/45) | **0.922** (44/45) | 0.813 (41/45) |
| facade | 0.975 (76/76) | 0.964 (76/76) | **0.981** (76/76) |
| kicker | 0.919 (30/31) | **0.975** (31/31) | 0.920 (30/31) |
| meadow | 0.816 (14/15) | 0.920 (15/15) | **0.943** (15/15) |
| office | 0.861 (26/26) | **0.867** (26/26) | 0.853 (26/26) |
| pipes | 0.968 (14/14) | 0.965 (14/14) | **0.973** (14/14) |
| playground | 0.979 (38/38) | 0.979 (38/38) | **0.980** (38/38) |
| relief | 0.987 (31/31) | 0.981 (31/31) | **0.987** (31/31) |
| relief_2 | 0.986 (31/31) | 0.986 (31/31) | **0.988** (31/31) |
| terrace | 0.977 (23/23) | 0.977 (23/23) | **0.986** (23/23) |
| terrains | 0.973 (42/42) | 0.967 (42/42) | **0.981** (42/42) |

- **Hard scenes: the hybrid wins.** It wins clearly on **electro** (0.922 vs 0.813) and **kicker** (0.975 vs 0.920), where incremental mapping, ours and COLMAP's, drifts or misses images. It also wins slightly on **office** (0.867 vs 0.853).
- **Easy scenes: COLMAP is slightly better.** COLMAP's best run is ahead by 0.001–0.017 on courtyard, delivery_area, facade, pipes, playground, relief, relief_2, terrace and terrains. On **meadow**, COLMAP's best run (0.943) beats the hybrid (0.920), but its 3-run spread on that scene is large.

### Licences of the models used

- **π³:** BSD-2-Clause, code and weights.
- **ALIKED weights:** BSD-3-Clause.
- **LightGlue:** Apache-2.0, code and ALIKED-LightGlue weights.

Neither repository is vendored. The scripts clone them into `third_party/`, which git ignores.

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

GitHub Actions builds and tests on Ubuntu and macOS, and builds the Docker image, which runs the same tests. Details are in [docs/USAGE.md](docs/USAGE.md): the Python bindings, Docker, and how to reproduce every number (`make data && make bench`).

To regenerate the figures in this README, run `python scripts/make_readme_figures.py`, which makes the charts and the photo grid. The rotating GIFs come from `scripts/render_gif.py work/eth3d/<scene>/ours`.

## Limitations

- **Accuracy:** on the scenes where both pipelines register every image, COLMAP is more accurate. Ours wins on average only because it registers more images on two hard scenes.
- **Speed:** with the merged OpenCV matcher, ours was 3–7× slower than COLMAP; the BLAS matcher and retrieval of the Improvements section make it 1.5× faster than COLMAP over 13 scenes.
- **Improvements study:**
  - The mapper options were chosen on the same 13 scenes they are evaluated on; there is no held-out set.
  - With OpenCV's SIFT, our incremental pipeline (0.938) is still below COLMAP's 3-run mean (0.945). It matches COLMAP only with COLMAP's own SIFT.
  - The hybrid needs a GPU and is slightly less accurate than COLMAP on easy scenes.
  - Our runs are deterministic and were run once; COLMAP was run three times.
  - All timings come from one node type, and the totals add GPU time to CPU time.
- **Scope:** no loop closure, no dense MVS and no feature extractor of our own (by design).
- **Uncalibrated mode:** it is much weaker than the calibrated one on meadow, office and pipes. Part of the cause is that images refine their own intrinsics in BA and the shared camera keeps only the last k1; a shared intrinsics block in BA is not implemented.
- **Docker:** the image is built and tested only on GitHub Actions (x86-64, `.github/workflows/docker.yml`); the development cluster has no Docker.
- **Phone demo:** one scene and no ground truth: it shows agreement between pipelines, not accuracy. Its intrinsics options help there but not, together, on uncalibrated ETH3D (see [Phone demo](#phone-demo)).

## Data and credits

- **ETH3D** high-res multi-view benchmark (Schöps et al., CVPR 2017), licensed CC BY-NC-SA 4.0. The photos and every figure derived from them in this README (`assets/eth3d_inputs.jpg`, the GIFs, the camera plot) fall under that license.
- **BAL**, Bundle Adjustment in the Large (Agarwal et al., ECCV 2010).
- **Phone scene:** photographed for this repository. `assets/phone_inputs.jpg` and the `assets/phone_*.webp` animations come from it.
- **Baselines:** COLMAP and Ceres Solver, through pycolmap. They are used only for comparison.

The original project plan, in Chinese, is in [docs/PLAN.zh-TW.md](docs/PLAN.zh-TW.md).
