# Pilot: IGPS, information-guided pair selection for hybrid SfM

Status: **pre-registered** (this section was committed before any pilot job ran; results are appended below it and the rules here are not edited afterwards).

## Hypothesis

In the π³-initialised hybrid pipeline (π³ poses → triangulate → global BA), a closed loop that picks the next image pairs to match by their **predicted information gain** reaches the exhaustive-matching pose accuracy with far fewer matched pairs than open-loop selectors. The predicted gain combines two things:
- the BA marginal pose covariance;
- a Fisher block predicted from the π³ depth maps.

The pilot tests three claims:
- **H1, room.** On ETH3D, open-loop selection at ≤20% of the pairs is measurably below exhaustive, so there is something to win. An oracle that knows each pair's real matches does clearly better than retrieval.
- **H2, method.** IGPS, which has no access to the real matches of unmatched pairs, beats both retrieval top-k and an FF-overlap-only selector at the same number of matched pairs.
- **H3, prediction.** The gain predicted from the FF depth maps ranks candidate pairs like the gain computed from the pairs' real matches.

## Setup (fixed before running)

**Data and reference.**
- 13 ETH3D high-res training scenes (454 images) with ground-truth intrinsics.
- The features are the cached OpenCV SIFT with exhaustive BLAS matching, i.e. the `blas` config of `scripts/bench_improve.py`.
- "Matching a pair" means revealing that pair's cached raw matches to the mapper. A selected pair that has no cached matches (fewer than 15) still counts against the budget.

**Mapper.**
- Every selector runs the mapper of the `hybrid_best` config: `sfm map --init-poses pi3_poses` with the fast hybrid schedule and the best options. This is the 0.958 pipeline.
- It starts from the cached π³ poses.
- It runs from scratch on each selected pair set.

**Budgets.**
- Per scene, with N images and P = N(N−1)/2 pairs: B(f) = max(N−1, round(f·P)) for f ∈ {0.05, 0.10, 0.15, 0.20, 0.30, 0.50}.
- Exhaustive (f = 1) is the reference, re-run in this pilot with the same mapper.

**Selectors.** All of them choose from all P pairs.

| name | uses | rule |
|---|---|---|
| EXH | – | all pairs |
| RET | coarse SIFT retrieval (the repo's `coarse` selector: raw match count on the 1024 strongest keypoints, all pairs) | round-robin per-image top-k: round r adds each image's r-th best partner, ordered by score, until B |
| FFO | π³ depth maps + π³ poses only | the same round-robin, with the co-visibility score o_ij (the share of depth-consistent points of one image visible in the other, averaged over both directions) |
| IGPS | π³ depth + BA posterior, closed loop | described below |
| ORACLE | as IGPS, but the gain uses the pair's **real** cached matches | upper bound on the information criterion; not a usable method |

**IGPS loop.**
1. **Start.** The maximum spanning tree of o_ij (N−1 pairs), then map.
2. **Covariance.** From the BA model, build the reduced camera system S = H_cc − H_cX H_XX⁻¹ H_Xc, with unit pixel noise and 6-DoF left perturbations per camera. Take Σ = pinv(S) without the 7 gauge modes.
   - Cameras that are not registered get the aligned π³ pose and a prior σ of 5° rotation and 0.1 × the scene radius.
3. **Outlier flag.** Align π³ to BA by a similarity transform. Flag a camera when its rotation discrepancy d satisfies d / sqrt(σ_FF² + σ_BA²) > 3, with σ_FF = 1.4826 · median(d).
   - A flagged camera has d² added to its covariance block, so pairs that touch it gain priority.
4. **Predicted Fisher block.** For each unmatched pair (i, j):
   - Back-project i's π³ depth with the known K, scale it into the BA frame, and keep the points that are visible and depth-consistent in j. Do the same from j to i.
   - Sum the 2-view Schur blocks over up to 200 of these points, rescaled to an expected inlier count.
   - The expected inlier count comes from a regression, refit every round on the pairs matched so far: log(1 + co-observed points) against log o_ij and the optical-axis angle.
5. **Gain and batch.** The gain is g_ij = log det(I + ΔS_ij Σ_[ij]). Pick greedily with Woodbury updates of Σ.
   - The batch is max(⌈N/2⌉, ⌈0.25 |S|⌉) pairs, truncated so that every budget level is hit exactly.
   - Map again and repeat.
6. **ORACLE.** The same loop, but ΔS_ij comes from the pair's real raw matches:
   - triangulate them with the current poses;
   - keep a match only if its reprojection error is below 4 px in both images, it has positive depth and its triangulation angle is at least 1°.

**Metric.** The pose metric is the pairwise relative-pose AUC@5° from `scripts/eval_eth3d.py`, with unregistered images counted as failures. A_X(f) is its mean over the 13 scenes for selector X at budget f. BL(f) = max(A_RET(f), A_FFO(f)) is the best open-loop baseline.

**Secondary, reported but not part of the decision:**
- AUC@1/3/10;
- the mean without meadow;
- wall-clock: matching time saved against the extra mapper rounds and selection compute.

**Prediction check.** At the first IGPS round of each scene, compute the Spearman ρ between the predicted g_ij and the ORACLE g_ij over all unmatched pairs. ρ̃ is the median over the scenes.

## Pre-registered decision rule

The report's kill rule ("if top-k reaches exhaustive AUC at 20% of the pairs, stop") is made precise as K1. "Reaches" means within 0.005, about the size of one image flip on a mid-sized scene.

**KILL** if any of these holds:
- **K1, no room:** A_RET(0.20) ≥ A_EXH − 0.005.
- **K1′, no room even for the oracle:** A_ORACLE(f) − A_RET(f) < 0.01 at both f = 0.10 and f = 0.20.
- **K2, method does not win:** A_IGPS(f) − BL(f) < 0.005 at both f = 0.10 and f = 0.20.
- **K3, prediction fails:** ρ̃ < 0.3, and IGPS's margin over BL is below 0.01 at both f = 0.10 and f = 0.20.

**GO** only if all of these hold:
- No kill condition holds.
- A_IGPS(f) − BL(f) ≥ 0.01 at f = 0.10 or f = 0.20.
- At that same f, IGPS ≥ BL per scene on at least 8 of the 13 scenes. Per scene, BL is the better of RET and FFO.
- A_IGPS(0.20) ≥ A_EXH − 0.005. This is the headline claim: exhaustive accuracy with ≤20% of the pairs.
- ρ̃ ≥ 0.5.

**INCONCLUSIVE** otherwise.

The pilot runs once with this protocol. If a bug forces a re-run, the fix and the reason are logged below. The decision rule does not change.

---

## Results (appended after the run; the rules above are unchanged)

Runs: EXH + RET in job 979550; FFO in 979552; IGPS + ORACLE for all 13 scenes in job 983172 (after the fix below). Aggregation: `python scripts/igps/analyze.py` → `results/igps/summary.{json,md}`, `results/igps/igps_curve.png`.

![IGPS pilot curves](results/igps/igps_curve.png)

Mean AUC@5° over the 13 scenes; column headers give the budget and the pairs summed over scenes.

| selector | 5% (520) | 10% (927) | 15% (1384) | 20% (1845) | 30% (2769) | 50% (4609) | 100% (9222) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RET | 0.599 | 0.772 | 0.841 | 0.875 | 0.943 | 0.953 | |
| FFO | 0.506 | 0.725 | 0.810 | 0.852 | 0.902 | 0.956 | |
| IGPS | 0.784 | 0.859 | 0.869 | 0.890 | 0.903 | 0.955 | |
| ORACLE | 0.780 | 0.853 | 0.867 | 0.946 | 0.955 | 0.951 | |
| EXH |  |  |  |  |  |  | 0.958 |

Per scene AUC@5 at 10% / 20% of pairs (RET, FFO, IGPS, ORACLE; EXH):

| scene | N | RET | FFO | IGPS | ORACLE | EXH |
|---|---:|---|---|---|---|---:|
| courtyard | 38 | 0.918/0.965 | 0.901/0.968 | 0.966/0.971 | 0.972/0.972 | 0.973 |
| delivery_area | 44 | 0.980/0.981 | 0.807/0.980 | 0.979/0.981 | 0.979/0.980 | 0.979 |
| electro | 45 | 0.870/0.848 | 0.768/0.921 | 0.940/0.840 | 0.817/0.866 | 0.922 |
| facade | 76 | 0.960/0.976 | 0.960/0.960 | 0.962/0.963 | 0.975/0.978 | 0.964 |
| kicker | 31 | 0.712/0.967 | 0.704/0.915 | 0.908/0.925 | 0.938/0.973 | 0.975 |
| meadow | 15 | 0.652/0.645 | 0.744/0.779 | 0.829/0.886 | 0.829/0.901 | 0.920 |
| office | 26 | 0.520/0.847 | 0.485/0.827 | 0.809/0.846 | 0.811/0.847 | 0.867 |
| pipes | 14 | 0.388/0.644 | 0.310/0.427 | 0.491/0.871 | 0.491/0.888 | 0.965 |
| playground | 38 | 0.931/0.978 | 0.968/0.978 | 0.970/0.973 | 0.968/0.978 | 0.979 |
| relief | 31 | 0.978/0.979 | 0.675/0.985 | 0.978/0.982 | 0.976/0.981 | 0.981 |
| relief_2 | 31 | 0.976/0.984 | 0.974/0.977 | 0.976/0.978 | 0.983/0.985 | 0.986 |
| terrace | 23 | 0.765/0.976 | 0.765/0.975 | 0.968/0.974 | 0.970/0.977 | 0.977 |
| terrains | 42 | 0.385/0.580 | 0.366/0.383 | 0.385/0.384 | 0.385/0.972 | 0.967 |

Secondary (mean over the 13 scenes; AUC@1 / AUC@3 / AUC@10 / AUC@5 without meadow):

| | 10% | 20% |
|---|---|---|
| RET | 0.563 / 0.720 / 0.830 / 0.782 | 0.724 / 0.839 / 0.910 / 0.894 |
| FFO | 0.502 / 0.660 / 0.800 / 0.724 | 0.695 / 0.813 / 0.895 / 0.858 |
| IGPS | 0.676 / 0.814 / 0.907 / 0.861 | 0.739 / 0.854 / 0.928 / 0.891 |
| ORACLE | 0.679 / 0.810 / 0.904 / 0.855 | 0.801 / 0.917 / 0.970 / 0.950 |
| EXH (100%) | 0.833 / 0.934 / 0.977 / 0.961 | |

Wall-clock, summed over scenes (s). Matching = cached per-pair rate × pairs; mapper = every mapper run up to the budget (all closed-loop rounds); selection = scoring (coarse retrieval for RET, π³ overlap for the others; π³ inference itself not counted) + closed-loop selection.

| | matching | mapper | selection | total |
|---|---:|---:|---:|---:|
| RET@10% / 20% | 46 / 92 | 91 / 100 | 111 / 111 | 248 / 303 |
| FFO@10% / 20% | 46 / 92 | 81 / 102 | 2 / 2 | 130 / 196 |
| IGPS@10% / 20% | 46 / 92 | 307 / 656 | 81 / 162 | 435 / 909 |
| ORACLE@10% / 20% | 46 / 92 | 325 / 692 | 79 / 152 | 451 / 936 |
| EXH | 459 | 151 | 0 | 609 |

With the cached BLAS matcher, matching is cheap relative to re-running the mapper, so the closed loop costs more wall-clock than exhaustive matching at 20% (909 s vs 609 s). Saving wall-clock would need incremental mapping or fewer rounds.

**Prediction check.** Spearman ρ between the predicted and the ORACLE gain at IGPS round 0, median over the scenes: **ρ̃ = 0.742**. Per scene: courtyard 0.784, delivery_area 0.915, electro 0.592, facade 0.800, kicker 0.575, meadow 0.742, office 0.382, pipes 0.255, playground 0.844, relief 0.688, relief_2 0.671, terrace 0.834, terrains 0.762. Median ρ of the predicted vs real inlier counts: 0.802. Median ρ of o_ij vs the ORACLE gain: 0.754, so the overlap alone already ranks pairs about as well.

### Decision under the pre-registered rule

A_EXH = 0.9581. BL(0.10) = 0.7720 (RET), BL(0.20) = 0.8746 (RET).

| condition | value | holds? |
|---|---|---|
| K1: A_RET(0.20) ≥ A_EXH − 0.005 | 0.875 vs 0.953 | no |
| K1′: ORACLE − RET < 0.01 at 10% and 20% | +0.081, +0.071 | no |
| K2: IGPS − BL < 0.005 at 10% and 20% | +0.087, +0.016 | no |
| K3: ρ̃ < 0.3 and IGPS − BL < 0.01 at both | ρ̃ = 0.742 | no |
| GO: IGPS − BL ≥ 0.01 with ≥ 8/13 per-scene wins | 10%: +0.087, 12/13; 20%: +0.016, 3/13 | yes (at 10%) |
| GO: A_IGPS(0.20) ≥ A_EXH − 0.005 (headline) | 0.890 vs 0.953 | **no** |
| GO: ρ̃ ≥ 0.5 | 0.742 | yes |

**Verdict: INCONCLUSIVE.** No kill condition holds. IGPS clearly beats the open-loop baselines at small budgets: +0.087 AUC@5 at 10%, winning on 12 of 13 scenes, and tracking the oracle up to 15%. At 20% its margin shrinks to +0.016 and it wins on only 3 of 13 scenes. It is far from the headline claim of exhaustive accuracy with ≤20% of the pairs (0.890 vs 0.953), while the ORACLE nearly reaches it (0.946). The gap between IGPS and ORACLE at 20% comes mostly from three scenes:
- **terrains:** IGPS 0.384 vs ORACLE 0.972. The model stays split in 3 track components for rounds 0–9, and the predicted gain never picks the bridging pairs.
- **pipes:** 0.871 vs 0.888.
- **kicker:** 0.925 vs 0.973.

Caveat: the mapper is not monotone in the pair set. On facade, IGPS and ORACLE swing between 0.961 and 0.979 from one round to the next, and on electro IGPS scores 0.940 at 10% but 0.840 at 20%. So per-scene differences below about 0.02 are within run-to-run noise.

### Deviation: covariance bug fix and re-run of IGPS / ORACLE

**Crash.** Job 979552 crashed on **kicker** after IGPS round 0 (30 pairs), while building the state for round 1. `np.linalg.eigvalsh` raised "Eigenvalues did not converge" because Σ contained inf/NaN.

**Root cause.** The mapper kept cameras 0 and 9 registered at their π³-initialised poses, but filtered out all of their 3D points. Their rows in the reduced camera system S are therefore zero, so S has 7 + 2 × 6 = 19 null modes. The code removed only the 7 smallest eigenmodes, divided by exact zeros, and got inf, then NaN in the matrix product.

The same flaw hit round 0 of **pipes** (two track components, 12 + 2 cameras) and **meadow** (10 + 5) without raising an error. Each extra component adds 7 null modes. Their round-off eigenvalues (~1e-16 relative) were inverted into meaningless, huge variances. That affected the first batch and the round-0 Spearman ρ of those scenes. The checks used the saved models in `.../igps_pilot/runs`.

**Fix** (commit 1960235, `scripts/igps/igps.py`):
1. A registered camera that no 3D point links to another camera has no BA information. It is treated exactly as the protocol treats an unregistered camera: aligned π³ pose and prior σ (5°, 0.1 × radius). It is also excluded from the similarity alignment and the outlier flag.
2. Σ is computed per connected component of the track graph. For each component it is pinv(S_component) without **that component's** 7 gauge modes. This is the exact pseudo-inverse, since cross-component blocks of S are zero. The remaining eigenvalues are floored at 1e-12 × the component maximum: a damped inverse with λ = 1e-12·w_max that only touches numerically null modes. Normally the first non-gauge eigenvalue is ≥ 1e-9 × w_max.
3. A smaller component's placement relative to the largest is constrained only by the π³ initialisation, so the same prior is added to its cameras' blocks.

For a single, fully observed component, the result is identical to the pre-registered formula. That was the case for 72 of the 76 saved pre-fix rounds.

**Test.** `python/tests/test_igps_covariance.py` covers:
- synthetic cases: connected, which must equal the old formula; an unobserved camera; two components;
- a regression test on the saved crash state, `igps_pilot/crash_979552/kicker_IGPS_r0`, where the old formula is non-finite and `eigvalsh` raises. The new State is finite, with cameras 0 and 9 unconstrained and given the prior.

**Re-run.** For one consistent code version, all IGPS and ORACLE entries were discarded and re-run for all 13 scenes in job 983172. That includes the 4 scenes finished before the crash. The pre-fix entries are kept in commit d247607. EXH, RET and FFO do not use Σ and were not re-run. Rounds in the re-run that went through the new paths:
- electro r0: 3 components;
- kicker r0–r8: unconstrained cameras;
- meadow r0–r1: 2 components;
- pipes r0: 2 components;
- terrains r0–r10: 3 or 2 components.

**Analysis script.** `scripts/igps/analyze.py` was run for the first time here. Its wall-clock accounting was extended before use:
- it adds the scoring cost (coarse retrieval for RET, π³ overlap for FFO, IGPS and ORACLE) and a total;
- the closed-loop accounting of all mapper rounds up to the budget was checked and left as it was.

This affects only the secondary wall-clock numbers. The decision-rule code is unchanged.

### Compute

All of it ran on the cse595f26_class account (`sacct`):

| job | partition | resources | elapsed |
|---|---|---|---|
| 979550 (EXH, RET) | standard | 8 CPU | 16:06 |
| 979552 (FFO, crashed) | standard | 8 CPU | 6:15 |
| 983172 (FFO resume, IGPS, ORACLE) | standard | 8 CPU | 57:22 |
| 979551 (π³ prep) | gpu | 1 GPU + 4 CPU | 3:36 |

That totals ≈ 10.6 CPU-h and 0.06 GPU-h. No other account was used.

---

## Round 2 / Amendment B (pre-registered before any round-2 run)

Status: **pre-registered**. This section was committed before any round-2 job ran. Round-2 results are appended below it, and the rules here are not edited afterwards. Round 1's protocol, results and verdict above stay as they are.

### Why a round 2

Round 1 was INCONCLUSIVE. It found three weaknesses:
- **W1, disconnected models.** terrains scored 0.384 against 0.972 for ORACLE, because the model stayed split in 3 track components for rounds 0–9.
- **W2, wall-clock.** IGPS at 20% took 909 s against 609 s for exhaustive, because every round re-maps from the π³ poses.
- **W3, noise.** The mapper is not monotone in the pair set (±0.02 per scene).

Round 2 tests whether fixing W1 and W2 makes IGPS viable.

**Disclosure: diagnostics that informed the design.** These checks used only saved round-1 models and cached matches. No mapper was run.
- On terrains, 28 cross-component pairs share ≥ 50 points in the EXH model ("true bridges").
- Ranked by π³ overlap o_ij among the 576 cross-component pairs of the round-0 components, the best true bridge is 24th, then 29th and 34th. The strongest bridge, (8, 27) with 294 shared points, has o_ij = 0.
- Ranked by the coarse retrieval score, the true bridges are 1st, 2nd, 3rd, 5th and 7th.
- So the requested FF-overlap bridge score is the primary arm, and a retrieval-scored bridge arm is run only as a labelled exploratory arm. It is not used in the decision.

### Changes

**(a) Connectivity-aware selection.**
- **Components.** The camera graph links two cameras when they observe a common 3D point of the current model. Its components are those of round 1's `camera_components`. Unregistered cameras, and registered cameras with no shared point ("unconstrained", which get the round-1 prior covariance), are singleton components.
- **Reservation.** If there is more than one component, r = ⌈k/3⌉ of the round's k-pair batch is reserved for bridging pairs.
- **Bridging picks.**
  - The components other than the largest (largest by size, ties broken by smallest camera index) take turns.
  - On its turn, a component adds its highest-scoring unselected pair with exactly one camera in it. Only scores > 0 count, and ties are broken by pair index.
  - Turns continue until r pairs are picked or no candidates are left. Unused reserved slots go back to the greedy step.
- **Bridge score.**
  - IGPS2: the π³ overlap o_ij, i.e. FFO's score.
  - ORACLE2: the pair's number of cached raw matches.
  - IGPS2R (exploratory): the coarse retrieval score. Its coarse-matching cost is charged for every pair whose score was looked up.
- **Greedy step.** The bridging pairs are folded into Σ first, with the same Woodbury update as round 1. The remaining k − r pairs are then chosen greedily by gain exactly as in round 1.
- With a single component, selection is identical to round 1.
- The Fiedler-value alternative is not used. With λ₂ = 0 on a disconnected graph, its first-order gain for a bridging edge reduces to the predicted edge weight, which is a monotone function of o_ij and the axis angle. So it would rank the same pairs as the overlap score.

**(b) Warm-started mapping.** New `sfm map` options are `--warm-start DIR`, `--verified-cache FILE` and `--save-verified FILE` (`MapExtras` in `include/sfm/incremental_sfm.hpp`).
- **Round 0** is the round-1 cold run: the hybrid schedule from the π³ poses. It also saves the verification of every pair.
- **Every later round reuses the previous round's verification.** A pair is verified once, the first time it is matched, and its inliers, or its failure, are kept.
- **Warm round.** If every new pair of the batch lies inside one component of the previous model, the mapper starts from the previous model:
  - cameras with ≥ `pnp_min_inliers` observations, and the two gauge cameras, keep their pose;
  - the previous 3D points are re-attached to the rebuilt tracks: each point goes to the track that holds most of its observations;
  - new tracks are triangulated at the final 4 px gate, then track completion runs;
  - one global BA runs from that state;
  - the other cameras (weakly supported or not registered before) go through PnP registration with local BA;
  - a final refinement runs.
  - Both global BAs are capped at `warm_ba_iterations` = 15 LM iterations, against 15 + 15 + 50 + 50 for the cold schedule. Gauge and all other options are those of `hybrid_best`.
- **Re-anchoring round.** If a new pair links two different components, including singletons, a 4 px gate from the old relative placement would reject the bridging tracks. That round therefore runs the round-1 hybrid schedule with the shrinking 64 → 4 px gate, with two differences:
  - it is initialised from the current State poses (BA poses for constrained cameras, aligned π³ poses for the others), not from the raw π³ poses;
  - it uses the verification cache.

**(c) Noise.**
- Primary arms: IGPS2 and ORACLE2 are repeated with mapper seeds 1 and 2, up to 20% of the pairs. `--opt seed=s` shifts all RANSAC seeds.
- Baselines: RET, FFO (at 10% and 20%) and EXH are repeated with seeds 1 and 2.
- Seed 0 is round 1's seed, so seed-0 RET/FFO/EXH are round 1's runs.

Everything else is as in round 1:
- data, features, budgets and metric;
- the start tree, the batch-size rule and the truncation to budget levels;
- the predicted and oracle Fisher blocks, the covariance (including the 1960235 fix) and the outlier flag;
- ρ̃ at round 0, which is identical in both rounds because round 0 is unchanged.

### Arms

| arm | gain | bridging (a) | mapping (b) | role |
|---|---|---|---|---|
| IGPS2 | predicted (π³) | o_ij | warm / re-anchor | **primary, decides** |
| ORACLE2 | real matches | raw match count | warm / re-anchor | upper bound, K1′ |
| IGPS2B | predicted | o_ij | cold (round 1) | ablation: (a) only |
| IGPS2W | predicted | off | warm / re-anchor | ablation: (b) only |
| IGPS2R | predicted | retrieval score (charged) | warm / re-anchor | exploratory, not in the decision |
| EXH2 | – | – | cold, all pairs | re-times EXH in the same job for W |

RET, FFO, EXH and the round-1 IGPS / ORACLE numbers are round 1's seed-0 runs.

### Round-2 decision rule

Notation:
- A_X(f) is the mean AUC@5 over the 13 scenes, as in round 1.
- BL(f) = max(A_RET(f), A_FFO(f)), using round 1's values.
- A_IGPS,r1(0.20) = 0.890 (summary.json: `table["IGPS@0.2"]`).

**KILL** if any of these holds:
- K1 as in round 1;
- K1′ with ORACLE2 in place of ORACLE;
- K2 and K3 with IGPS2 in place of IGPS;
- **K4, the fixes do not move the 20% mean:** A_IGPS2(0.20) − A_IGPS,r1(0.20) < +0.02.

**GO** only if all of these hold. They are round 1's GO criteria, unchanged, with IGPS2 in place of IGPS, plus W:
- No kill condition holds.
- A_IGPS2(f) − BL(f) ≥ 0.01 at f = 0.10 or f = 0.20.
- At that f, IGPS2 ≥ BL per scene on ≥ 8 of 13 scenes.
- A_IGPS2(0.20) ≥ A_EXH − 0.005.
- ρ̃ ≥ 0.5.
- **W, wall-clock:** IGPS2's total time at 20% is below exhaustive's.
  - IGPS2's time is matching (cached per-pair rate × pairs) + all mapper runs up to the budget + selection (π³ overlap + closed-loop selection), as in round 1.
  - Exhaustive's time is the matching of all pairs + the EXH2 mapper run, timed in the same job.

If all accuracy criteria hold but W fails, the verdict is INCONCLUSIVE. **INCONCLUSIVE** otherwise.

**Robustness.** The rule is applied twice:
1. to the seed-0 runs (primary, comparable to round 1);
2. to the per-scene means over seeds 0, 1 and 2 of IGPS2, ORACLE2, RET, FFO and EXH. K4 still compares against round 1's single run; ρ̃ and W are unchanged.

The reported verdict is the less favourable of the two, in the order KILL < INCONCLUSIVE < GO.

**What follows:**
- KILL ends IGPS as the method of the paper; the next method or topic is chosen.
- GO moves IGPS to a full study.
- INCONCLUSIVE goes back to the user with the evidence.

As in round 1, a bug that forces a re-run is logged as a deviation below; the rule does not change.

Implementation and tests:
- `scripts/igps/igps.py`: `closed_loop2`, `bridge_pairs`, `component_labels`, `greedy_batch(forced=...)`, `run_mapper(warm=, cache=, ...)`;
- `src/incremental_sfm.cpp`: `Mapper::warm_start` and the verification cache;
- `python/tests/test_igps_round2.py`: bridging, forced greedy, the quaternion writer, and the mapper on a synthetic scene (verification cache, warm start accuracy, PnP registration of an image missing from the previous model);
- the job is `slurm/igps/run_r2.sbatch`;
- the analysis is `python scripts/igps/analyze.py --round 2`, which writes `results/igps/summary_r2.{json,md}` and `igps_curve_r2.png`.

## Round 2 results (job 990697, 2026-12-14)

The full tables are in `results/igps/summary_r2.md` and the decision quantities in `results/igps/summary_r2.json`. `analyze.py --round 2` produced both inside the job.

![AUC@5 vs pair budget, round 2](results/igps/igps_curve_r2.png)

### Verdict: **INCONCLUSIVE**

seed 0 and the 3-seed mean give the same result.

| rule | seed 0 | 3-seed mean | result |
|---|---|---|---|
| K1–K3 (round 1 kills) | none | none | not killed |
| K4: IGPS2@20% − 0.890 ≥ +0.02 | +0.048 | +0.047 | not killed |
| GO margin and wins vs max(RET, FFO) | only at 10%: 12/13 wins | only at 10%: 12/13 wins | partial |
| GO headline: IGPS2@20% ≥ 0.953 | 0.938 | — | **✗** |
| GO ρ̃ (IG vs oracle rank agreement) | 0.742 | — | ✓ |
| GO W: IGPS2 total time at 20% < EXH2 (same job) | 1201 s vs 718 s | — | **✗** |

### Round 1 → round 2 (mean AUC@5 over 13 scenes, seed 0; EXH 0.958)

| selector | 10% | 20% |
|---|---|---|
| IGPS | 0.859 → **0.851** | 0.890 → **0.938** |
| ORACLE | 0.853 → 0.903 | 0.946 → 0.951 |
| IGPS2B (bridging only) | 0.849 | 0.936 |
| IGPS2W (warm start only) | 0.842 | 0.883 |
| IGPS2R (retrieval bridging, exploratory, not in the decision) | 0.904 | 0.935 |

### Reading

- **Bridging fixes W1, the disconnected components; the warm start does not help accuracy.**
  - On terrains at 20%, AUC@5 goes from 0.384 to 0.956 (EXH 0.967).
  - Almost all of the gain at 20% comes from bridging: IGPS2B reaches 0.936, while IGPS2W reaches only 0.883.
  - At 10%, terrains stays at 0.386. Only retrieval-scored bridging and ORACLE2 fix it there, which matches the pre-registration note that π³ overlap ranks the true bridges low on terrains.
- **The remaining gap to the headline (0.938 vs 0.953) is in a few hard scenes:**

  | scene | IGPS2@20% | EXH |
  |---|---|---|
  | pipes | 0.870 | 0.965 |
  | electro | 0.888 | 0.922 |
  | meadow | 0.863 | 0.920 |
  | office | 0.836 | 0.867 |

  ORACLE2 also stays below EXH on pipes (0.936), so part of this gap is the budget itself.
- **Seed noise** for IGPS2 at 20% is small. The sd per scene is 0.025 on office, 0.024 on electro, 0.019 on meadow, 0.009 on kicker, and ≤ 0.006 elsewhere.
- **W fails clearly, so the closed loop does not pay for itself on 9–42-image scenes.**
  - IGPS2 at 20% costs 1.67× exhaustive: matching 92 s, mapper 734 s, selection 374 s.
  - Warm rounds roughly halve each round's mapper time. But re-anchor rounds cost a full cold run, and the 11–14 rounds of selection add up.
  - The cached BLAS matcher takes about 50 ms per pair, so matching only 20% of the pairs saves just 367 s.
  - The wall-clock argument could only work on much larger scenes (150–300 images), where exhaustive matching grows quadratically. That was not tested.

### Deviations

- **Account and node.** 990697 was submitted to cse595 with a 7 h limit, but that account caps jobs at 4 h, so it never started there. The coordinator moved it to cse584f26_class with `scontrol`.
  - It ran on a slower node: the EXH mapper took 259 s here, against 151 s in round 1.
  - So W is judged against EXH2, re-timed in the same job, as pre-registered.
- **IGPS2R** was added as an exploratory arm and is not used in the decision. The pre-registration says why.

### Compute

| job | account | elapsed | CPUs | CPU-h |
|---|---|---|---|---|
| 990697 | cse584f26_class (standard) | 3:36:28 | 8 | ≈ 28.9 |

No GPU was used.
