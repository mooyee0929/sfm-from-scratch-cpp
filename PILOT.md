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
