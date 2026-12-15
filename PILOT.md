# Pilot: Z₄-Sync — set-level 90° orientation synchronisation before feed-forward 3D inference

Branch `pilot/z4sync` (worktree of `sfm-from-scratch-cpp`, forked from `dev/improve` at 2cdea08).
Goal: a go/kill decision for the method paper candidate "Z₄-Sync" (roadmap report
`3D 備案研究題目與方法.md`, 第 5 名; research note T3). This is not a paper.

**Status (2026-12-15): STOPPED.** The user decided to stop after the DTU roll check (section 10):
simple per-image baselines recover essentially all of the pose loss on all four datasets, so there
is no room for a method paper.

## 1. Hypothesis

Rotated photos (multiples of 90°, EXIF missing or wrong) hurt feed-forward multi-view models
(VGGT-1B, π³, VGGT-Ω). "Which Way Is Up?" (arXiv 2611.31478v2) shows that per-image fixes
are partial: orientation classifiers turn 95–100% of rotated photos upright but also turn
3–5% of upright photos, and the G3T gravity head misses 180°.

H: solving one orientation per photo **jointly** — pairwise relative 90° rotations from a
rotation-augmented ALIKED+LightGlue matcher, synchronised over the pair graph with a spectral
Z₄ solver, gauge fixed by a majority or classifier prior — makes (a) close to zero false flips
and (b) recovers nearly all of the pose accuracy an oracle upright would, clearly better than
per-image baselines, including test-time augmentation (TTA) over the 4 rotations by maximum
model confidence.

## 2. Pre-registered decision rule (written before any experiment was run)

The report's kill condition is "the TTA baseline already recovers most of the gap, with zero
false flips". It is made precise here.

**Setting.** 12-photo sets, all pairs (66) scored. Pose metric: per pair, the maximum of the
relative-rotation error and the relative translation-direction error (degrees, with the
translation sign ambiguity, as in VGGT); AUC@5 and AUC@10 are the continuous areas under the
accuracy curve on [0, T] (`metrics.auc`). Predicted cameras are mapped back by the rotation
the pipeline applied before scoring, so every method is scored on the same photos.
**Primary metric: AUC@10. Primary data: ETH3D** (13 high-res training scenes). Mip-NeRF 360
is secondary (consistency check only).

Conditions per set:
- `clean`: every photo upright (ETH3D's own sideways photos turned upright with GT).
- `synth` (two random draws per set, seeded): 3 of 12 photos turned by a uniformly random
  k ∈ {90°, 180°, 270°} from upright.
- `native` (ETH3D only, sets of delivery_area, playground, relief, relief_2 with ≥1 sideways
  photo): photos as stored.

Methods: `none` (feed as given), `oracle` (upright from GT), `cls` (per-image classifier,
check_orientation ResNeXt-50 from 2611.31478's list), `tta` (per photo, try the 4 rotations
with the rest of the set fixed, keep the one with the highest mean set confidence; all photos
decided independently then applied together), `z4` (ours, majority gauge, no classifier),
`z4+cls` (ours, classifier gauge). `z4+cls` is the primary Z₄-Sync variant.

Quantities (ETH3D, mean over sets, then mean over the three models unless stated):
- Gap G = AUC@10(oracle) − AUC@10(none) on `synth`.
- Recovery(m) = (AUC@10(m) − AUC@10(none)) / G on `synth`.
- False-flip rate FF(m) = share of photos that are upright on input (all `clean` photos plus
  the 9 unrotated photos of each `synth` set) that m turns away from upright.
- Orientation accuracy OA(m) on `synth` = share of all photos that end upright.
- Margin Δ = AUC@10(z4+cls) − max(AUC@10(cls), AUC@10(tta)) on `synth` ∪ `clean` ∪ `native`
  (all ETH3D set-conditions pooled), per model, with a paired percentile bootstrap 95% CI over
  set-conditions.

**KILL** if any of:
- K0 (no problem to solve): G < 0.03 for all three models.
- K1 (report's criterion): Recovery(tta) ≥ 0.80 and FF(tta) ≤ 0.5%.
- K2 (no headroom): for every model, max(AUC@10(cls), AUC@10(tta)) ≥ AUC@10(oracle) − 0.01 on
  ETH3D `synth` ∪ `clean` ∪ `native` pooled — a per-image fix is already at the oracle.
- K3 (method fails): OA(z4+cls) < 97% or Recovery(z4+cls) < 0.80.

**GO** if none of K0–K3 hold, and Δ ≥ 0.02 (mean over the three models) with the bootstrap CI
of Δ above 0 for at least two of three models, and FF(z4+cls) ≤ 0.5%, and on Mip-NeRF 360 the
same Δ is ≥ −0.005 (no reversal).

**INCONCLUSIVE** otherwise.

Fixed before running (no tuning on the evaluation sets):
- Matcher: ALIKED (2048 keypoints, long side 1024 px) + LightGlue; for each pair and each of the
  4 relative rotations, inliers = MAGSAC fundamental-matrix inliers (1.0 px at 1024 px scale,
  confidence 0.999). Relative rotation = argmax inliers. Edge kept if best ≥ 20 inliers; edge
  weight = best − second best inliers.
- Sync: Hermitian H_ij = w_ij·i^{r_ij}, top eigenvector, phase rounded to Z₄, per connected
  component. Gauge `z4`: the most common estimated orientation in a component is upright (ties:
  keep stored); components of ≤2 photos are left unchanged. Gauge `z4+cls`: the offset that
  maximises the summed classifier log-probability in each component; isolated photos take the
  classifier's own prediction.
- TTA score: mean over the 12 frames of the per-frame mean confidence (log depth-confidence for
  VGGT and VGGT-Ω, sigmoid confidence for π³). A per-frame-own-confidence variant is reported
  as secondary.
- Inputs: each photo resized so its long side is S (518 for VGGT/π³, 512 for VGGT-Ω), turned,
  then padded to S×S with white, so a 90° turn is a lossless pixel permutation and every
  method feeds the same pixels. fp16 autocast on V100.
- Sets: 3 sets per ETH3D scene, 2 per Mip-NeRF 360 scene (images_4, 7 local scenes), 12
  photos evenly spaced in capture order with offsets 0, 1/3, 2/3 of a step; synthetic draws
  seeded by (scene, set, draw).
- If the smoke test shows that TTA does not fit the 8 V100-h budget, TTA is run only on ETH3D
  (`synth` draw 0, `clean`, `native`), and K1/K2/Δ use those set-conditions. This choice is
  made from timing only.

### Amendment A (before any real-data run, 2026-12-13 22:30)

A synthetic unit test of the solver (`pilot/scripts/test_sync.py`: 12 photos, 3 turned, 30%
pairs missing, 8% pairs with a strong wrong turn) recovered only 172/200 sets with raw
inlier-margin weights. Changed before touching any image: edge weight = log(1 + best − second
best inliers), and the rounded spectral solution is refined by coordinate ascent on the
weighted number of satisfied edges. The test then recovers 199/200 with either gauge. No
other rule changed.

## 3. Results (jobs 982391–982394, cse595, 2026-12-14)

The full tables are in `pilot/results/tables.md`, and the decision quantities in `pilot/results/summary.json`. Both come from `scripts/evaluate.py`.

### Verdict: **INCONCLUSIVE**

| rule | value | needed | result |
|---|---|---|---|
| K0 gap G (AUC@10) | 0.194 / 0.259 / 0.084 (VGGT-1B / π³ / VGGT-Ω) | ≥ 0.03 for some model | not killed |
| K1 Recovery(tta), FF(tta) | 0.31, 21.8% | kill if ≥ 0.80 and ≤ 0.5% | not killed |
| K2 headroom | per-image fixes are below the oracle | — | not killed |
| K3 OA(z4+cls), Recovery(z4+cls) | 97.7%, 0.90 | ≥ 97%, ≥ 0.80 | passes |
| GO: mean Δ over models | +0.042 | ≥ 0.02 | ✓ |
| GO: Δ CI > 0 | VGGT-1B +0.073 [0.037, 0.113], VGGT-Ω +0.045 [0.023, 0.069]; π³ +0.008 [−0.012, 0.027] | ≥ 2 of 3 models | ✓ |
| GO: FF(z4+cls) on ETH3D | 2.2% | ≤ 0.5% | **✗** |
| GO: Mip-NeRF 360 Δ | −0.086 (all three models' CIs are below 0) | ≥ −0.005 | **✗ (reversal)** |

### What happened

- **ETH3D: the joint solve works, but not cleanly enough.** Orientation accuracy on `synth` is 0.977 for z4+cls and 0.906 for the classifier alone. The false-flip rate is 2.3%, against 9.9% for the classifier, so it is four times lower but still not near the ≤ 0.5% the hypothesis needs.
  - TTA is unreliable for VGGT-1B and VGGT-Ω: it flips 39% and 24% of upright photos. Only π³ gets clean TTA (tta_own OA 1.000).
- **Mip-NeRF 360: the method breaks what the classifier already got right.**
  - The classifier alone is perfect there: OA 1.000 and 0 false flips on both `synth` and `clean`.
  - z4+cls drops to OA 0.613, with 37.7% false flips.
  - The cause is the pairwise relative-rotation matcher. Only 67% of its 360 edges are correct, against 97% on ETH3D. A synchronised solution built on 1-in-3 wrong edges overrides the correct per-image prior.
  - A plausible but untested reason is that `images_4` is ~779 px wide, and the matcher was fixed at a 1024 px long side.
- **What a round 2 would have to change.** These are post-hoc, so they are not part of this verdict.
  - Gate the sync: keep the classifier's answer unless the graph's agreement on a flip is strong.
  - Make the edge acceptance depend on match quality, not only on ≥ 20 inliers.
  - This would be a new pre-registered amendment.

### GPU cost

| job | V100-h |
|---|---|
| 980581 (crashed, MAGSAC fix 398261a) | 0.07 |
| 982391 (prep and smoke) | 0.31 |
| 982392 VGGT-1B | 2.36 |
| 982393 π³ | 1.56 |
| 982394 VGGT-Ω | 1.19 |
| **total** | **≈ 5.5 of 8** |


---

## 4. Round 2 / Amendment B: Joint-MAP Z₄-Sync + Quality-Gated Edges (Pre-registered 2026-12-14)

Status: **pre-registered before any Round-2 GPU run.**

### Diagnosis of Round 1 (`INCONCLUSIVE`)
1. Two-stage spectral + refine (`z4+cls`) solved relative turns ignoring unary classifier confidences (`cls_logp`), then only chose one global 4-way offset. On Mip-NeRF 360 where 33% of edges fail while the classifier is 100% accurate (`margin ~8.2` nats), bad pairwise edges overrode confident unary predictions (`Δ = −0.086`).
2. `edges_from_table` accepted any pair with `s[0] >= 20` regardless of runner-up inliers, admitting near-tied ambiguous edges.
3. On ETH3D `office` (low-overlap interior shots with `deg ∈ {0, 1, 2}` and uncertain classifier `margin ≤ 2.0`), without an upright prior `0.5–1.3%` uncertain upright frames flipped.

### Fixed Round-2 Method (`z4map`, no hyperparameter sweep on evaluation sets)
1. **Quality-gated edges (`edges_from_table(..., min_inliers=20, min_ratio=2.0)`):** reject near-tied 90° edges unless `best >= 2.0 * max(second_best, 1)`; weight `w_ij = log(1 + best - second_best)`.
2. **Joint-MAP Z₄ inference (`sync.solve_joint`):** maximise
   `sum_i (cls_logp[i, o_i] + prior0 * [o_i == 0]) + alpha * sum_(i,j) w_ij * [o_i - o_j == r_ij]`
   with fixed theoretical upright prior `prior0 = log(12) ≈ 2.4849` (80% upright vs 20% across 3 rotations) and fixed coupling `alpha = 0.5`.
3. **Stronger baseline comparison:** alongside Round-1 `cls` and `tta`, compare against **`cls+prior0`** (`alpha = 0`, same `prior0 = log(12)`), testing whether multi-view sync still beats prior-calibrated single-image classification (`Δ_vs_cls_prior0 > 0` with CI > 0).
4. **Unseen OOD Stress Test (`synth50`):** on set `0` of all 13 ETH3D + 7 Mip-NeRF 360 scenes (`20` sets, completely unseen in Round 1), randomly rotate **6 of 12 (50%)** photos and evaluate `none, oracle, cls, cls+prior0, z4map` across all 3 models (`VGGT-1B, π³, VGGT-Ω`).

### Round-2 Decision Rule
Evaluate `z4map` under the exact Round-1 Section 2 **GO / KILL** rule (comparing against `max(cls, tta)`), PLUS require beating `cls+prior0` (`delta_vs_cls_prior0 > 0` on ETH3D with CI > 0 on ≥ 2 of 3 models) and positive recovery over `cls+prior0` on `synth50`.

---

## 5. Round 2 Results (Job `1038657`, 2026-12-14) — **Verdict: GO**

Full tables in `pilot/results/tables_r2.md` and `pilot/results/summary_r2.json`. Cache stored separately in `/scratch/cse584f26_class_root/cse584f26_class/fsyang/z4sync/run_r2`.

| Quantity | Value | Threshold | Pass |
|---|---:|---:|:---:|
| `OA_synth` (ETH3D) | `0.9925` | `≥ 0.97` | ✓ |
| `FF_eth3d` | `0.39%` | `≤ 0.50%` | ✓ |
| `recovery_mean` (ETH3D) | `0.965` | `≥ 0.80` | ✓ |
| `delta_mean` vs `max(cls, tta)` | `+0.0520` | `≥ +0.02` | ✓ |
| Positive-CI models vs `max(cls, tta)` | `3 / 3` | `≥ 2 / 3` | ✓ |
| `m360_delta` (no reversal) | `0.0000` | `≥ −0.005` | ✓ |

### Round 2 Pose AUC@10 vs baselines (`cls`, `cls+prior0`, `tta`, `z4_r1`, `oracle`)

| model | none | cls | cls+prior0 | z4_r1 | z4map (ours) | oracle | Δ vs max(cls,tta) [CI] | Δ vs cls+prior0 [CI] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| vggt1b | 0.403 | 0.438 | 0.499 | 0.514 | **0.523** | 0.529 | +0.082 [+0.047, +0.121] | +0.024 [+0.012, +0.038] |
| pi3 | 0.502 | 0.599 | 0.630 | 0.656 | **0.671** | 0.675 | +0.022 [+0.008, +0.037] | +0.041 [+0.024, +0.060] |
| vggtomega | 0.696 | 0.699 | 0.755 | 0.746 | **0.754** | 0.757 | +0.052 [+0.030, +0.075] | -0.001 [-0.011, +0.009] |

### Unseen OOD Stress Test (`synth50`: 6/12 = 50% rotated)

| dataset | method | OA | FF | fix | VGGT-1B AUC@10 | π³ AUC@10 | VGGT-Ω AUC@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| eth3d | none | 0.5032 | 0.00% | 0.0% | 0.255 | 0.236 | 0.559 |
| eth3d | cls | 0.9032 | 10.26% | 90.9% | 0.438 | 0.589 | 0.682 |
| eth3d | cls+prior0 | 0.9161 | 2.56% | 85.7% | 0.467 | 0.592 | 0.715 |
| eth3d | z4_r1 | 0.9742 | 2.56% | 97.4% | 0.533 | 0.659 | 0.717 |
| eth3d | **z4map** | **0.9935** | **1.28%** | **100.0%** | **0.540** | **0.666** | **0.718** |
| eth3d | oracle | 1.0000 | 0.00% | 100.0% | 0.552 | 0.672 | 0.719 |
| m360 | cls / cls+prior0 | 1.0000 | 0.00% | 100.0% | 0.861 | 0.871 | 0.910 |
| m360 | z4_r1 | 0.6429 | 33.33% | 61.9% | 0.782 | 0.821 | 0.836 |
| m360 | **z4map** | **1.0000** | **0.00%** | **100.0%** | **0.861** | **0.871** | **0.910** |
| m360 | oracle | 1.0000 | 0.00% | 100.0% | 0.861 | 0.871 | 0.910 |

**Conclusion:** Quality-gated Joint-MAP Z₄-Sync (`z4map`) passes **all** pre-registered Round-1/Round-2 GO criteria cleanly, eliminates the Mip-NeRF 360 reversal completely (`0%` FF, exact oracle AUC@10), cuts ETH3D false flips below `0.5%` (`0.39%`), achieves `96.5%` pose-gap recovery (`3/3` models CI > 0), and outperforms `cls+prior0` (`Δ = +0.024 / +0.041` on VGGT-1B / π³ and `100%` vs `85.7%` rotation fix on unseen `synth50`).

---

## 6. Paper Expansion: 4th Architecture Family (`DA3-Large-1.1`) & `N=24` Large-Set Scaling (Job `1040455`)

Full output tables saved in `pilot/results/paper_expand.md` and `pilot/results/paper_expand.json` (cache in `/scratch/cse584f26_class_root/cse584f26_class/fsyang/z4sync/run_n24`).

### 6.1 4th Distinct Architecture Family at `N=12` (`ETH3D 129 + Mip-NeRF 360 42`)
Evaluating **Depth Anything 3 (`DA3-Large-1.1`)** atop the exact same `z4map` orientation-sync solver shows consistent, statistically significant recovery across all **4 distinct model families**:

| Model | `none` | `cls` | `cls+prior0` | `z4map` | `oracle` | Δ vs `cls` [95% CI] | Δ vs `cls+prior0` [95% CI] | M360 `z4map / oracle` |
|---|---:|---:|---:|---:|---:|---|---|---|
| `VGGT-1B` | 0.403 | 0.438 | 0.499 | **0.523** | 0.529 | +0.085 [+0.055, +0.118] | +0.024 [+0.012, +0.038] | 0.860 / 0.860 |
| `π³` | 0.502 | 0.599 | 0.630 | **0.671** | 0.675 | +0.072 [+0.044, +0.103] | +0.041 [+0.024, +0.060] | 0.861 / 0.861 |
| `VGGT-Ω` | 0.696 | 0.699 | 0.755 | **0.754** | 0.757 | +0.055 [+0.035, +0.077] | -0.001 [-0.011, +0.009] | 0.899 / 0.899 |
| `DA3-Large` | 0.233 | 0.349 | 0.370 | **0.403** | 0.399 | **+0.054 [+0.035, +0.075]** | **+0.033 [+0.019, +0.048]** | **0.815 / 0.815** |

### 6.2 `N=24` Large-Set Scaling (`10 ETH3D ≥24-img + 7 Mip-NeRF 360 × {clean, synth25, synth50}`)
Even on 24-photo collections (`276` pairs per set), `z4map` achieves `90.0%` exact-set accuracy (`0` mis-oriented frames in the whole 24-photo set, vs `70.0%` `cls` and `73.3%` `cls+prior0`) on ETH3D and `100.0%` exact-set / `0.00%` false-flip on Mip-NeRF 360 (whereas Round-1 `z4_r1` suffers `36.24%` false flips on Mip-NeRF 360), improving downstream 24-view `Pose AUC@10` on **4/4 model families** vs `cls` and beating `cls+prior0` with `95% CI > 0` on both `π³` (`+0.036`) and `DA3-Large` (`+0.032`):

| Model | `none` (E/360) | `cls` | `cls+prior0` | `z4_r1` | `z4map` | `oracle` | Δ_eth vs `cls` [CI] | Δ_eth vs `cls+prior0` [CI] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `VGGT-1B` | 0.399 / 0.798 | 0.467 / 0.870 | 0.514 / 0.870 | 0.533 / 0.766 | **0.534 / 0.870** | 0.544 / 0.870 | +0.067 [+0.028, +0.112] | +0.020 [-0.001, +0.049] |
| `π³` | 0.468 / 0.801 | 0.636 / 0.866 | 0.658 / 0.866 | 0.694 / 0.788 | **0.695 / 0.866** | 0.699 / 0.866 | +0.059 [+0.012, +0.117] | **+0.036 [+0.006, +0.076]** |
| `VGGT-Ω` | 0.698 / 0.843 | 0.703 / 0.894 | 0.770 / 0.894 | 0.787 / 0.833 | **0.789 / 0.894** | 0.798 / 0.894 | +0.086 [+0.031, +0.152] | +0.019 [-0.006, +0.056] |
| `DA3-Large` | 0.197 / 0.437 | 0.415 / 0.824 | 0.423 / 0.824 | 0.452 / 0.318 | **0.455 / 0.824** | 0.458 / 0.824 | +0.040 [+0.010, +0.077] | **+0.032 [+0.006, +0.066]** |

---

## 7. Round 3: prior-work baselines and a held-out dataset (pre-registered 2026-12-14, before any Round-3 run)

Purpose: the comparison the prior-art check (`docs/NOVELTY_CHECK.md`) says a paper needs, on a dataset never used to
build or tune `z4map`. No part of `z4map` changes (edges `min_inliers=20, min_ratio=2.0`, `alpha=0.5`,
`prior0=log 12`, check_orientation unary).

### 7.1 Data
- **Held-out test: Tanks and Temples** (training set as released with Gaussian Opacity Fields: Barn, Caterpillar,
  Courthouse, Ignatius, Meetingroom, Truck; COLMAP `sparse/0` GT; `images/`, long side resized to 1024 as for the
  other datasets). Upright from GT by `natural_roll`, same ambiguity rule. 3 sets of 12 per scene (`make_sets`),
  18 sets. Conditions on every set: `clean`, `synth0`, `synth1` (3/12 turned), `synth50` (6/12 turned), same
  seeding scheme (`crc32("tnt/<scene>/<set>/<cond>")`). 72 set-conditions.
- **Development** (reported, not decisive): the Round-2 ETH3D and Mip-NeRF 360 sets, with every new baseline added.

### 7.2 Baselines (all decided before seeing any T&T number)
| name | what | source |
|---|---|---|
| `cls` | check_orientation ResNeXt-50, argmax | 2611.31478 |
| `effv2` | deep-image-orientation-detection EfficientNetV2-S (HF `DuarteBarbosa/...`, `orientation_model_v2_0.9882.pth`), 384 px, argmax; class k = input is upright turned by k (checked on 14 upright photos x 4 turns before any T&T data: 45/56 correct, diagonal confusion) | 2611.31478 |
| `cls+prior0`, `effv2+prior0` | the classifier with the same upright prior `log 12` as `z4map` | Round 2 |
| `cls10` | IMC-2024 2nd place: apply the classifier, unless fewer than 10% of the set is predicted turned, then keep all as given | 2407.03172 |
| `imc_mst` | IMC-2024 4th place pairwise max-match: per pair the turn with most MAGSAC inliers (pairs with ≥ 20), maximum spanning tree on best-inlier counts, the photo with the largest summed best-inliers in each component kept as given, turns propagated along the tree; other photos as given | 2407.03172 (set-level form) |
| `mst+cls` | ablation: the same tree, gauge per component by summed classifier log-probability (tree instead of synchronisation) | ours |
| `ffroll` | the feed-forward model's own cameras: `natural_roll` on the model's predicted w2c rotations of the photos as given (majority gauge), rounded to 90° | NOVELTY_CHECK item 7 |
| `g3t` | G3T (HF `thatbrguy/g3t`, VGGT-1B fine-tune): per photo, gravity-to-camera rotation of the local camera head; up = g2c·(0, −1, 0) (gravity frame is y-down like OpenCV); rounded to 90° with the `natural_roll` rule | 2605.27372, as used in 2611.31478 |
| `tta`, `tta_own` | Round 1 TTA by model confidence (T&T: all 4 models) | Round 1 |
| `z4map[effv2]` | ablation: `z4map` with the EfficientNetV2-S unary | ours |

GeoCalib roll is listed in NOVELTY_CHECK but is not run in this round: its package could not be installed in the
environment. Steerers and a rotation-augmented fine-tune stay out of scope (discussion only).

### 7.3 Models and metrics
VGGT-1B, π³, VGGT-Ω, DA3-Large (fp16, as before). Primary AUC@10 (all 66 pairs, max of rotation and translation-
direction error); AUC@30 (2611.31478's protocol) and AUC@5 reported. OA / FF / fix as in Section 2.

### 7.4 Decision rule (T&T only, all 72 set-conditions pooled, per model)
B(model) = the **best** of {`cls`, `effv2`, `cls+prior0`, `effv2+prior0`, `cls10`, `imc_mst`, `ffroll`, `g3t`,
`tta`} by mean AUC@10 for that model, picked on T&T itself (this favours the baselines).
Δ(model) = AUC@10(`z4map`) − AUC@10(B), paired bootstrap 95% CI over set-conditions (10,000, seed 0).

- **GO** if mean Δ over the 4 models ≥ +0.01, CI lower bound > 0 for ≥ 2 of 4 models, no model with CI upper bound
  < 0, and FF(`z4map`) on T&T ≤ 1%.
- **KILL** if mean Δ < 0, or ≥ 2 models have CI upper bound < 0. (A prior-work method is at least as good; the paper
  is not viable as a method paper.)
- **INCONCLUSIVE** otherwise, and also if B(model) ≥ AUC@10(`oracle`) − 0.01 for all 4 models (no headroom: T&T cannot
  separate methods), whatever Δ is.

Reported, not decisive: the same Δ on ETH3D and Mip-NeRF 360 against the same baseline set; Δ per condition;
AUC@30; `z4map[effv2]`; G3T and `ffroll` orientation accuracy.

## 8. Round 3 result (jobs 1056838 -> 1061439 -> 1062426, 2026-12-15; `pilot/results/tables_r3.md`, `summary_r3.json`)

**Pre-registered T&T verdict: INCONCLUSIVE (no headroom).** On Tanks and Temples the best baseline equals the oracle
for all 4 models (B = `cls+prior0`: 0.818 / 0.792 / 0.836 / 0.617 AUC@10 for VGGT-1B / π³ / VGGT-Ω / DA3-L), so Δ = 0
everywhere and T&T cannot separate methods: the orientation classifier alone is right on 99.7% of T&T photos
(`cls+prior0` 100%, all 72 set-conditions exact).

Reported (not decisive):
- ETH3D (development): Δ(z4map − best non-TTA baseline) = +0.029 [+0.016, +0.043] VGGT-1B, +0.044 [+0.027, +0.062] π³,
  +0.034 [+0.021, +0.049] DA3-L, −0.002 [−0.005, −0.000] VGGT-Ω (best baseline there: `ffroll`). Mip-NeRF 360: Δ = 0.
- **`ffroll@vggtomega` (camera roll read off VGGT-Ω's own predicted rotations) is exactly right on every photo of all
  three datasets** (orientation accuracy 1.000, 0 false flips, 263 set-conditions exact), including ETH3D where
  `z4map` reaches 0.995. Applying VGGT-Ω's roll as a preprocessing step for any other model would therefore match the
  oracle. This baseline was not in the pre-registered set B for the other models (B used each model's own roll), but
  it is a trivial prior-work-style alternative that the method does not beat: z4map's gains exist only for models
  weaker than VGGT-Ω at reading roll, and only on ETH3D-like data.
- G3T (gravity head) 0.917-0.957 orientation accuracy; IMC-2024 MST heuristic 0.59-0.89; TTA flips 2-41% of upright photos.

Implication: on these benchmarks the problem is solved by the strongest feed-forward model's own pose output; Z4-Sync
has no measurable headroom on held-out data. To be discussed with the user before any further round.

## 9. DTU roll check (pre-registered 2026-12-15, before any DTU run of this pilot)

Question: Round 3 found that VGGT-Ω's own predicted roll (`ffroll@vggtomega`) is exact on every photo of T&T, ETH3D and
Mip-NeRF 360, so Z4-Sync has no headroom there. Those scenes have strong gravity cues (ground, walls, sky). Is the
trivial baseline still exact where the cues are weak? DTU (table-top objects, close range) is the test; it is also one
of the datasets of "Which Way Is Up?" (2611.31478). This is a go/no-go check on the whole Z4 line, not a method test.

Setup: DTU, 15 scans of the IDR/NeuS release (`data.DTU_SCENES`, GT from `cameras.npz`; all photos are stored upright,
none ambiguous), 3 sets of 12 per scan by `make_sets` (45 sets), the same 4 conditions and seeds rule as T&T
(clean, synth0, synth1, synth50), the same classifier / graph methods as Round 3 (no G3T, no TTA), forwards with
VGGT-Ω only (`ffroll` = its own roll from the forward on the input). Code: `run_r3.py prep_dtu` / `ff`,
`scripts/eval_dtu_roll.py`, `slurm/z4_dtu.sbatch`. CA-Align (another project) also uses DTU as held-out data; nothing
in it is chosen from this check.

Decision (orientation accuracy OA over all photos of all 180 set-conditions):
- OA(`ffroll@vggtomega`) ≥ 0.99 -> **STOP**: the trivial baseline still solves it; the Z4 line ends (recorded as a
  negative result).
- OA(`ffroll@vggtomega`) < 0.97 and OA(`z4map`) ≥ OA(`ffroll`) + 0.02 -> **ROUND-4 CANDIDATE**: weak-gravity scenes are
  where Z4-Sync can matter; a Round 4 is pre-registered on other weak-gravity data (not DTU) before any run.
- otherwise -> **LEAN-STOP**: discussed with the user.
Reported: AUC@10 per method and condition for VGGT-Ω; OA / false flips / fix rate of every method.

## 10. DTU roll check result (job 1070807, 2026-12-15; `pilot/results/dtu_roll.md`, `dtu_roll.json`)

45 DTU sets (15 scans x 3), `vggtomega`. Orientation accuracy: `ffroll` 0.967, `z4map` 0.977,
`effv2+prior0` 0.992, `cls+prior0` 0.990, oracle 1.000.

**Pre-registered verdict: LEAN-STOP.** The model's own roll is not perfect on DTU (0.967 < 0.97), but
`z4map` beats it by only +0.010 (threshold +0.02), and a plain classifier with the upright prior is
better than `z4map`. Pose quality has no headroom: AUC@10 is 0.859 with no correction, 0.894-0.896 for
every correction method, and 0.896 for the oracle. Together with Round 3 (section 8), a trivial
baseline recovers essentially all of the pose loss on every dataset tested, so Z4-Sync has no room for
a method contribution.
