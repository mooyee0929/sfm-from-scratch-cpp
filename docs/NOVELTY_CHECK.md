# Z4-Sync prior-art check (2026-12-14)

Web check by a research agent; items marked (snippet) were seen only in search snippets.

## Verdict
No published method synchronises Z4 photo orientations over a set, or uses such a step in front of frozen
feed-forward 3D models (searched through Dec 2026). Each ingredient has close prior work, so the contribution is the
combination (quality-gated joint MAP of pairwise Z4 evidence + classifier prior, as a model-agnostic front end) and the
evaluation. Pitch: the first method answering "Which Way Is Up?" (2611.31478), which is an empirical study with
per-image fixes only (no TTA, no multi-view or pairwise reasoning).

## Closest prior work (must cite)
- Which Way Is Up? (arXiv 2611.31478, v2): VGGT-1B, Pi3, DA3-Large, MapAnything, VGGT-Omega; DTU, Tanks and Temples,
  ETH3D; 12-photo sets, pose AUC@30; protocols: 3 random sideways, portrait-first, ETH3D native, official loaders.
  Fixes: EXIF (only MapAnything's loader applies it), check_orientation (3% false flips), EfficientNetV2-S (5%),
  G3T gravity head (0% FF, 97% of 90-degree fixed, 15% of 180-degree fixed), padding.
- G3T (2605.27372): gravity-aligned VGGT fine-tune. Gravity-aware FF recon (2610.22177, abstract only).
- IMC 2024 solutions review (2407.03172): 4th place = ALIKED+LightGlue at 0/90/180/270 per pair, keep the max-match
  rotation (our pairwise estimator minus synchronisation); 2nd place = classifier + "keep stored if < 10% predicted
  rotated" set rule. Most dangerous prior art.
- DINO-RotateMatch (2512.03715), Steerers (2312.02152, C4-equivariant descriptors).
- Synchronisation: Singer 2011; Bandeira-Boumal-Singer (1411.3272); Perry et al. Z_L message passing (1610.04583);
  CEMP (1912.11347); Arrigoni & Fusiello IJCV 2020; Huroyan-Lerman-Wu jigsaw spectral Z4 sync (1811.03188) = solver
  precedent, do not claim the solver; JigSync (2609.18379, abstract only); Crandall et al. CVPR 2011 discrete MRF with
  pairwise + unary terms = precedent for joint MAP.
- No FF 3D paper (VGGT, Pi3, DA3, MapAnything, CUT3R, VGGT-Omega) reports 90-degree robustness; VGGT trains without
  rotation augmentation.

## Must-run baselines for the paper
1. none, oracle, EXIF via each model's official loader.
2. Both classifiers of 2611.31478 (check_orientation; EfficientNetV2-S).
3. G3T gravity head; GeoCalib roll rounded to 90 degrees (stress 180-degree cases).
4. TTA by model confidence (done).
5. IMC-2024 heuristics: pairwise max-match + spanning-tree propagation from a reference; 10% rule on the classifier.
6. Ablations: cls+prior0 (done), spectral-only Z4 (Round 1, done).
7. The FF model's own predicted relative roll, rounded to 90 degrees and synchronised (is an external matcher needed?).
8. Steerers / rotation-pooled features as the pairwise estimator.
9. Rotation-augmented fine-tune as an upper-bound alternative (or discussion).
Also: adopt 2611.31478's protocol (AUC@30, DTU + Tanks and Temples + ETH3D, portrait-first); runtime vs TTA (4N passes)
and all-pairs matching cost as N grows.

## Known weakness (from Round 2)
On VGGT-Omega, z4map ties cls+prior0 (AUC@10 0.754 vs 0.755, delta -0.001, CI [-0.011, +0.009]). The margin must be
shown where per-image fixes break (synth50, 180-degree photos, real wrong-EXIF sets), or stated as a limitation.
