"""Rotation-augmented ALIKED + LightGlue: geometric inliers of a pair at each relative 90° turn.

ALIKED and LightGlue are not rotation invariant (see sfm-from-scratch-cpp
python/sfm_py/learned.py, --rotations). Here every photo is extracted at the 4 turns of its
stored pixels, and a pair (i at turn a, j at turn b) is scored by the number of MAGSAC
fundamental-matrix inliers of its LightGlue matches. Entries are computed lazily and cached,
so each condition queries only (a_i, a_j + r) for r in Z4.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

LIGHTGLUE = Path.home() / "sfm-from-scratch-cpp/third_party/LightGlue"  # read-only import
sys.path.insert(0, str(LIGHTGLUE))

LONG_SIDE = 1024
NUM_KP = 2048
RANSAC_PX = 1.0


class PairScorer:
    def __init__(self, device):
        from lightglue import ALIKED, LightGlue

        self.device = device
        self.extractor = ALIKED(max_num_keypoints=NUM_KP, detection_threshold=-1).eval().to(device)
        self.matcher = LightGlue(features="aliked").eval().to(device)
        self.feats = {}  # (img idx, turn) -> features
        self.cache = {}  # (i, a, j, b) -> inliers

    def set_images(self, images: list[np.ndarray]):
        """images: stored RGB uint8 arrays, already resized to LONG_SIDE."""
        self.feats, self.cache = {}, {}
        with torch.no_grad():
            for i, img in enumerate(images):
                for a in range(4):
                    r = np.ascontiguousarray(np.rot90(img, a))
                    t = torch.from_numpy(r).permute(2, 0, 1).float().div(255).to(self.device)
                    self.feats[(i, a)] = self.extractor.extract(t, resize=None)

    def inliers(self, i: int, a: int, j: int, b: int) -> int:
        a, b = a % 4, b % 4
        key = (i, a, j, b)
        if key in self.cache:
            return self.cache[key]
        f0, f1 = self.feats[(i, a)], self.feats[(j, b)]
        with torch.no_grad():
            m = self.matcher({"image0": f0, "image1": f1})["matches"][0].cpu().numpy()
        n = 0
        if len(m) >= 8:
            p0 = f0["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64)
            p1 = f1["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
            try:
                F, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, RANSAC_PX, 0.999, 10000)
            except cv2.error:
                # degenerate match set (e.g. all points near-collinear): MAGSAC finds no model
                F, mask = None, None
            n = int(mask.sum()) if F is not None and mask is not None else 0
        self.cache[key] = n
        return n

    def relative_table(self, turns: list[int]) -> np.ndarray:
        """T[i, j, r] = inliers(i at turns[i], j at turns[j] + r), for i < j."""
        n = len(turns)
        T = np.zeros((n, n, 4), int)
        for i in range(n):
            for j in range(i + 1, n):
                for r in range(4):
                    T[i, j, r] = self.inliers(i, turns[i], j, turns[j] + r)
        return T


def resize_long(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
