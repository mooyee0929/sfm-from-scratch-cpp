"""Round-3 prior-work baselines (PILOT.md section 7.2).

Every function returns o (N,), the estimated offset of each photo as given from upright, in the
convention of sync.py: input = rot90(upright, o), correction = -o, applied = (input - o) % 4.
Roll-based baselines (ffroll, g3t) give k with rot90(input, k) upright, i.e. o = -k.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from .data import natural_roll, rz
from .sync import components

EFFV2_WEIGHTS = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/z4sync/weights/effnetv2_orient/"
                     "orientation_model_v2_0.9882.pth")
EFFV2_SIZE = 384  # official predict.py: Resize(S + 32) then CenterCrop(S)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class EffV2Classifier:
    """deep-image-orientation-detection (EfficientNetV2-S). Class k = the input is upright turned by k
    (PIL ROTATE_90 = counter-clockwise = np.rot90), the same convention as check_orientation."""

    def __init__(self, device):
        self.device = device
        m = torchvision.models.efficientnet_v2_s(num_classes=4)
        m.classifier = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(1280, 4))
        sd = torch.load(EFFV2_WEIGHTS, map_location="cpu", weights_only=True)
        m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
        self.model = m.eval().to(device)

    @torch.no_grad()
    def log_probs(self, images: list[np.ndarray]) -> np.ndarray:
        S, R = EFFV2_SIZE, EFFV2_SIZE + 32
        x = []
        for im in images:
            r = cv2.resize(im, (R, R), interpolation=cv2.INTER_AREA if min(im.shape[:2]) > R else cv2.INTER_LINEAR)
            o = (R - S) // 2
            x.append((r[o:o + S, o:o + S].astype(np.float32) / 255 - MEAN) / STD)
        x = torch.from_numpy(np.stack(x)).permute(0, 3, 1, 2).to(self.device)
        return torch.log_softmax(self.model(x).float(), 1).cpu().numpy()


def cls10(cls_logp: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """IMC-2024 2nd place: trust the classifier only if at least `frac` of the set is predicted turned."""
    k = np.argmax(cls_logp, 1)
    return k if (k != 0).sum() >= frac * len(k) else np.zeros_like(k)


def _max_spanning_tree(n: int, T: np.ndarray, min_inliers: int = 20):
    """Kruskal on best-inlier counts. Returns tree edges (i, j, r_ij, best) and per-node strength."""
    cand = []
    strength = np.zeros(n)
    for i in range(n):
        for j in range(i + 1, n):
            best = int(T[i, j].max())
            if best >= min_inliers:
                cand.append((best, i, j, int(np.argmax(T[i, j]))))
                strength[i] += best
                strength[j] += best
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for best, i, j, r in sorted(cand, reverse=True):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            tree.append((i, j, r, float(best)))
    return tree, strength


def _propagate(n: int, tree, root: int, o: np.ndarray, comp: list[int]):
    members = set(comp)
    nbr = {i: [] for i in comp}
    for i, j, r, _ in tree:
        if i not in members:  # edge of another component
            continue
        nbr[i].append((j, r, +1))
        nbr[j].append((i, r, -1))
    o[root] = 0
    seen, stack = {root}, [root]
    while stack:
        u = stack.pop()
        for v, r, sign in nbr[u]:
            if v in seen:
                continue
            # r_uv = o_u - o_v when u is the first index of the pair, else r_vu = o_v - o_u
            o[v] = (o[u] - r) % 4 if sign > 0 else (o[u] + r) % 4
            seen.add(v)
            stack.append(v)


def imc_mst(T: np.ndarray, cls_logp: np.ndarray | None = None, min_inliers: int = 20) -> np.ndarray:
    """IMC-2024 4th-place pairwise max-match, propagated over a maximum spanning tree.

    cls_logp None: the strongest photo of each component is kept as given (`imc_mst`).
    cls_logp given: the gauge of each component is chosen by summed classifier log-probability (`mst+cls`).
    """
    n = T.shape[0]
    tree, strength = _max_spanning_tree(n, T, min_inliers)
    o = np.zeros(n, int)
    for comp in components(n, [(i, j, r, w) for i, j, r, w in tree]):
        if len(comp) == 1:
            if cls_logp is not None:
                o[comp[0]] = int(np.argmax(cls_logp[comp[0]]))
            continue
        root = max(comp, key=lambda x: (strength[x], -x))
        _propagate(n, tree, root, o, comp)
        if cls_logp is not None:
            c = np.array(comp)
            g = int(np.argmax([cls_logp[c, (o[c] - g) % 4].sum() for g in range(4)]))
            o[c] = (o[c] - g) % 4
    return o


def roll_k_from_up(u: np.ndarray) -> np.ndarray:
    """u (N, 3): world up in camera coordinates. Returns k with rot90(image, k) upright (natural_roll rule)."""
    best = np.zeros(len(u), int)
    score = np.full(len(u), -np.inf)
    for kk in range(4):
        v = u @ rz(kk).T
        s = -v[:, 1] / (np.linalg.norm(v[:, :2], axis=1) + 1e-12)
        better = s > score
        best[better], score[better] = kk, s[better]
    return best


def ffroll(R_pred: np.ndarray) -> np.ndarray:
    """Offsets from a feed-forward model's own predicted w2c rotations of the photos as given."""
    k, _ = natural_roll(np.asarray(R_pred, float))
    return (-k) % 4


def g3t_offsets(g2c: np.ndarray) -> np.ndarray:
    """Offsets from G3T's gravity-to-camera rotations (gravity frame y-down, so up = (0, -1, 0))."""
    u = np.einsum("nab,b->na", np.asarray(g2c, float), np.array([0.0, -1.0, 0.0]))
    return (-roll_k_from_up(u)) % 4
