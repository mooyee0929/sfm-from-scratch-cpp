"""Pose evaluation against ground truth.

* Pairwise relative pose error for every image pair (i, j):
  rotation error  = angle(R_gt_ij^T R_est_ij),
  translation err = angle between the relative translation directions,
  pair error      = max of the two (degrees). Pairs with an unregistered
  image count as infinite error.
* AUC of the recall curve of the pair error up to a threshold (as in
  SuperGlue / IMC / VGGT evaluations).
* Camera centre error after a least-squares similarity alignment (Umeyama).
"""

from __future__ import annotations

import numpy as np


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def vector_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def relative_pose(R1, t1, R2, t2):
    R = R2 @ R1.T
    return R, t2 - R @ t1


def pairwise_errors(gt: dict[str, tuple[np.ndarray, np.ndarray]],
                    est: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """gt / est: name -> (R, t) world->camera. Returns per-pair max error (deg)."""
    names = sorted(gt)
    errs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            if na not in est or nb not in est:
                errs.append(np.inf)
                continue
            Rg, tg = relative_pose(*gt[na], *gt[nb])
            Re, te = relative_pose(*est[na], *est[nb])
            errs.append(max(rotation_angle_deg(Rg, Re), vector_angle_deg(tg, te)))
    return np.array(errs)


def pose_auc(errors: np.ndarray, thresholds=(5.0, 10.0)) -> list[float]:
    errors = np.sort(np.asarray(errors, dtype=float))
    n = len(errors)
    if n == 0:
        return [0.0 for _ in thresholds]
    recall = (np.arange(n) + 1) / n
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    aucs = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        aucs.append(float(np.trapezoid(r, x=e) / t))
    return aucs


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising sum |dst - (s R src + t)|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def center_errors(gt_centers: dict[str, np.ndarray], est_centers: dict[str, np.ndarray]) -> np.ndarray:
    common = sorted(set(gt_centers) & set(est_centers))
    if len(common) < 3:
        return np.array([])
    src = np.stack([est_centers[n] for n in common])
    dst = np.stack([gt_centers[n] for n in common])
    s, R, t = umeyama(src, dst)
    return np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
