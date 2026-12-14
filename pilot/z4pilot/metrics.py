"""Pose, trajectory, focal and depth metrics (numpy only)."""

from __future__ import annotations

import numpy as np


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    """Rotation angle of (..., 3, 3) matrices, via atan2 for precision near 0."""
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = 0.5 * np.linalg.norm(w, axis=-1)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    return np.degrees(np.arctan2(s, c))


def relative_pose_errors(R_pred, t_pred, R_gt, t_gt):
    """Pairwise relative rotation / translation-direction errors (degrees).

    Inputs are world-to-camera (S, 3, 3) and (S, 3). For each pair i < j the relative
    pose is R_ij = R_j R_i^T, t_ij = t_j - R_ij t_i. The translation-direction error uses
    the sign ambiguity min(e, 180 - e) as in the VGGT / PoseDiffusion evaluation.
    Returns (pairs (P, 2), rot_err (P,), trans_err (P,)).
    """
    S = len(R_pred)
    i, j = np.triu_indices(S, k=1)

    def rel(R, t):
        Rij = R[j] @ np.swapaxes(R[i], -1, -2)
        tij = t[j] - np.einsum("pab,pb->pa", Rij, t[i])
        return Rij, tij

    Rp, tp = rel(np.asarray(R_pred, float), np.asarray(t_pred, float))
    Rg, tg = rel(np.asarray(R_gt, float), np.asarray(t_gt, float))
    r_err = rot_angle_deg(np.swapaxes(Rp, -1, -2) @ Rg)
    # atan2(|a x b|, a . b): acos of the cosine loses half the digits near 0.
    t_err = np.degrees(np.arctan2(np.linalg.norm(np.cross(tp, tg), axis=1), np.einsum("pa,pa->p", tp, tg)))
    t_err = np.minimum(t_err, 180.0 - t_err)
    return np.stack([i, j], 1), r_err, t_err


def auc(err_deg: np.ndarray, max_deg: float) -> float:
    """Exact area under the accuracy-vs-threshold curve on [0, max_deg], in [0, 1].

    int_0^T P(err < t) dt / T = E[max(0, 1 - err / T)]. (VGGT bins at 1 degree; this is
    the continuous limit, which matters at T = 5.)
    """
    err = np.asarray(err_deg, float)
    if err.size == 0:
        return float("nan")
    return float(np.mean(np.clip(1.0 - err / max_deg, 0.0, 1.0)))


def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||^2. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    var_s = (xs**2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ E) / var_s) if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def camera_centers(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.einsum("sba,sb->sa", R, t)  # -R^T t


def ate(R_pred, t_pred, R_gt, t_gt):
    """ATE RMSE of camera centres after Sim3 alignment.

    Returns (ate_m, ate_norm, per_frame_err_m): metres in the GT frame, and normalised by
    the RMS distance of GT centres from their centroid, so scenes are comparable.
    """
    cp, cg = camera_centers(R_pred, t_pred), camera_centers(R_gt, t_gt)
    s, R, t = umeyama_sim3(cp, cg)
    aligned = s * cp @ R.T + t
    err = np.linalg.norm(aligned - cg, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))
    spread = float(np.sqrt(np.mean(np.sum((cg - cg.mean(0)) ** 2, axis=1))))
    return rmse, rmse / spread, err


def focal_from_points(local_points: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Least-squares focal from per-pixel camera-frame points (H, W, 3).

    Principal point fixed at the image centre (pixel centres at i + 0.5), fx = fy = f:
    minimise sum w * ||(u - c) - f * (X, Y) / Z||^2  =>  f = sum w a.b / sum w b.b.
    """
    H, W, _ = local_points.shape
    u = np.arange(W) + 0.5 - W / 2
    v = np.arange(H) + 0.5 - H / 2
    a = np.stack(np.broadcast_arrays(u[None, :], v[:, None]), -1)  # (H, W, 2)
    Z = local_points[..., 2:3]
    b = local_points[..., :2] / np.where(np.abs(Z) < 1e-8, 1e-8, Z)
    w = np.ones((H, W)) if weights is None else weights
    ok = (local_points[..., 2] > 0) & np.isfinite(b).all(-1)
    w = np.where(ok, w, 0.0)[..., None]
    return float((w * a * b).sum() / ((w * b * b).sum() + 1e-12))


def depth_abs_rel(pred: np.ndarray, gt: np.ndarray, scale: float | None = None):
    """AbsRel after one median scale (shared over everything passed in)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = (gt > 0) & (pred > 0) & np.isfinite(pred)
    if not ok.any():
        return float("nan"), float("nan")
    if scale is None:
        scale = float(np.median(gt[ok] / pred[ok]))
    return float(np.mean(np.abs(scale * pred[ok] - gt[ok]) / gt[ok])), scale


def bootstrap_ci(values: np.ndarray, n: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of the mean over the first axis (windows)."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
