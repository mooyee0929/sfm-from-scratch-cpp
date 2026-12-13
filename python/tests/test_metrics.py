import numpy as np
from scipy.spatial.transform import Rotation

from sfm_py.metrics import center_errors, pairwise_errors, pose_auc, umeyama


def random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    poses = {}
    for i in range(n):
        R = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()
        poses[f"im{i}"] = (R, rng.normal(size=3))
    return poses


def test_identical_poses_have_zero_error_and_full_auc():
    gt = random_poses(6)
    errs = pairwise_errors(gt, gt)
    assert errs.shape == (15,)
    assert np.allclose(errs, 0.0, atol=1e-5)
    assert np.allclose(pose_auc(errs, (5, 10)), [1.0, 1.0])


def test_errors_are_invariant_to_a_similarity_of_the_world():
    gt = random_poses(5, 1)
    Rw = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    tw, s = np.array([1.0, 2.0, -3.0]), 2.5
    # X' = s Rw X + tw  =>  R' = R Rw^T, t' = s t - R Rw^T tw
    est = {k: (R @ Rw.T, s * t - R @ Rw.T @ tw) for k, (R, t) in gt.items()}
    assert np.allclose(pairwise_errors(gt, est), 0.0, atol=1e-4)


def test_missing_images_count_as_failures():
    gt = random_poses(4, 2)
    est = {k: v for k, v in gt.items() if k != "im0"}
    errs = pairwise_errors(gt, est)
    assert np.isinf(errs).sum() == 3
    assert abs(pose_auc(errs, (10,))[0] - 0.5) < 1e-6  # remaining pairs have ~1e-6 deg error


def test_auc_of_uniform_errors():
    # Errors uniform on [0, 10]: recall(e) = e / 10, AUC@10 = 0.5.
    errs = np.linspace(0, 10, 10001)[1:]
    assert abs(pose_auc(errs, (10,))[0] - 0.5) < 1e-3


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(20, 3))
    R = Rotation.from_euler("xyz", [5, 40, -70], degrees=True).as_matrix()
    dst = 3.0 * src @ R.T + np.array([1, 2, 3])
    s, Re, t = umeyama(src, dst)
    assert abs(s - 3.0) < 1e-9 and np.allclose(Re, R) and np.allclose(t, [1, 2, 3])
    gc = {str(i): dst[i] for i in range(20)}
    ec = {str(i): src[i] for i in range(20)}
    assert center_errors(gc, ec).max() < 1e-9
