import numpy as np
import pytest

from sfm_py.learned import unrotate


@pytest.mark.parametrize("rot", [0, 1, 2, 3])
def test_unrotate_maps_rotated_pixels_back(rot):
    h, w = 5, 8
    img = np.zeros((h, w), np.uint8)
    pts = [(0, 0), (7, 0), (3, 4), (6, 2)]
    for k, (x, y) in enumerate(pts, 1):
        img[y, x] = k
    r = np.rot90(img, rot)
    kp = []
    for k in range(1, len(pts) + 1):
        yy, xx = np.argwhere(r == k)[0]
        kp.append((xx, yy))
    back = unrotate(np.array(kp, np.float32), rot, w, h)
    np.testing.assert_allclose(back, np.array(pts, np.float32))


def test_image_rolls_follow_strongest_pairs():
    from sfm_py.learned import image_rolls

    # True rolls 0, 0, 1, 3; edges (i, j, weight, k) with k = r_j - r_i mod 4.
    true = [0, 0, 1, 3]
    edges = [(0, 1, 900, 0), (0, 2, 800, 1), (1, 3, 700, 3), (2, 3, 600, 2)]
    edges.append((0, 3, 100, 1))  # a weaker, wrong edge (repetitive structure)
    roll = image_rolls(4, edges)
    assert [(r - roll[0]) % 4 for r in roll] == true
    kept = [e for e in edges if (roll[e[1]] - roll[e[0]]) % 4 == e[3]]
    assert (0, 3, 100, 1) not in kept and len(kept) == 4
