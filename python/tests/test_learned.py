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
