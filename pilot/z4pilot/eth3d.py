"""Read ETH3D undistorted DSLR calibration (COLMAP text format)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


@dataclass
class Frame:
    name: str  # e.g. "DSC_0286.JPG"
    camera_id: int
    R: np.ndarray  # world-to-camera rotation, 3x3
    t: np.ndarray  # world-to-camera translation, 3
    point_ids: np.ndarray  # POINT3D_IDs of observed 2D points (>= 0 only)


def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_cameras(path: Path) -> dict[int, Camera]:
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if tok[1] != "PINHOLE":
            raise ValueError(f"expected PINHOLE, got {tok[1]}")
        cams[int(tok[0])] = Camera(int(tok[2]), int(tok[3]), *map(float, tok[4:8]))
    return cams


def read_images(path: Path) -> list[Frame]:
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    frames = []
    # Two lines per image; the second (points) line may be empty.
    for i in range(0, len(lines) - 1, 2):
        tok = lines[i].split()
        if not tok:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, tok[1:8])
        pts = np.array(lines[i + 1].split(), dtype=float).reshape(-1, 3) if lines[i + 1].strip() else np.zeros((0, 3))
        ids = pts[:, 2].astype(np.int64)
        frames.append(
            Frame(
                name=Path(tok[9]).name,
                camera_id=int(tok[8]),
                R=quat_to_rot(qw, qx, qy, qz),
                t=np.array([tx, ty, tz]),
                point_ids=np.unique(ids[ids >= 0]),
            )
        )
    frames.sort(key=lambda f: f.name)
    return frames


def read_points3d(path: Path) -> dict[int, np.ndarray]:
    pts = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        tok = line.split(maxsplit=4)
        pts[int(tok[0])] = np.array(tok[1:4], dtype=float)
    return pts


def load_scene(scene_dir: Path):
    calib = Path(scene_dir) / "dslr_calibration_undistorted"
    return read_cameras(calib / "cameras.txt"), read_images(calib / "images.txt"), read_points3d(calib / "points3D.txt")
