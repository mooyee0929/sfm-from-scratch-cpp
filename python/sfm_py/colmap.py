"""Minimal COLMAP text-model reader (no pycolmap dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: list[float]


@dataclass
class Image:
    id: int
    qvec: np.ndarray  # w, x, y, z
    tvec: np.ndarray
    camera_id: int
    name: str

    @property
    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _data_lines(path: Path):
    with open(path) as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line and not line.startswith("#"):
                yield line


def read_cameras_text(path: Path) -> dict[int, Camera]:
    cams = {}
    for line in _data_lines(path):
        e = line.split()
        cams[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]), [float(x) for x in e[4:]])
    return cams


def read_images_text(path: Path) -> dict[int, Image]:
    """Reads images.txt; every image takes two lines (the second may be empty)."""
    images = {}
    with open(path) as f:
        lines = [l.rstrip("\r\n") for l in f if not l.startswith("#")]
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        e = lines[i].split()
        img = Image(int(e[0]), np.array([float(x) for x in e[1:5]]),
                    np.array([float(x) for x in e[5:8]]), int(e[8]), " ".join(e[9:]))
        images[img.id] = img
        i += 2
    return images


def read_points3d_count(path: Path) -> int:
    return sum(1 for _ in _data_lines(path)) if path.exists() else 0
