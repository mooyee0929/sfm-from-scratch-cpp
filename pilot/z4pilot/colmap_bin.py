"""Read COLMAP binary models (cameras.bin, images.bin, points3D.bin)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .eth3d import Camera, Frame, quat_to_rot

# model_id -> (name, number of params)
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
                 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12)}


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras_bin(path: Path) -> dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, model, w, h = _read(f, "iiQQ")
            name, npar = CAMERA_MODELS[model]
            params = _read(f, "d" * npar)
            if name == "PINHOLE":
                fx, fy, cx, cy = params
            elif name == "SIMPLE_PINHOLE":
                fx, cx, cy = params
                fy = fx
            else:
                raise ValueError(f"camera {cid}: expected an undistorted pinhole model, got {name}")
            cams[cid] = Camera(int(w), int(h), fx, fy, cx, cy)
    return cams


def read_images_bin(path: Path) -> list[Frame]:
    frames = []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (npts,) = _read(f, "Q")
            data = np.frombuffer(f.read(24 * npts), dtype=np.dtype([("xy", "<f8", 2), ("id", "<i8")]))
            ids = data["id"]
            frames.append(Frame(name=Path(name.decode()).name, camera_id=cam_id, R=quat_to_rot(qw, qx, qy, qz),
                                t=np.array([tx, ty, tz]), point_ids=np.unique(ids[ids >= 0])))
    frames.sort(key=lambda fr: fr.name)
    return frames


def read_points3d_bin(path: Path) -> dict[int, np.ndarray]:
    pts = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            pid, x, y, z, _r, _g, _b, _err = _read(f, "QdddBBBd")
            (tlen,) = _read(f, "Q")
            f.seek(8 * tlen, 1)  # track: (image_id, point2D_idx) int32 pairs
            pts[pid] = np.array([x, y, z])
    return pts


def rescale_camera(cam: Camera, width: int, height: int) -> Camera:
    """Intrinsics for the same image resized to (width, height).

    COLMAP's continuous image coordinates span [0, W] with pixel centres at i + 0.5, so a
    resize by (sx, sy) = (width / W, height / H) maps u -> u * sx exactly: fx and cx scale
    by sx, fy and cy by sy. Downsampled folders round the size, so sx != sy in general.
    """
    sx, sy = width / cam.width, height / cam.height
    return Camera(width, height, cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy)
