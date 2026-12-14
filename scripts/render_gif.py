"""Render a rotating GIF of a COLMAP text model: sparse points + camera frusta.

  python scripts/render_gif.py work/eth3d/terrace/ours -o assets/terrace.gif
  python scripts/render_gif.py work/phone/ours -o assets/phone_light.webp --theme light --auto-up

The output format follows the extension (.gif or .webp). --auto-up turns the model so that
the mean camera "up" points up, which levels hand-held captures whose first camera is tilted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sfm_py.colmap import read_images_text  # noqa: E402


def read_points(path: Path, max_points: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, rgb, err = [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            xyz.append([float(e[1]), float(e[2]), float(e[3])])
            rgb.append([int(e[4]), int(e[5]), int(e[6])])
            err.append(float(e[7]))
    xyz, rgb, err = np.array(xyz), np.array(rgb) / 255.0, np.array(err)
    if len(xyz) > max_points:
        idx = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb, err = xyz[idx], rgb[idx], err[idx]
    return xyz, rgb, err


THEMES = {
    # background, frustum, trajectory
    "dark": ("black", "#ff4040", "#33c3ff"),
    "light": ("white", "#d62728", "#1f5fbf"),
}


def level_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    """Rotation Q with Q @ up = +z, where up is the mean camera up (-y) direction in the world."""
    up = -np.mean([R[1] for R in Rs], axis=0)
    up /= np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(up, z), float(up @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--max-points", type=int, default=40000)
    ap.add_argument("--size", type=float, default=5.0, help="figure size (inches)")
    ap.add_argument("--point-size", type=float, default=1.5)
    ap.add_argument("--elev", type=float, default=None,
                    help="view elevation (default -45, or 30 with --auto-up)")
    ap.add_argument("--theme", default="dark", choices=sorted(THEMES))
    ap.add_argument("--auto-up", action="store_true", help="level the model on the mean camera up")
    ap.add_argument("--trajectory", action="store_true",
                    help="draw the camera path in its own colour (in name order)")
    ap.add_argument("--zoom", type=float, default=1.0, help="matplotlib 3D box zoom")
    ap.add_argument("--frustum", type=float, default=0.04, help="frustum size, fraction of the scene radius")
    ap.add_argument("--frame-seconds", type=float, default=0.08)
    ap.add_argument("--quality", type=int, default=70, help="webp quality")
    args = ap.parse_args()
    bg, c_frustum, c_traj = THEMES[args.theme]
    if not args.trajectory:
        c_traj = c_frustum

    xyz, rgb, _ = read_points(args.model / "points3D.txt", args.max_points)
    images = read_images_text(args.model / "images.txt")
    Rs = [im.R for im in sorted(images.values(), key=lambda im: im.name)]
    centers = np.array([im.center for im in sorted(images.values(), key=lambda im: im.name)])
    if args.auto_up:
        Q = level_rotation(Rs)
        xyz, centers = xyz @ Q.T, centers @ Q.T
        Rs = [R @ Q.T for R in Rs]
    elev = args.elev if args.elev is not None else (30.0 if args.auto_up else -45.0)

    # Frame the view on the central 90% of the points and the cameras.
    lo, hi = np.percentile(xyz, 5, axis=0), np.percentile(xyz, 95, axis=0)
    keep = np.all((xyz >= lo - 0.2 * (hi - lo)) & (xyz <= hi + 0.2 * (hi - lo)), axis=1)
    xyz, rgb = xyz[keep], rgb[keep]
    allp = np.vstack([lo, hi, centers])
    mid = 0.5 * (allp.min(0) + allp.max(0))
    radius = 0.5 * (allp.max(0) - allp.min(0)).max()
    frustum = args.frustum * radius

    frames = []
    for k in range(args.frames):
        fig = plt.figure(figsize=(args.size, args.size), dpi=100, facecolor=bg)
        ax = fig.add_subplot(111, projection="3d", facecolor=bg)
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=rgb, s=args.point_size, linewidths=0,
                   depthshade=False)
        ax.plot(centers[:, 0], centers[:, 1], centers[:, 2], "-", color=c_traj, lw=1.0)
        for R, c in zip(Rs, centers):
            # Pyramid: camera centre to the four corners of a small image plane.
            corners = np.array([[-1, -0.75, 1.5], [1, -0.75, 1.5], [1, 0.75, 1.5], [-1, 0.75, 1.5]])
            w = (R.T @ (corners.T * frustum / 1.5)).T + c
            for p in w:
                ax.plot(*np.stack([c, p]).T, color=c_frustum, lw=0.5)
            ax.plot(*np.vstack([w, w[:1]]).T, color=c_frustum, lw=0.5)
        ax.set_xlim(mid[0] - radius, mid[0] + radius)
        ax.set_ylim(mid[1] - radius, mid[1] + radius)
        ax.set_zlim(mid[2] - radius, mid[2] + radius)
        if args.zoom != 1.0:
            ax.set_box_aspect((1, 1, 1), zoom=args.zoom)
        if args.auto_up:
            ax.view_init(elev=elev, azim=360.0 * k / args.frames, vertical_axis="z")
        else:
            # COLMAP worlds usually have y pointing down; look from "above" (-y).
            ax.view_init(elev=elev, azim=360.0 * k / args.frames, vertical_axis="y")
        ax.set_axis_off()
        fig.tight_layout(pad=0)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".webp":
        from PIL import Image

        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(args.out, save_all=True, append_images=ims[1:], duration=int(1000 * args.frame_seconds),
                    loop=0, quality=args.quality, method=6)
    else:
        imageio.mimsave(args.out, frames, duration=args.frame_seconds, loop=0)
    print(f"wrote {args.out} ({len(frames)} frames, {len(xyz)} points, {len(centers)} cameras, "
          f"{args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
