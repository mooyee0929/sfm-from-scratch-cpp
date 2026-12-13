"""Regenerate the static README figures in assets/ from results/*.json and the ETH3D models.

  python scripts/make_readme_figures.py            # charts + input montage
  python scripts/make_readme_figures.py --skip-montage

The rotating GIFs come from scripts/render_gif.py (see the README's "Figures" note).
Inputs: results/eth3d.json, results/bal.json, data/eth3d/<scene>/ (images and ground truth),
work/eth3d/office/{ours,colmap/model} (text models written by scripts/eval_eth3d.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from sfm_py.colmap import read_images_text  # noqa: E402
from sfm_py.metrics import umeyama  # noqa: E402

SCENES = ["courtyard", "meadow", "office", "pipes", "relief", "terrace"]

# Reference palette, categorical slots 1-2 (light mode), text and grid inks.
OURS = "#257de0"
COLMAP = "#f47230"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
GT = "#9c9c9c"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


def _style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def eth3d_chart(out: Path) -> None:
    d = json.load(open(ROOT / "results/eth3d.json"))["scenes"]
    x = np.arange(len(SCENES))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)

    ax = axes[0]
    for off, key, color, label in [(-w / 2, "ours", OURS, "ours"), (w / 2, "colmap", COLMAP, "COLMAP (default)")]:
        vals = [d[s][key]["eval"]["auc5"] for s in SCENES]
        ax.bar(x + off, vals, w - 0.04, color=color, label=label)
    ax.set_xticks(x, SCENES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("pose AUC@5°")
    ax.set_title("Pose accuracy (higher is better)", loc="left", fontsize=11, color=TEXT)
    _style(ax)

    ax = axes[1]
    for off, key, color in [(-w / 2, "ours", OURS), (w / 2, "colmap", COLMAP)]:
        reg = [d[s][key]["eval"]["num_registered"] for s in SCENES]
        tot = [d[s][key]["eval"]["num_gt_images"] for s in SCENES]
        frac = np.array(reg) / np.array(tot)
        bars = ax.bar(x + off, frac, w - 0.04, color=color)
        for b, r, t in zip(bars, reg, tot):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() - 0.03, f"{r}/{t}", rotation=90,
                    ha="center", va="top", fontsize=8, color="white")
    ax.set_xticks(x, SCENES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("images registered (fraction)")
    ax.set_title("Images registered", loc="left", fontsize=11, color=TEXT)
    _style(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.text(0.01, 0.01, "ETH3D high-res, ground-truth intrinsics. Data: ETH3D (CC BY-NC-SA 4.0).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)


def bal_chart(out: Path) -> None:
    rows = json.load(open(ROOT / "results/bal.json"))["rows"]
    rows = sorted(rows, key=lambda r: r["ours_sparse"]["num_observations"])
    names = [r["problem"].replace("problem-", "").replace("-pre.txt", "") for r in rows]
    ours = np.array([r["ours_sparse"]["total_seconds"] for r in rows])
    ceres = np.array([r["ceres_sparse_schur"]["ceres_total_seconds"] for r in rows])
    obs = [r["ours_sparse"]["num_observations"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    y = np.arange(len(rows))
    for yi, a, b in zip(y, ours, ceres):
        ax.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(ours, y, s=60, color=OURS, label="ours", zorder=3, edgecolors="white", linewidths=1.5)
    ax.scatter(ceres, y, s=60, color=COLMAP, label="Ceres 2.2", zorder=3, edgecolors="white", linewidths=1.5)
    for yi, a, b in zip(y, ours, ceres):
        ax.text(b * 1.12, yi, f"{b / a:.1f}× faster", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, [f"{n}  ({o / 1000:.0f}k obs)" for n, o in zip(names, obs)])
    ax.set_xscale("log")
    ax.set_xlim(0.15, 250)
    ax.set_xlabel("solver time, sparse Schur, 1 thread (s, log scale)")
    ax.set_title("Bundle adjustment on BAL: final cost within 4e-4 of Ceres, in less time", loc="left", fontsize=11, color=TEXT)
    _style(ax, "x")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _poses(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {im.name: (im.R, im.center) for im in read_images_text(path / "images.txt").values()}


def _points(path: Path, max_points: int = 20000) -> np.ndarray:
    xyz = []
    with open(path / "points3D.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            xyz.append([float(e[1]), float(e[2]), float(e[3])])
    xyz = np.array(xyz)
    if len(xyz) > max_points:
        xyz = xyz[np.random.default_rng(0).choice(len(xyz), max_points, replace=False)]
    return xyz


def office_cameras(out: Path, scene: str = "office") -> None:
    gt = _poses(ROOT / f"data/eth3d/{scene}/dslr_calibration_undistorted")
    gt_c = np.stack([c for _, c in gt.values()])
    # Top-down view: the plane of the two largest principal directions of the GT cameras.
    mu = gt_c.mean(0)
    _, _, Vt = np.linalg.svd(gt_c - mu)
    P = Vt[:2]
    d = json.load(open(ROOT / "results/eth3d.json"))["scenes"][scene]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=150, sharex=True, sharey=True)
    for ax, key, model, color, label in [
        (axes[0], "ours", ROOT / f"work/eth3d/{scene}/ours", OURS, "ours"),
        (axes[1], "colmap", ROOT / f"work/eth3d/{scene}/colmap/model", COLMAP, "COLMAP (default)"),
    ]:
        est = _poses(model)
        common = sorted(set(est) & set(gt))
        s, R, t = umeyama(np.stack([est[n][1] for n in common]), np.stack([gt[n][1] for n in common]))
        pts = (s * (R @ _points(model).T)).T + t
        p2 = (pts - mu) @ P.T
        ax.scatter(p2[:, 0], p2[:, 1], s=0.4, color="#c8c8c8", linewidths=0, zorder=1)
        g2 = (gt_c - mu) @ P.T
        ax.scatter(g2[:, 0], g2[:, 1], s=70, facecolors="none", edgecolors=GT, linewidths=1.2, zorder=2,
                   label="ground-truth camera")
        e2 = (np.stack([s * R @ est[n][1] + t for n in common]) - mu) @ P.T
        ax.scatter(e2[:, 0], e2[:, 1], s=22, color=color, zorder=3, label=f"{label}: registered")
        ev = d[key]["eval"]
        ax.set_title(f"{label}: {ev['num_registered']}/{ev['num_gt_images']} cameras, "
                     f"AUC@5 {ev['auc5']:.2f}", loc="left", fontsize=10.5, color=TEXT)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=8)
    g2 = (gt_c - mu) @ P.T
    c0, half = 0.5 * (g2.min(0) + g2.max(0)), 0.5 * (g2.max(0) - g2.min(0)).max() * 1.5
    axes[0].set_xlim(c0[0] - half, c0[0] + half)
    axes[0].set_ylim(c0[1] - half, c0[1] + half)
    fig.text(0.01, 0.01, f"ETH3D '{scene}', top-down; each model aligned to ground truth by a similarity "
             "transform; grey dots are its sparse points. Data: ETH3D (CC BY-NC-SA 4.0).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def montage(out: Path, tile_w: int = 360) -> None:
    from PIL import Image, ImageDraw, ImageFont

    tiles = []
    for s in SCENES:
        imgs = sorted((ROOT / f"data/eth3d/{s}/images/dslr_images_undistorted").glob("*.JPG"))
        im = Image.open(imgs[len(imgs) // 2]).convert("RGB")
        im.thumbnail((tile_w, tile_w))
        im = im.crop((0, 0, tile_w, int(tile_w * 2 / 3))) if im.width >= tile_w else im
        tiles.append((s, len(imgs), im))
    th = min(t[2].height for t in tiles)
    gap = 4
    W = 3 * tile_w + 2 * gap
    H = 2 * th + gap
    canvas = Image.new("RGB", (W, H), "white")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (s, n, im) in enumerate(tiles):
        x, y = (i % 3) * (tile_w + gap), (i // 3) * (th + gap)
        canvas.paste(im.crop((0, 0, tile_w, th)), (x, y))
        draw = ImageDraw.Draw(canvas)
        label = f"{s} ({n} photos)"
        bw = draw.textlength(label, font=font) + 10
        draw.rectangle((x + 6, y + th - 28, x + 6 + bw, y + th - 6), fill=(0, 0, 0))
        draw.text((x + 11, y + th - 26), label, fill="white", font=font)
    canvas.save(out, quality=85, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "assets")
    ap.add_argument("--skip-montage", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    eth3d_chart(args.out / "eth3d_auc.png")
    bal_chart(args.out / "bal_time.png")
    office_cameras(args.out / "office_cameras.png")
    if not args.skip_montage:
        montage(args.out / "eth3d_inputs.jpg")
    for p in sorted(args.out.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
