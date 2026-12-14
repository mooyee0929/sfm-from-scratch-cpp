"""Convert a COLMAP database (SIFT keypoints + raw matches) into our feature file.

Diagnostic for the accuracy gap to COLMAP: running our mapper on COLMAP's own
front-end output separates the front-end's share of the gap from the mapper's.

  python scripts/colmap_db_to_features.py --db WORK/scene/colmap/database.db \
      --calibration DATA/scene/dslr_calibration_undistorted -o WORK/scene/colmap_db_feats/features.bin

Keypoints are mapped into the image our SIFT front-end would use (longest side
max_size, pixel-corner origin as in COLMAP), and pixels are made square the
same way (y rescaled about cy by fx / fy).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sfm_py.colmap import read_cameras_text, read_images_text  # noqa: E402
from sfm_py.frontend import ImageFeatures, write_feature_file  # noqa: E402


def main() -> None:
    import pycolmap

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--min-matches", type=int, default=15)
    args = ap.parse_args()

    cams = read_cameras_text(args.calibration / "cameras.txt")
    gt = {im.name: im for im in read_images_text(args.calibration / "images.txt").values()}
    db = pycolmap.Database.open(str(args.db))
    by_name = {im.name: im for im in db.read_all_images()}
    names = sorted(n for n in gt if n in by_name)
    feats, ids = [], []
    for n in names:
        c = cams[gt[n].camera_id]
        w0, h0 = c.width, c.height
        scale = min(1.0, args.max_size / max(w0, h0))
        w, h = round(w0 * scale), round(h0 * scale)
        sx, sy = w / w0, h / h0
        kp = db.read_keypoints(by_name[n].image_id)[:, :2].astype(np.float64)
        xy = np.stack([kp[:, 0] * sx, kp[:, 1] * sy], axis=1)
        fx, fy, cx, cy = c.params[:4] if c.model == "PINHOLE" else (c.params[0], c.params[0], *c.params[1:3])
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        if abs(fx - fy) > 1e-9:
            xy[:, 1] = cy + (xy[:, 1] - cy) * (fx / fy)
        feats.append(ImageFeatures(n, w, h, fx, cx, cy, gt[n].camera_id, xy.astype(np.float32),
                                   np.full((len(xy), 3), 128, np.uint8)))
        ids.append(by_name[n].image_id)
    pairs = []
    for i, j in itertools.combinations(range(len(feats)), 2):
        m = db.read_matches(ids[i], ids[j])
        if m is None or len(m) < args.min_matches:
            continue
        pairs.append((i, j, np.asarray(m, np.uint32).reshape(-1, 2)))
    db.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_feature_file(args.out, feats, pairs)
    stats = {"num_images": len(feats), "num_pairs_kept": len(pairs),
             "mean_keypoints": float(np.mean([len(f.keypoints) for f in feats])),
             "source": "COLMAP database (pycolmap SIFT + exhaustive raw matches)",
             "extract_seconds": None, "match_seconds": None}
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
