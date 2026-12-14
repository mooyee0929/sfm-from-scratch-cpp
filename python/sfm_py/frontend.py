"""SIFT extraction and exhaustive matching with OpenCV.

Writes the binary feature file read by the C++ pipeline (see
include/sfm/features_io.hpp). Geometry (verification, poses, BA) is done in
C++; this module only produces keypoints and putative matches.

Intrinsics, in priority order:
  1. a COLMAP cameras.txt + images.txt pair (``--calibration DIR``, e.g. ETH3D),
  2. EXIF FocalLengthIn35mmFilm,
  3. none (focal_prior = 0, the pipeline then guesses 1.2 * max(w, h)).
"""

from __future__ import annotations

import os

# The BLAS matcher runs one pair per worker thread; keep each BLAS call
# single-threaded so the workers do not oversubscribe the cores. This has to be
# set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import itertools
import struct
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .colmap import read_cameras_text, read_images_text

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


@dataclass
class ImageFeatures:
    name: str
    width: int
    height: int
    focal: float
    cx: float
    cy: float
    group: int
    keypoints: np.ndarray  # (N, 2) float32, pixels in the (resized) image
    colors: np.ndarray  # (N, 3) uint8 RGB
    descriptors: np.ndarray = field(repr=False, default=None)  # (N, 128) float32
    responses: np.ndarray = field(repr=False, default=None)  # (N,) SIFT detector response


def exif_focal_px(path: Path, width: int, height: int) -> float:
    try:
        from PIL import Image as PILImage

        exif = PILImage.open(path).getexif()
        sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        f35 = sub.get(0xA405) or exif.get(0xA405)
        if f35:
            return float(f35) / 36.0 * max(width, height)
    except Exception:
        pass
    return 0.0


def root_sift(desc: np.ndarray) -> np.ndarray:
    desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + 1e-12)
    return np.sqrt(desc).astype(np.float32)


def extract(path: Path, name: str, max_size: int, num_features: int,
            calib: tuple[float, float, float, float] | None, group: int,
            focal_px: float = 0.0, contrast_threshold: float = 0.02,
            extractor: str = "opencv") -> ImageFeatures:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    h0, w0 = img.shape[:2]
    scale = min(1.0, max_size / max(h0, w0))
    if scale < 1.0:
        img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    sx, sy = w / w0, h / h0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if extractor == "pycolmap":
        # COLMAP's SIFT (VLFeat-derived), same peak threshold; RootSIFT descriptors with
        # unit L2 norm and keypoints already in corner-origin pixels.
        kp, desc = _colmap_sift(num_features, contrast_threshold).extract(np.ascontiguousarray(gray))
        xy = np.ascontiguousarray(kp[:, :2], np.float32)
        desc = np.ascontiguousarray(desc, np.float32)
        responses = kp[:, 2].astype(np.float32)  # no response given: scale as the strength proxy
    else:
        # contrastThreshold 0.02 matches COLMAP's default SIFT peak threshold (0.02 / 3 octave layers).
        sift = cv2.SIFT_create(nfeatures=num_features, contrastThreshold=contrast_threshold)
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None:
            kps, desc = [], np.zeros((0, 128), np.float32)
        # OpenCV puts the origin at the centre of the top-left pixel; COLMAP (and
        # this pipeline) at its top-left corner.
        xy = np.array([k.pt for k in kps], np.float32).reshape(-1, 2) + 0.5
        desc = root_sift(desc)
        responses = np.array([k.response for k in kps], np.float32)
    xi = np.clip(np.floor(xy[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.floor(xy[:, 1]).astype(int), 0, h - 1)
    colors = img[yi, xi, ::-1].copy() if len(xy) else np.zeros((0, 3), np.uint8)

    if calib is not None:
        fx, fy, cx, cy = calib
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        # Make pixels square (single-focal model): rescale y about cy by fx / fy.
        if abs(fx - fy) > 1e-9:
            xy[:, 1] = cy + (xy[:, 1] - cy) * (fx / fy)
        focal = fx
    else:
        focal = (focal_px if focal_px > 0 else exif_focal_px(path, w0, h0)) * scale
        cx, cy = w / 2.0, h / 2.0
    return ImageFeatures(name, w, h, focal, cx, cy, group, xy, colors.astype(np.uint8), desc, responses)


def _extract_job(args: tuple) -> ImageFeatures:
    return extract(*args)


_tls = threading.local()


def _colmap_sift(num_features: int, contrast_threshold: float):
    """One pycolmap SIFT extractor per thread (CPU, single-threaded)."""
    key = (num_features, contrast_threshold)
    if getattr(_tls, "key", None) != key:
        import pycolmap

        o = pycolmap.FeatureExtractionOptions()
        o.num_threads = 1
        o.sift.max_num_features = num_features
        o.sift.peak_threshold = contrast_threshold / o.sift.octave_resolution
        _tls.sift, _tls.key = pycolmap.Sift(o, pycolmap.Device.cpu), key
    return _tls.sift


def _mutual_top2(a: np.ndarray, b: np.ndarray, block: int = 1024):
    """Top-2 statistics of S = a @ b.T, computed block by block with one sgemm per block.

    Returns (row_idx, row_s1, row_s2, col_s1, col_s2): for every row of a, the index
    of its most similar row of b and the two largest dot products; for every row of
    b, its two largest dot products. Column indices are not needed: row q and column
    t are mutual nearest neighbours iff S[q, t] equals the column maximum (a tie
    makes the column's second value equal to its first, which fails the ratio test).
    An argmax over axis 0 of a C-order block costs as much as the sgemm, so it is
    avoided."""
    n, m = len(a), len(b)
    r_idx = np.empty(n, np.int64)
    r1 = np.empty(n, np.float32)
    r2 = np.empty(n, np.float32)
    c1 = np.full(m, -np.inf, np.float32)
    c2 = np.full(m, -np.inf, np.float32)
    for r0 in range(0, n, block):
        S = a[r0:r0 + block] @ b.T
        rows = np.arange(len(S))
        kr = S.argmax(axis=1)
        r_idx[r0:r0 + block] = kr
        best = S[rows, kr]
        r1[r0:r0 + block] = best
        S[rows, kr] = -np.inf
        r2[r0:r0 + block] = S.max(axis=1)
        S[rows, kr] = best
        bc1 = S.max(axis=0)
        eq = S == bc1
        ties = eq.sum(axis=0) > 1
        S[eq] = -np.inf
        bc2 = np.where(ties, bc1, S.max(axis=0))
        c2 = np.maximum(np.maximum(np.minimum(c1, bc1), c2), bc2)
        c1 = np.maximum(c1, bc1)
    return r_idx, r1, r2, c1, c2


def match_pair_blas(d1: np.ndarray, d2: np.ndarray, ratio: float, angular: bool = False,
                    max_angle: float = 0.7) -> np.ndarray:
    """Same rule as match_pair, from dense similarity blocks (one sgemm per block).

    RootSIFT descriptors have unit L2 norm, so |x - y|^2 = 2 - 2 x.y and the
    nearest neighbour is the largest dot product. The ratio test is applied to
    the distances recovered from the dot products. With angular=True it is
    COLMAP's rule instead: the ratio test on descriptor angles arccos(x.y), and
    the best angle at most max_angle radians."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), np.uint32)

    def passes(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        if angular:
            a1 = np.arccos(np.clip(s1, -1.0, 1.0))
            a2 = np.arccos(np.clip(s2, -1.0, 1.0))
            return (a1 < ratio * a2) & (a1 <= max_angle)
        dist1 = np.sqrt(np.maximum(2.0 - 2.0 * s1, 0.0))
        dist2 = np.sqrt(np.maximum(2.0 - 2.0 * s2, 0.0))
        return dist1 < ratio * dist2

    f_idx, f1, f2, b1, b2 = _mutual_top2(d1, d2)
    q = np.nonzero(passes(f1, f2))[0]
    t = f_idx[q]
    keep = passes(b1[t], b2[t]) & (f1[q] == b1[t])
    return np.stack([q[keep], t[keep]], axis=1).astype(np.uint32).reshape(-1, 2)


def match_pair(d1: np.ndarray, d2: np.ndarray, ratio: float) -> np.ndarray:
    """Mutual nearest neighbours that pass Lowe's ratio test in both directions (OpenCV BFMatcher)."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), np.uint32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    fwd = matcher.knnMatch(d1, d2, k=2)
    bwd = matcher.knnMatch(d2, d1, k=2)
    best_b = {m[0].queryIdx: m[0].trainIdx for m in bwd
              if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    out = [(m[0].queryIdx, m[0].trainIdx) for m in fwd
           if len(m) == 2 and m[0].distance < ratio * m[1].distance
           and best_b.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(out, np.uint32).reshape(-1, 2)


def write_feature_file(path: Path, images: list[ImageFeatures],
                       pairs: list[tuple[int, int, np.ndarray]]) -> None:
    with open(path, "wb") as f:
        f.write(b"SFMF")
        f.write(struct.pack("<II", 1, len(images)))
        for im in images:
            name = im.name.encode()
            f.write(struct.pack("<I", len(name)))
            f.write(name)
            f.write(struct.pack("<IIdddII", im.width, im.height, im.focal, im.cx, im.cy, im.group,
                                len(im.keypoints)))
            f.write(np.ascontiguousarray(im.keypoints, "<f4").tobytes())
            f.write(np.ascontiguousarray(im.colors, np.uint8).tobytes())
        f.write(struct.pack("<I", len(pairs)))
        for i, j, m in pairs:
            f.write(struct.pack("<III", i, j, len(m)))
            f.write(np.ascontiguousarray(m, "<u4").tobytes())


def list_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.rglob("*") if p.suffix in IMAGE_EXTS)


MATCHERS = {"bf": match_pair, "blas": match_pair_blas,
            "blas_angular": lambda d1, d2, ratio: match_pair_blas(d1, d2, ratio, angular=True)}


def select_pairs_coarse(feats: list[ImageFeatures], ratio: float, num: int, k: int,
                        threads: int) -> list[tuple[int, int]]:
    """Cheap retrieval: match only the `num` strongest keypoints of every image
    for all pairs, then keep for every image its `k` partners with the most
    coarse matches (union over images, pairs with no coarse match dropped)."""
    n = len(feats)
    if n <= k + 1:
        return list(itertools.combinations(range(n), 2))
    sub = []
    for f in feats:
        order = np.argsort(-f.responses, kind="stable")[:num]
        sub.append(np.ascontiguousarray(f.descriptors[order]))
    all_pairs = list(itertools.combinations(range(n), 2))
    with ThreadPoolExecutor(threads) as pool:
        counts = list(pool.map(lambda ij: len(match_pair_blas(sub[ij[0]], sub[ij[1]], ratio)), all_pairs))
    score = np.zeros((n, n))
    for (i, j), c in zip(all_pairs, counts):
        score[i, j] = score[j, i] = c
    keep = set()
    for i in range(n):
        for j in np.argsort(-score[i], kind="stable")[:k]:
            if j != i and score[i, j] > 0:
                keep.add((min(i, j), max(i, j)))
    return sorted(keep)


def run(image_dir: Path, out: Path, calibration: Path | None, max_size: int, num_features: int,
        ratio: float, min_matches: int, threads: int, focal_px: float = 0.0,
        matcher: str = "blas", pair_selection: str = "exhaustive", coarse_features: int = 1024,
        coarse_k: int = 20, contrast_threshold: float = 0.02, extractor: str = "opencv") -> dict:
    t0 = time.perf_counter()
    calib_by_name: dict[str, tuple[float, float, float, float]] = {}
    group_by_name: dict[str, int] = {}
    names: list[str] | None = None
    if calibration is not None:
        cams = read_cameras_text(calibration / "cameras.txt")
        imgs = read_images_text(calibration / "images.txt")
        for im in imgs.values():
            c = cams[im.camera_id]
            group_by_name[im.name] = im.camera_id  # images of one physical camera share intrinsics
            if c.model == "PINHOLE":
                calib_by_name[im.name] = tuple(c.params[:4])
            elif c.model == "SIMPLE_PINHOLE":
                f, cx, cy = c.params[:3]
                calib_by_name[im.name] = (f, f, cx, cy)
            else:
                raise ValueError(f"unsupported calibration model {c.model}")
        names = sorted(calib_by_name)
    paths = list_images(image_dir)
    rel = {str(p.relative_to(image_dir)): p for p in paths}
    if names is None:
        names = sorted(rel)
    else:
        # ETH3D names are relative to the "images" folder.
        names = [n for n in names if n in rel]

    if calibration is None:
        # Without calibration, images with the same size and EXIF focal length are
        # assumed to come from one camera and share intrinsics.
        keys: dict[tuple, int] = {}
        from PIL import Image as PILImage

        for n in names:
            with PILImage.open(rel[n]) as im:  # header only, no decode
                size = im.size
            key = (size, round(exif_focal_px(rel[n], 1, 1), 4))
            group_by_name[n] = keys.setdefault(key, len(keys))
    jobs = [(rel[n], n, max_size, num_features, calib_by_name.get(n), group_by_name.get(n, names.index(n)),
             focal_px, contrast_threshold, extractor) for n in names]
    # OpenCV releases the GIL, so threads suffice; pycolmap's SIFT does not, so it runs in
    # worker processes (one single-threaded extractor each).
    pool_type = ProcessPoolExecutor if extractor == "pycolmap" else ThreadPoolExecutor
    with pool_type(threads) as pool:
        feats = list(pool.map(_extract_job, jobs))
    t1 = time.perf_counter()

    match_fn = MATCHERS[matcher]
    pair_ids = list(itertools.combinations(range(len(feats)), 2))
    num_exhaustive = len(pair_ids)
    if pair_selection == "coarse":
        pair_ids = select_pairs_coarse(feats, ratio, coarse_features, coarse_k, threads)
    t_sel = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        matches = list(pool.map(
            lambda ij: match_fn(feats[ij[0]].descriptors, feats[ij[1]].descriptors, ratio),
            pair_ids))
    pairs = [(i, j, m) for (i, j), m in zip(pair_ids, matches) if len(m) >= min_matches]
    t2 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    write_feature_file(out, feats, pairs)
    return {
        "num_images": len(feats),
        "mean_keypoints": float(np.mean([len(f.keypoints) for f in feats])) if feats else 0.0,
        "num_pairs_kept": len(pairs),
        "num_pairs_total": len(pair_ids),
        "num_pairs_matched": len(pair_ids),
        "num_pairs_exhaustive": num_exhaustive,
        "extract_seconds": t1 - t0,
        "match_seconds": t2 - t1,
        "pair_selection_seconds": t_sel - t1,
        "matcher": matcher,
        "extractor": extractor,
        "pair_selection": pair_selection,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=None,
                    help="directory with COLMAP cameras.txt/images.txt giving intrinsics")
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--num-features", type=int, default=12000)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--min-matches", type=int, default=15)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--focal-px", type=float, default=0.0,
                    help="focal length in original-image pixels for all images (overrides EXIF)")
    ap.add_argument("--matcher", choices=sorted(MATCHERS), default="blas",
                    help="blas: blocked dot products (default); bf: OpenCV BFMatcher (the original); "
                         "blas_angular: ratio test on descriptor angles with a 0.7 rad cap (COLMAP's rule)")
    ap.add_argument("--pair-selection", choices=["exhaustive", "coarse"], default="exhaustive",
                    help="coarse: match all pairs on the strongest --coarse-features keypoints, then "
                         "fully match only each image's --coarse-k best partners")
    ap.add_argument("--coarse-features", type=int, default=1024)
    ap.add_argument("--coarse-k", type=int, default=20)
    ap.add_argument("--contrast-threshold", type=float, default=0.02)
    ap.add_argument("--extractor", choices=["opencv", "pycolmap"], default="opencv",
                    help="SIFT implementation: OpenCV (default) or COLMAP's, through pycolmap")
    a = ap.parse_args()
    stats = run(a.images, a.out, a.calibration, a.max_size, a.num_features, a.ratio,
                a.min_matches, a.threads, a.focal_px, a.matcher, a.pair_selection,
                a.coarse_features, a.coarse_k, a.contrast_threshold, a.extractor)
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
