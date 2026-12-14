"""IGPS pilot inputs: π³ depth maps (GPU) and coarse SIFT retrieval scores (CPU).

  python scripts/igps/prep.py pi3       --data DATA --out OUT --scenes ...
  python scripts/igps/prep.py retrieval --data DATA --out OUT --features-root WORK --scenes ...

pi3: one π³ forward pass per scene (fp16, 518 px, same as scripts/feedforward_poses.py).
Writes OUT/<scene>/pi3_depth.npz with the image names, c2w poses, depth (local z) and
confidence at stride 2, and the network input size.

retrieval: re-extracts OpenCV SIFT exactly as the `blas` front-end (1600 px, 12k
features, contrast 0.02, GT calibration) and computes the repo's coarse retrieval
score (raw BLAS matches between the 1024 strongest keypoints) for every pair.
Writes OUT/<scene>/retrieval.npz. Also checks that the re-extracted keypoints equal
those in the cached features.bin.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))


def run_pi3(args) -> None:
    import torch

    sys.path.insert(0, str(args.pi3_repo))
    from pi3.models.pi3 import Pi3
    from feedforward_poses import load_images
    from sfm_py.colmap import read_images_text

    t0 = time.perf_counter()
    model = Pi3.from_pretrained("yyfz233/Pi3").cuda().eval()
    print(f"model load {time.perf_counter() - t0:.1f}s", flush=True)
    for s in args.scenes:
        sd = args.data / s
        calib = sd / "dslr_calibration_undistorted"
        names = sorted(im.name for im in read_images_text(calib / "images.txt").values())
        t1 = time.perf_counter()
        imgs = load_images([sd / "images" / n for n in names], args.width).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pred = model(imgs[None])
        torch.cuda.synchronize()
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        z = pred["local_points"][0, ..., 2].float().cpu().numpy()  # (N, H, W)
        conf = torch.sigmoid(pred["conf"][0, ..., 0].float()).cpu().numpy()
        out = args.out / s
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "pi3_depth.npz", names=np.array(names), c2w=c2w,
                            depth=z[:, ::2, ::2].astype(np.float16), conf=conf[:, ::2, ::2].astype(np.float16),
                            input_hw=np.array(imgs.shape[-2:]), stride=2)
        print(s, len(names), tuple(imgs.shape[-2:]), f"{time.perf_counter() - t1:.1f}s", flush=True)
        del pred, imgs
        torch.cuda.empty_cache()


def read_features_bin(path: Path):
    """Minimal reader of the SFMF feature file (see include/sfm/features_io.hpp)."""
    buf = path.read_bytes()
    off = 0

    def take(fmt_dtype, count):
        nonlocal off
        a = np.frombuffer(buf, dtype=fmt_dtype, count=count, offset=off)
        off += a.nbytes
        return a

    assert buf[:4] == b"SFMF"
    off = 4
    _ver, n = take("<u4", 2)
    images = []
    for _ in range(n):
        (ln,) = take("<u4", 1)
        name = buf[off:off + ln].decode()
        off += ln
        w, h = take("<u4", 2)
        f, cx, cy = take("<f8", 3)
        _group, nk = take("<u4", 2)
        xy = take("<f4", 2 * nk).reshape(-1, 2)
        take("u1", 3 * nk)
        images.append(dict(name=name, width=int(w), height=int(h), f=float(f), cx=float(cx),
                           cy=float(cy), xy=xy))
    (npairs,) = take("<u4", 1)
    pairs = {}
    for _ in range(npairs):
        i, j, m = take("<u4", 3)
        pairs[(int(i), int(j))] = take("<u4", 2 * m).reshape(-1, 2)
    return images, pairs


def run_retrieval(args) -> None:
    from sfm_py.frontend import extract, match_pair_blas, read_cameras_text, read_images_text

    for s in args.scenes:
        sd = args.data / s
        calib = sd / "dslr_calibration_undistorted"
        cams = read_cameras_text(calib / "cameras.txt")
        imgs = read_images_text(calib / "images.txt")
        cal, grp = {}, {}
        for im in imgs.values():
            c = cams[im.camera_id]
            grp[im.name] = im.camera_id
            cal[im.name] = tuple(c.params[:4]) if c.model == "PINHOLE" else (c.params[0], c.params[0], *c.params[1:3])
        names = sorted(cal)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.threads) as pool:
            feats = list(pool.map(lambda n: extract(sd / "images" / n, n, 1600, 12000, cal[n], grp[n]), names))
        t1 = time.perf_counter()
        sub = [np.ascontiguousarray(f.descriptors[np.argsort(-f.responses, kind="stable")[:1024]]) for f in feats]
        pairs = list(itertools.combinations(range(len(feats)), 2))
        with ThreadPoolExecutor(args.threads) as pool:
            counts = list(pool.map(lambda ij: len(match_pair_blas(sub[ij[0]], sub[ij[1]], 0.8)), pairs))
        t2 = time.perf_counter()
        score = np.zeros((len(feats), len(feats)), np.float32)
        for (i, j), c in zip(pairs, counts):
            score[i, j] = score[j, i] = c
        cached, _ = read_features_bin(args.features_root / s / "blas" / "features.bin")
        same = all(c["name"] == f.name and len(c["xy"]) == len(f.keypoints)
                   and np.allclose(c["xy"], f.keypoints, atol=1e-3) for c, f in zip(cached, feats))
        out = args.out / s
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "retrieval.npz", names=np.array(names), score=score)
        (out / "retrieval.json").write_text(json.dumps(
            {"extract_seconds": t1 - t0, "coarse_match_seconds": t2 - t1, "keypoints_equal_cache": bool(same)}))
        print(s, len(names), f"extract {t1 - t0:.1f}s coarse {t2 - t1:.1f}s keypoints_equal_cache={same}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pi3", "retrieval"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--features-root", type=Path)
    ap.add_argument("--pi3-repo", type=Path, default=ROOT / "third_party" / "Pi3")
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    run_pi3(a) if a.what == "pi3" else run_retrieval(a)


if __name__ == "__main__":
    main()
