"""Z4-Sync pilot driver.

  python scripts/run_pilot.py prep --out DIR [--limit N]        # matcher + classifier + decisions (GPU)
  python scripts/run_pilot.py ff --out DIR --model vggt1b [--tta-scope all|eth3d] [--limit N]

prep writes DIR/sets/<set id>.json: GT, the input turn of every photo per condition, and the
turn each method applies (relative to the stored pixels). ff runs a feed-forward model on
every distinct turn tuple needed (methods, oracle, TTA probes) and writes
DIR/ff/<model>/<set id>.npz. Both are resumable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import os
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import data, sync  # noqa: E402

N_VIEWS = 12
DEVICE = os.environ.get("Z4_DEVICE", "cuda")
N_ROT = 3
SETS_PER_SCENE = {"eth3d": 3, "m360": 2}
AMBIGUOUS_MARGIN = 0.3  # camera looks nearly straight up/down: 'upright' undefined
NATIVE_SCENES = {"delivery_area", "playground", "relief", "relief_2"}


def all_sets():
    out = []
    for ds, scenes in (("eth3d", data.ETH3D_SCENES), ("m360", data.M360_SCENES)):
        for s in scenes:
            sc = data.load_scene(ds, s)
            for k, idx in enumerate(data.make_sets(len(sc.names), N_VIEWS, SETS_PER_SCENE[ds])):
                out.append((sc, k, idx))
    return out


def load_base(path: Path, long_side: int = 1024) -> np.ndarray:
    im = Image.open(path)
    im.draft("RGB", (long_side, long_side))  # fast JPEG decode at >= long_side
    im = im.convert("RGB")
    s = long_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.LANCZOS)
    return np.asarray(im)


def conditions(sc, k, idx):
    up = sc.upright[idx].copy()
    amb = sc.up_margin[idx] < AMBIGUOUS_MARGIN
    up[amb] = 0  # keep as shot
    conds = {"clean": up.tolist()}
    for d in range(2):
        rng = np.random.default_rng(zlib.crc32(f"{sc.dataset}/{sc.name}/{k}/{d}".encode()))
        extra = np.zeros(N_VIEWS, int)
        pick = rng.choice(N_VIEWS, N_ROT, replace=False)
        extra[pick] = rng.integers(1, 4, N_ROT)
        conds[f"synth{d}"] = ((up + extra) % 4).tolist()
    if sc.dataset == "eth3d" and sc.name in NATIVE_SCENES and (sc.upright[idx] != 0).any():
        conds["native"] = [0] * N_VIEWS
    return up, amb, conds


def prep(args):
    from z4pilot.classifier import OrientationClassifier
    from z4pilot.matcher import PairScorer

    dev = torch.device(DEVICE)
    clf = OrientationClassifier(dev)
    scorer = PairScorer(dev)
    out = args.out / "sets"
    out.mkdir(parents=True, exist_ok=True)
    sets = all_sets()[: args.limit or None]
    for sc, k, idx in sets:
        sid = f"{sc.dataset}_{sc.name}_{k}"
        f = out / f"{sid}.json"
        if f.exists():
            continue
        t0 = time.time()
        base = [load_base(sc.paths[i]) for i in idx]
        L = np.stack([clf.log_probs([np.ascontiguousarray(np.rot90(b, a)) for a in range(4)]) for b in base])  # (12, 4 turns, 4 classes)
        scorer.set_images(base)
        up, amb, conds = conditions(sc, k, idx)
        rec = {"id": sid, "dataset": sc.dataset, "scene": sc.name, "set": k, "names": [sc.names[i] for i in idx],
               "R": sc.R[idx].tolist(), "t": sc.t[idx].tolist(), "upright": up.tolist(), "ambiguous": amb.tolist(),
               "conditions": {}}
        for cname, inp in conds.items():
            inp = np.array(inp)
            o_true = (inp - up) % 4
            T = scorer.relative_table(inp.tolist())
            edges = sync.edges_from_table(T)
            cls_lp = L[np.arange(N_VIEWS), inp]  # classifier on the photo as given
            cls_k = cls_lp.argmax(1)
            o_z4 = sync.solve(N_VIEWS, edges)
            o_z4c = sync.solve(N_VIEWS, edges, cls_lp)
            rel_ok = [int(r == (o_true[i] - o_true[j]) % 4) for i, j, r, w in edges]
            rec["conditions"][cname] = {
                "input": inp.tolist(),
                "applied": {"none": inp.tolist(), "oracle": up.tolist(),
                            "cls": ((inp - cls_k) % 4).tolist(),
                            "z4": ((inp - o_z4) % 4).tolist(),
                            "z4+cls": ((inp - o_z4c) % 4).tolist()},
                "cls_logp": cls_lp.round(4).tolist(),
                "edges": [[i, j, r, round(w, 4)] for i, j, r, w in edges],
                "edge_correct": rel_ok,
                "table": T.tolist(),
            }
        f.write_text(json.dumps(rec))
        c = rec["conditions"]
        print(f"{sid}: {time.time() - t0:.1f}s, {len(scorer.cache)} matches, edges "
              + " ".join(f"{n}:{sum(v['edge_correct'])}/{len(v['edges'])}" for n, v in c.items()), flush=True)


def canvas(img: np.ndarray, turn: int, size: int) -> torch.Tensor:
    r = np.rot90(img, turn)
    h, w = r.shape[:2]
    out = np.full((size, size, 3), 255, np.uint8)  # white padding, as VGGT's 'pad' mode
    y0, x0 = (size - h) // 2, (size - w) // 2
    out[y0:y0 + h, x0:x0 + w] = r
    return torch.from_numpy(out).permute(2, 0, 1).float().div(255)


def resize_long(img: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(img)
    s = size / max(im.size)
    return np.asarray(im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.LANCZOS))


def ff(args):
    from z4pilot.models import RUNNERS

    dev = torch.device(DEVICE)
    t0 = time.time()
    runner = RUNNERS[args.model](dev)
    print(f"{args.model}: loaded in {time.time() - t0:.0f}s", flush=True)
    out = args.out / "ff" / args.model
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((args.out / "sets").glob("*.json"))[: args.limit or None]
    n_fwd, t_fwd = 0, 0.0
    for f in files:
        rec = json.loads(f.read_text())
        fo = out / f"{rec['id']}.npz"
        if fo.exists():
            continue
        sc = data.load_scene(rec["dataset"], rec["scene"])
        name_idx = {n: i for i, n in enumerate(sc.names)}
        imgs = [resize_long(load_base(sc.paths[name_idx[n]]), runner.size) for n in rec["names"]]
        cache = {}

        def run(turns):
            nonlocal n_fwd, t_fwd
            key = tuple(int(x) % 4 for x in turns)
            if key not in cache:
                x = torch.stack([canvas(im, a, runner.size) for im, a in zip(imgs, key)]).to(dev)
                DEVICE == "cuda" and torch.cuda.synchronize()
                t1 = time.time()
                R, t, conf = runner(x)
                DEVICE == "cuda" and torch.cuda.synchronize()
                t_fwd += time.time() - t1
                n_fwd += 1
                cache[key] = (R, t, conf)
            return cache[key]

        tta_ok = args.tta_scope == "all" or rec["dataset"] == "eth3d"
        tta = {}
        for cname, c in rec["conditions"].items():
            for turns in c["applied"].values():
                run(turns)
            if not tta_ok or (args.tta_scope == "eth3d" and cname == "synth1"):
                continue
            inp = np.array(c["input"])
            S = np.zeros((N_VIEWS, 4, 2))  # per photo, extra turn k: (set-mean conf, own conf)
            for i in range(N_VIEWS):
                for k in range(4):
                    tt = inp.copy()
                    tt[i] = (tt[i] + k) % 4
                    _, _, conf = run(tt)
                    S[i, k] = conf.mean(), conf[i]
            for v, name in ((0, "tta"), (1, "tta_own")):
                applied = ((inp + S[:, :, v].argmax(1)) % 4).tolist()
                run(applied)
                tta[f"{cname}/{name}"] = applied
            tta[f"{cname}/scores"] = S.round(5).tolist()
        keys = list(cache)
        np.savez(fo, turns=np.array(keys), R=np.stack([cache[k][0] for k in keys]),
                 t=np.stack([cache[k][1] for k in keys]), conf=np.stack([cache[k][2] for k in keys]),
                 tta=json.dumps(tta))
        print(f"{rec['id']}: {len(keys)} forwards, total {n_fwd} fwd, mean {t_fwd / max(n_fwd, 1):.3f}s/fwd, "
              f"elapsed {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0:.1f} GiB", flush=True)
        timing = {"n_fwd": n_fwd, "t_fwd": t_fwd, "elapsed": time.time() - t0, "sets_done": len(list(out.glob("*.npz")))}
        (out / "timing.json").write_text(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "ff"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="vggt1b")
    ap.add_argument("--tta-scope", choices=["all", "eth3d"], default="all")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    prep(args) if args.stage == "prep" else ff(args)


if __name__ == "__main__":
    main()
