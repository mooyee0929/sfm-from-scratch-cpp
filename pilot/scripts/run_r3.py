"""Round-3 driver (PILOT.md section 7): prior-work baselines + held-out Tanks and Temples.

  python scripts/run_r3.py prep --in-r2 RUN_R2 --out RUN3     # dev sets + new baselines; T&T sets (GPU)
  python scripts/run_r3.py ff --in-r2 RUN_R2 --out RUN3 --model vggt1b   # forwards, ffroll, T&T TTA (GPU)
  (G3T runs in its own process: scripts/run_g3t.py, because its package is also named `vggt`.)

Round-2 sets and forwards are read from RUN_R2 and never modified. Resumable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import baselines, data, sync  # noqa: E402
from scripts.run_pilot import AMBIGUOUS_MARGIN, N_VIEWS, canvas, load_base, resize_long  # noqa: E402

ALPHA = 0.5
PRIOR0 = math.log(12.0)
MIN_RATIO = 2.0
DEVICE = os.environ.get("Z4_DEVICE", "cuda")
TNT_SETS = 3
TNT_CONDS = {"synth0": 3, "synth1": 3, "synth50": 6}  # turned photos per condition


def add_methods(c: dict, inp: np.ndarray, cls_lp: np.ndarray, eff_lp: np.ndarray, T: np.ndarray) -> None:
    """Classifier- and graph-based methods (model independent) into c['applied']."""
    edges = sync.edges_from_table(T, min_ratio=MIN_RATIO)
    o = {
        "effv2": eff_lp.argmax(1),
        "effv2+prior0": sync.solve_joint(N_VIEWS, [], eff_lp, alpha=0.0, prior0=PRIOR0),
        "cls10": baselines.cls10(cls_lp),
        "imc_mst": baselines.imc_mst(T),
        "mst+cls": baselines.imc_mst(T, cls_lp),
        "z4map[effv2]": sync.solve_joint(N_VIEWS, edges, eff_lp, alpha=ALPHA, prior0=PRIOR0),
    }
    for k, v in o.items():
        c["applied"][k] = ((inp - v) % 4).tolist()
    c["effv2_logp"] = eff_lp.round(4).tolist()


def class_probs(clf, eff, base):
    L = np.stack([clf.log_probs([np.ascontiguousarray(np.rot90(b, a)) for a in range(4)]) for b in base])
    E = np.stack([eff.log_probs([np.ascontiguousarray(np.rot90(b, a)) for a in range(4)]) for b in base])
    return L, E  # (N, 4 turns of the stored pixels, 4 classes)


def prep_dev(in_r2: Path, out: Path, clf, eff):
    for f in sorted((in_r2 / "sets").glob("*.json")):
        fo = out / "sets" / f.name
        if fo.exists():
            continue
        rec = json.loads(f.read_text())
        sc = data.load_scene(rec["dataset"], rec["scene"])
        name_idx = {n: i for i, n in enumerate(sc.names)}
        base = [load_base(sc.paths[name_idx[n]]) for n in rec["names"]]
        _, E = class_probs(clf, eff, base)
        for cname, c in rec["conditions"].items():
            inp = np.array(c["input"])
            add_methods(c, inp, np.array(c["cls_logp"]), E[np.arange(N_VIEWS), inp], np.array(c["table"]))
        fo.write_text(json.dumps(rec))
        print(f"prep dev {rec['id']}", flush=True)


def tnt_conditions(sc, k, idx):
    up = sc.upright[idx].copy()
    amb = sc.up_margin[idx] < AMBIGUOUS_MARGIN
    up[amb] = 0
    conds = {"clean": up.tolist()}
    for cname, n_rot in TNT_CONDS.items():
        rng = np.random.default_rng(zlib.crc32(f"{sc.dataset}/{sc.name}/{k}/{cname}".encode()))
        extra = np.zeros(N_VIEWS, int)
        pick = rng.choice(N_VIEWS, n_rot, replace=False)
        extra[pick] = rng.integers(1, 4, n_rot)
        conds[cname] = ((up + extra) % 4).tolist()
    return up, amb, conds


def prep_tnt(out: Path, clf, eff, scorer, dataset: str = "tnt", scenes=None):
    """Held-out sets (T&T; DTU for the PILOT.md section 9 check): same sets, conditions and methods."""
    for scene in scenes or data.TNT_SCENES:
        sc = data.load_scene(dataset, scene)
        for k, idx in enumerate(data.make_sets(len(sc.names), N_VIEWS, TNT_SETS)):
            sid = f"{dataset}_{scene}_{k}"
            fo = out / "sets" / f"{sid}.json"
            if fo.exists():
                continue
            t0 = time.time()
            base = [load_base(sc.paths[i]) for i in idx]
            L, E = class_probs(clf, eff, base)
            scorer.set_images(base)
            up, amb, conds = tnt_conditions(sc, k, idx)
            rec = {"id": sid, "dataset": dataset, "scene": scene, "set": k, "names": [sc.names[i] for i in idx],
                   "R": sc.R[idx].tolist(), "t": sc.t[idx].tolist(), "upright": up.tolist(),
                   "ambiguous": amb.tolist(), "conditions": {}}
            for cname, inp_l in conds.items():
                inp = np.array(inp_l)
                o_true = (inp - up) % 4
                T = scorer.relative_table(inp_l)
                cls_lp = L[np.arange(N_VIEWS), inp]
                edges_r1 = sync.edges_from_table(T)
                edges = sync.edges_from_table(T, min_ratio=MIN_RATIO)
                o = {"cls": cls_lp.argmax(1),
                     "cls+prior0": sync.solve_joint(N_VIEWS, [], cls_lp, alpha=0.0, prior0=PRIOR0),
                     "z4_r1": sync.solve(N_VIEWS, edges_r1, cls_lp),
                     "z4map": sync.solve_joint(N_VIEWS, edges, cls_lp, alpha=ALPHA, prior0=PRIOR0)}
                c = {"input": inp_l,
                     "applied": {"none": inp_l, "oracle": up.tolist(),
                                 **{m: ((inp - v) % 4).tolist() for m, v in o.items()}},
                     "cls_logp": cls_lp.round(4).tolist(),
                     "edges": [[i, j, r, round(w, 4)] for i, j, r, w in edges_r1],
                     "edges_r2": [[i, j, r, round(w, 4)] for i, j, r, w in edges],
                     "edge_correct": [int(r == (o_true[i] - o_true[j]) % 4) for i, j, r, w in edges],
                     "table": T.tolist()}
                add_methods(c, inp, cls_lp, E[np.arange(N_VIEWS), inp], T)
                rec["conditions"][cname] = c
            fo.write_text(json.dumps(rec))
            cc = rec["conditions"]
            print(f"prep {sid}: {time.time() - t0:.1f}s, gated edges correct "
                  + " ".join(f"{n}:{sum(v['edge_correct'])}/{len(v['edge_correct'])}" for n, v in cc.items()),
                  flush=True)


def prep(args):
    from z4pilot.classifier import OrientationClassifier
    from z4pilot.matcher import PairScorer

    dev = torch.device(DEVICE)
    (args.out / "sets").mkdir(parents=True, exist_ok=True)
    clf, eff = OrientationClassifier(dev), baselines.EffV2Classifier(dev)
    prep_dev(args.in_r2, args.out, clf, eff)
    prep_tnt(args.out, clf, eff, PairScorer(dev))
    print("PREP_R3_DONE", flush=True)


def prep_dtu(args):
    from z4pilot.classifier import OrientationClassifier
    from z4pilot.matcher import PairScorer

    dev = torch.device(DEVICE)
    (args.out / "sets").mkdir(parents=True, exist_ok=True)
    clf, eff = OrientationClassifier(dev), baselines.EffV2Classifier(dev)
    prep_tnt(args.out, clf, eff, PairScorer(dev), dataset="dtu", scenes=data.DTU_SCENES)
    print("PREP_DTU_DONE", flush=True)


def ff(args):
    from z4pilot.models import RUNNERS

    dev = torch.device(DEVICE)
    out = args.out / "ff" / args.model
    out.mkdir(parents=True, exist_ok=True)
    runner, n_new, t0 = None, 0, time.time()
    for f in sorted((args.out / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        sid = rec["id"]
        fo = out / f"{sid}.npz"
        if fo.exists():
            continue
        cache, tta = {}, {}
        fin = args.in_r2 / "ff" / args.model / f"{sid}.npz"
        if fin.exists():
            z = np.load(fin)
            cache = {tuple(int(x) for x in r): (z["R"][i], z["t"][i], z["conf"][i]) for i, r in enumerate(z["turns"])}
            tta = json.loads(str(z["tta"]))
        imgs = None

        def run(turns):
            nonlocal runner, imgs, n_new
            key = tuple(int(x) % 4 for x in turns)
            if key not in cache:
                if runner is None:
                    runner = RUNNERS[args.model](dev)
                if imgs is None:
                    sc = data.load_scene(rec["dataset"], rec["scene"])
                    name_idx = {n: i for i, n in enumerate(sc.names)}
                    imgs = [resize_long(load_base(sc.paths[name_idx[n]]), runner.size) for n in rec["names"]]
                x = torch.stack([canvas(im, a, runner.size) for im, a in zip(imgs, key)]).to(dev)
                cache[key] = runner(x)
                n_new += 1
            return cache[key]

        extra = {}
        for cname, c in rec["conditions"].items():
            inp = np.array(c["input"])
            for turns in c["applied"].values():
                run(turns)
            R_none, _, _ = run(inp)
            extra[f"{cname}/ffroll"] = ((inp - baselines.ffroll(R_none)) % 4).tolist()
            run(extra[f"{cname}/ffroll"])
            if rec["dataset"] == "tnt" and f"{cname}/tta" not in tta:
                S = np.zeros((N_VIEWS, 4, 2))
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
                 tta=json.dumps(tta), extra=json.dumps(extra))
        print(f"{args.model} {sid}: {len(keys)} tuples, new total {n_new}, {time.time() - t0:.0f}s", flush=True)
    print(f"FF_R3_{args.model}_DONE (new_fwds={n_new})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "prep_dtu", "ff"])
    ap.add_argument("--in-r2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="vggt1b")
    args = ap.parse_args()
    {"prep": prep, "prep_dtu": prep_dtu, "ff": ff}[args.stage](args)


if __name__ == "__main__":
    main()
