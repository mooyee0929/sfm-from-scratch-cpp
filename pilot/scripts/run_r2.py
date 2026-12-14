"""Round-2 driver for Z4-Sync (Joint-MAP + quality-gated edges + unseen synth50 OOD test).

Reads cached Round-1 sets & forward passes from --in-run (read-only), evaluates Joint-MAP
(z4map) and prior-calibrated classifier (cls+prior0), adds unseen 50%-rotated OOD condition
`synth50` on set 0 of every scene, runs only uncached FF passes into --out, and avoids
mutating the Round-1 directory.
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
from z4pilot import data, sync  # noqa: E402
from scripts.run_pilot import N_VIEWS, all_sets, canvas, load_base, resize_long  # noqa: E402

ALPHA = 0.5
PRIOR0 = math.log(12.0)
MIN_RATIO = 2.0
MODELS = ["vggt1b", "pi3", "vggtomega"]


def prep_r2(in_run: Path, out_run: Path, device: str = "cuda") -> None:
    from z4pilot.classifier import OrientationClassifier
    from z4pilot.matcher import PairScorer

    (out_run / "sets").mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    clf = scorer = None

    set_map = {(sc.dataset, sc.name, k): (sc, idx) for sc, k, idx in all_sets()}
    for f in sorted((in_run / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        out_f = out_run / "sets" / f.name
        if out_f.exists():
            continue
        # 1) Add cls+prior0 and z4map to every Round-1 condition
        for cname, c in rec["conditions"].items():
            inp = np.array(c["input"])
            T = np.array(c["table"])
            lp = np.array(c["cls_logp"])
            edges = sync.edges_from_table(T, min_ratio=MIN_RATIO)
            o_cp = sync.solve_joint(N_VIEWS, [], lp, alpha=0.0, prior0=PRIOR0)
            o_jm = sync.solve_joint(N_VIEWS, edges, lp, alpha=ALPHA, prior0=PRIOR0)
            c["applied"]["z4_r1"] = list(c["applied"]["z4+cls"])
            c["applied"]["cls+prior0"] = ((inp - o_cp) % 4).tolist()
            c["applied"]["z4map"] = ((inp - o_jm) % 4).tolist()
            c["edges_r2"] = [[i, j, r, round(w, 4)] for i, j, r, w in edges]

        # 2) On set 0 of every scene, add unseen OOD `synth50` (6/12 rotated photos)
        if rec["set"] == 0:
            if clf is None:
                clf = OrientationClassifier(dev)
                scorer = PairScorer(dev)
            sc, idx = set_map[(rec["dataset"], rec["scene"], 0)]
            up = np.array(rec["upright"])
            rng = np.random.default_rng(zlib.crc32(f"{sc.dataset}/{sc.name}/0/synth50".encode()))
            extra = np.zeros(N_VIEWS, int)
            pick = rng.choice(N_VIEWS, 6, replace=False)
            extra[pick] = rng.integers(1, 4, 6)
            inp = (up + extra) % 4

            base = [load_base(sc.paths[i]) for i in idx]
            L = np.stack([clf.log_probs([np.ascontiguousarray(np.rot90(b, a)) for a in range(4)]) for b in base])
            scorer.set_images(base)
            T = scorer.relative_table(inp.tolist())
            cls_lp = L[np.arange(N_VIEWS), inp]
            edges = sync.edges_from_table(T, min_ratio=MIN_RATIO)
            edges_r1 = sync.edges_from_table(T)
            o_cls = cls_lp.argmax(1)
            o_cp = sync.solve_joint(N_VIEWS, [], cls_lp, alpha=0.0, prior0=PRIOR0)
            o_r1 = sync.solve(N_VIEWS, edges_r1, cls_lp)
            o_jm = sync.solve_joint(N_VIEWS, edges, cls_lp, alpha=ALPHA, prior0=PRIOR0)
            rec["conditions"]["synth50"] = {
                "input": inp.tolist(),
                "applied": {
                    "none": inp.tolist(),
                    "oracle": up.tolist(),
                    "cls": ((inp - o_cls) % 4).tolist(),
                    "cls+prior0": ((inp - o_cp) % 4).tolist(),
                    "z4_r1": ((inp - o_r1) % 4).tolist(),
                    "z4map": ((inp - o_jm) % 4).tolist(),
                },
                "cls_logp": cls_lp.round(4).tolist(),
                "edges": [[i, j, r, round(w, 4)] for i, j, r, w in edges_r1],
                "edges_r2": [[i, j, r, round(w, 4)] for i, j, r, w in edges],
                "table": T.tolist(),
            }
            print(f"prep synth50 {rec['id']}", flush=True)
        out_f.write_text(json.dumps(rec))
    print("PREP_R2_DONE", flush=True)


def ff_r2(in_run: Path, out_run: Path, model: str, device: str = "cuda") -> None:
    from z4pilot.models import RUNNERS

    dev = torch.device(device)
    out = out_run / "ff" / model
    out.mkdir(parents=True, exist_ok=True)
    runner = None
    n_new = 0
    for f in sorted((out_run / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        sid = rec["id"]
        fo = out / f"{sid}.npz"
        if fo.exists():
            continue
        zin = np.load(in_run / "ff" / model / f"{sid}.npz")
        cache = {tuple(int(x) for x in r): (zin["R"][i], zin["t"][i], zin["conf"][i])
                 for i, r in enumerate(zin["turns"])}
        tta = json.loads(str(zin["tta"]))

        needed = []
        for cname, c in rec["conditions"].items():
            for turns in c["applied"].values():
                key = tuple(int(x) % 4 for x in turns)
                if key not in cache and key not in needed:
                    needed.append(key)

        if needed:
            if runner is None:
                runner = RUNNERS[model](dev)
            sc = data.load_scene(rec["dataset"], rec["scene"])
            name_idx = {n: i for i, n in enumerate(sc.names)}
            imgs = [resize_long(load_base(sc.paths[name_idx[n]]), runner.size) for n in rec["names"]]
            for key in needed:
                x = torch.stack([canvas(im, a, runner.size) for im, a in zip(imgs, key)]).to(dev)
                R, t, conf = runner(x)
                cache[key] = (R, t, conf)
                n_new += 1

        keys = list(cache)
        np.savez(fo, turns=np.array(keys), R=np.stack([cache[k][0] for k in keys]),
                 t=np.stack([cache[k][1] for k in keys]), conf=np.stack([cache[k][2] for k in keys]),
                 tta=json.dumps(tta))
    print(f"FF_R2_{model}_DONE (new_fwds={n_new})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = os.environ.get("Z4_DEVICE", "cuda")
    prep_r2(args.in_run, args.out, dev)
    for m in MODELS:
        ff_r2(args.in_run, args.out, m, dev)


if __name__ == "__main__":
    main()
