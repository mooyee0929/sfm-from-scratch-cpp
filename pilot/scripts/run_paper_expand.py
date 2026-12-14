"""Paper expansion for Z4-Sync (GO):
1. Add 4th architecture family `da3large` (DA3-LARGE-1.1) to existing N=12 sets (all 53 + synth50).
2. Run N=24 Large-Set evaluation across 10 ETH3D (>=24 imgs) + 7 Mip-NeRF 360 scenes (`clean`,
   `synth25` = 6/24 rotated, `synth50` = 12/24 rotated) with wall-clock timing & 4 models.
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
from z4pilot import data, metrics, sync  # noqa: E402
from z4pilot.data import rz  # noqa: E402
from z4pilot.models import RUNNERS  # noqa: E402
from scripts.evaluate import margin, mean, orient_summary, orientation_rows, sel  # noqa: E402
from scripts.run_pilot import AMBIGUOUS_MARGIN, canvas, load_base, resize_long  # noqa: E402

ALPHA = 0.5
PRIOR0 = math.log(12.0)
MIN_RATIO = 2.0
ALL_MODELS = ["vggt1b", "pi3", "vggtomega", "da3large"]


def run_da3_12(run_r2: Path, device: str) -> None:
    dev = torch.device(device)
    out = run_r2 / "ff" / "da3large"
    out.mkdir(parents=True, exist_ok=True)
    runner = None
    for f in sorted((run_r2 / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        fo = out / f"{rec['id']}.npz"
        if fo.exists():
            continue
        if runner is None:
            runner = RUNNERS["da3large"](dev)
        sc = data.load_scene(rec["dataset"], rec["scene"])
        name_idx = {n: i for i, n in enumerate(sc.names)}
        imgs = [resize_long(load_base(sc.paths[name_idx[n]]), runner.size) for n in rec["names"]]
        cache = {}
        for cname, c in rec["conditions"].items():
            for m in ("none", "oracle", "cls", "cls+prior0", "z4_r1", "z4map"):
                if m not in c["applied"]:
                    continue
                key = tuple(int(x) % 4 for x in c["applied"][m])
                if key not in cache:
                    x = torch.stack([canvas(im, a, runner.size) for im, a in zip(imgs, key)]).to(dev)
                    R, t, conf = runner(x)
                    cache[key] = (R, t, conf)
        keys = list(cache)
        np.savez(fo, turns=np.array(keys), R=np.stack([cache[k][0] for k in keys]),
                 t=np.stack([cache[k][1] for k in keys]), conf=np.stack([cache[k][2] for k in keys]),
                 tta=json.dumps({}))
    print("DA3_N12_DONE", flush=True)


def prep_large24(out24: Path, device: str) -> None:
    from z4pilot.classifier import OrientationClassifier
    from z4pilot.matcher import PairScorer

    (out24 / "sets").mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    clf = PairScorer(dev)
    scorer = PairScorer(dev)
    # Fix typo: clf should be OrientationClassifier
    clf = OrientationClassifier(dev)

    N = 24
    scenes = [("eth3d", s) for s in data.ETH3D_SCENES] + [("m360", s) for s in data.M360_SCENES]
    for ds, sname in scenes:
        sc = data.load_scene(ds, sname)
        if len(sc.names) < N:
            continue
        sid = f"{ds}_{sname}_n24"
        out_f = out24 / "sets" / f"{sid}.json"
        if out_f.exists():
            continue
        idx = np.linspace(0, len(sc.names) - 1, N).round().astype(int)
        up = sc.upright[idx].copy()
        amb = sc.up_margin[idx] < AMBIGUOUS_MARGIN
        up[amb] = 0
        conds = {"clean": up.tolist()}
        for cname, k_rot in [("synth25", 6), ("synth50", 12)]:
            rng = np.random.default_rng(zlib.crc32(f"{ds}/{sname}/n24/{cname}".encode()))
            extra = np.zeros(N, int)
            pick = rng.choice(N, k_rot, replace=False)
            extra[pick] = rng.integers(1, 4, k_rot)
            conds[cname] = ((up + extra) % 4).tolist()

        t0 = time.perf_counter()
        base = [load_base(sc.paths[i]) for i in idx]
        L = np.stack([clf.log_probs([np.ascontiguousarray(np.rot90(b, a)) for a in range(4)]) for b in base])
        scorer.set_images(base)
        t_feat = time.perf_counter() - t0

        rec = {"id": sid, "dataset": ds, "scene": sname, "set": 0,
               "names": [sc.names[i] for i in idx], "R": sc.R[idx].tolist(), "t": sc.t[idx].tolist(),
               "upright": up.tolist(), "ambiguous": amb.tolist(), "t_feat_s": t_feat, "conditions": {}}
        for cname, inp_l in conds.items():
            t1 = time.perf_counter()
            inp = np.array(inp_l)
            T = scorer.relative_table(inp_l)
            cls_lp = L[np.arange(N), inp]
            o_cls = cls_lp.argmax(1)
            o_cp = sync.solve_joint(N, [], cls_lp, alpha=0.0, prior0=PRIOR0)
            edges_r1 = sync.edges_from_table(T)
            edges_r2 = sync.edges_from_table(T, min_ratio=MIN_RATIO)
            o_r1 = sync.solve(N, edges_r1, cls_lp)
            o_jm = sync.solve_joint(N, edges_r2, cls_lp, alpha=ALPHA, prior0=PRIOR0)
            t_sync = time.perf_counter() - t1
            rec["conditions"][cname] = {
                "input": inp_l,
                "applied": {
                    "none": inp_l, "oracle": up.tolist(),
                    "cls": ((inp - o_cls) % 4).tolist(),
                    "cls+prior0": ((inp - o_cp) % 4).tolist(),
                    "z4_r1": ((inp - o_r1) % 4).tolist(),
                    "z4map": ((inp - o_jm) % 4).tolist(),
                },
                "t_sync_s": t_sync,
            }
        out_f.write_text(json.dumps(rec))
        print(f"prep24 {sid} (feat={t_feat:.1f}s)", flush=True)
    print("PREP_24_DONE", flush=True)


def run_ff24(out24: Path, model: str, device: str) -> None:
    dev = torch.device(device)
    out = out24 / "ff" / model
    out.mkdir(parents=True, exist_ok=True)
    runner = None
    t_fwd_list = []
    for f in sorted((out24 / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        fo = out / f"{rec['id']}.npz"
        if fo.exists():
            continue
        if runner is None:
            runner = RUNNERS[model](dev)
        sc = data.load_scene(rec["dataset"], rec["scene"])
        name_idx = {n: i for i, n in enumerate(sc.names)}
        imgs = [resize_long(load_base(sc.paths[name_idx[n]]), runner.size) for n in rec["names"]]
        cache = {}
        for cname, c in rec["conditions"].items():
            for turns in c["applied"].values():
                key = tuple(int(x) % 4 for x in turns)
                if key not in cache:
                    x = torch.stack([canvas(im, a, runner.size) for im, a in zip(imgs, key)]).to(dev)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    R, t, conf = runner(x)
                    torch.cuda.synchronize()
                    t_fwd_list.append(time.perf_counter() - t0)
                    cache[key] = (R, t, conf)
        keys = list(cache)
        np.savez(fo, turns=np.array(keys), R=np.stack([cache[k][0] for k in keys]),
                 t=np.stack([cache[k][1] for k in keys]), conf=np.stack([cache[k][2] for k in keys]))
    print(f"FF24_{model}_DONE (mean_fwd={np.mean(t_fwd_list) if t_fwd_list else 0:.2f}s)", flush=True)


def summarize(run_r2: Path, out24: Path, out_md: Path, out_json: Path) -> None:
    # 1) DA3-Large N=12 results on Round-2 protocol + all 4 models table
    sets12 = [json.loads(f.read_text()) for f in sorted((run_r2 / "sets").glob("*.json"))]
    res12 = {}
    for model in ALL_MODELS:
        rows_eth, rows_360, rows_50_eth, rows_50_360 = [], [], [], []
        for rec in sets12:
            fp = run_r2 / "ff" / model / f"{rec['id']}.npz"
            if not fp.exists():
                continue
            z = np.load(fp)
            fwd = {"index": {tuple(int(x) for x in r): i for i, r in enumerate(z["turns"])}, "R": z["R"], "t": z["t"]}
            for cname, c in rec["conditions"].items():
                for m, a in c["applied"].items():
                    if m not in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle"):
                        continue
                    key = tuple(int(x) % 4 for x in a)
                    k = fwd["index"][key]
                    Rb = np.stack([rz(x).T @ R for x, R in zip(key, fwd["R"][k])])
                    tb = np.stack([rz(x).T @ t for x, t in zip(key, fwd["t"][k])])
                    _, rr, tt = metrics.relative_pose_errors(Rb, tb, np.array(rec["R"]), np.array(rec["t"]))
                    row = {"set": rec["id"], "cond": cname, "method": m, "auc10": metrics.auc(np.maximum(rr, tt), 10)}
                    if cname == "synth50":
                        (rows_50_eth if rec["dataset"] == "eth3d" else rows_50_360).append(row)
                    else:
                        (rows_eth if rec["dataset"] == "eth3d" else rows_360).append(row)
        # Remap z4map -> z4+cls for margin()
        eth_m = [{**r, "method": ("z4+cls" if r["method"] == "z4map" else r["method"])} for r in rows_eth]
        res12[model] = {
            "eth_auc": {m: mean(sel(rows_eth, method=m), "auc10") for m in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle")},
            "eth_vs_cls": margin(eth_m, ["cls"]),
            "eth_vs_cp": margin(eth_m, ["cls+prior0"]),
            "m360_auc": {m: mean(sel(rows_360, method=m), "auc10") for m in ("cls", "z4_r1", "z4map", "oracle")},
            "synth50_eth": {m: mean(sel(rows_50_eth, method=m), "auc10") for m in ("none", "cls", "cls+prior0", "z4map", "oracle")},
        }

    # 2) N=24 Large-Set results
    sets24 = [json.loads(f.read_text()) for f in sorted((out24 / "sets").glob("*.json"))]
    rows24 = []
    for rec in sets24:
        for model in ALL_MODELS:
            fp = out24 / "ff" / model / f"{rec['id']}.npz"
            if not fp.exists():
                continue
            z = np.load(fp)
            fwd = {"index": {tuple(int(x) for x in r): i for i, r in enumerate(z["turns"])}, "R": z["R"], "t": z["t"]}
            for cname, c in rec["conditions"].items():
                for m, a in c["applied"].items():
                    key = tuple(int(x) % 4 for x in a)
                    k = fwd["index"][key]
                    Rb = np.stack([rz(x).T @ R for x, R in zip(key, fwd["R"][k])])
                    tb = np.stack([rz(x).T @ t for x, t in zip(key, fwd["t"][k])])
                    _, rr, tt = metrics.relative_pose_errors(Rb, tb, np.array(rec["R"]), np.array(rec["t"]))
                    row = {"model": model, "dataset": rec["dataset"], "set": rec["id"], "cond": cname, "method": m,
                           "auc10": metrics.auc(np.maximum(rr, tt), 10)}
                    row.update(orientation_rows(rec, cname, a))
                    rows24.append(row)

    res24 = {"orient": {}, "auc10": {}, "delta_vs_cls": {}, "delta_vs_cp": {}}
    m0 = ALL_MODELS[0]
    for ds in ("eth3d", "m360"):
        for m in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle"):
            res24["orient"][f"{ds}/{m}"] = orient_summary(sel(rows24, dataset=ds, model=m0, method=m))
    for model in ALL_MODELS:
        for ds in ("eth3d", "m360"):
            for m in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle"):
                res24["auc10"][f"{model}/{ds}/{m}"] = mean(sel(rows24, dataset=ds, model=model, method=m), "auc10")
        eth_m = [{**r, "method": ("z4+cls" if r["method"] == "z4map" else r["method"])}
                 for r in sel(rows24, dataset="eth3d", model=model)]
        res24["delta_vs_cls"][model] = margin(eth_m, ["cls"])
        res24["delta_vs_cp"][model] = margin(eth_m, ["cls+prior0"])

    out_json.write_text(json.dumps({"n12_4models": res12, "n24_large": res24}, indent=2))
    L = ["# Z4-Sync Paper Expansion: 4 Models & N=24 Large Sets\n"]
    L.append("## 1. N=12 All 4 Model Families (ETH3D 129 + Mip-NeRF 360 42)\n")
    L.append("| model | none | cls | cls+prior0 | z4_r1 | z4map (ours) | oracle | Δ vs cls [CI] | Δ vs cls+prior0 [CI] | m360 z4map / oracle |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    for m in ALL_MODELS:
        e = res12[m]["eth_auc"]
        dc = res12[m]["eth_vs_cls"]
        dp = res12[m]["eth_vs_cp"]
        m3 = res12[m]["m360_auc"]
        L.append(f"| {m} | {e['none']:.3f} | {e['cls']:.3f} | {e['cls+prior0']:.3f} | {e['z4_r1']:.3f} | {e['z4map']:.3f} | {e['oracle']:.3f} | {dc['delta']:+.3f} [{dc['lo']:+.3f},{dc['hi']:+.3f}] | {dp['delta']:+.3f} [{dp['lo']:+.3f},{dp['hi']:+.3f}] | {m3['z4map']:.3f} / {m3['oracle']:.3f} |")

    L.append("\n## 2. N=24 Large-Set Evaluation (10 ETH3D + 7 Mip-NeRF 360 × {clean, synth25, synth50})\n")
    L.append("### Orientation & Set-Exactness (Zero Mis-Oriented Frames in Full 24-Photo Collection)\n")
    L.append("| dataset | method | OA | FF | rot_fix | set_exact |")
    L.append("|---|---|---:|---:|---:|---:|")
    for ds in ("eth3d", "m360"):
        for m in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle"):
            o = res24["orient"][f"{ds}/{m}"]
            L.append(f"| {ds} | {m} | {o['OA']:.4f} | {o['FF']*100:.2f}% | {o['fix']*100:.1f}% | {o['set_exact']*100:.1f}% |")

    L.append("\n### N=24 Pose AUC@10 Across All 4 Model Families (ETH3D / Mip-NeRF 360)\n")
    L.append("| model | none | cls | cls+prior0 | z4_r1 | z4map (ours) | oracle | Δ_eth vs cls [CI] | Δ_eth vs cls+prior0 [CI] |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for m in ALL_MODELS:
        dc = res24["delta_vs_cls"][m]
        dp = res24["delta_vs_cp"][m]
        a = lambda meth: f"{res24['auc10'][f'{m}/eth3d/{meth}']:.3f} / {res24['auc10'][f'{m}/m360/{meth}']:.3f}"
        L.append(f"| {m} | {a('none')} | {a('cls')} | {a('cls+prior0')} | {a('z4_r1')} | {a('z4map')} | {a('oracle')} | {dc['delta']:+.3f} [{dc['lo']:+.3f},{dc['hi']:+.3f}] | {dp['delta']:+.3f} [{dp['lo']:+.3f},{dp['hi']:+.3f}] |")
    out_md.write_text("\n".join(L) + "\n")
    print(out_md.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-r2", type=Path, required=True)
    ap.add_argument("--out24", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    dev = os.environ.get("Z4_DEVICE", "cuda")
    run_da3_12(args.run_r2, dev)
    prep_large24(args.out24, dev)
    for m in ALL_MODELS:
        run_ff24(args.out24, m, dev)
    summarize(args.run_r2, args.out24, args.out_md, args.out_json)
    print("Z4_PAPER_DONE")


if __name__ == "__main__":
    main()
