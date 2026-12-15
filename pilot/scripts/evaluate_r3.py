"""Score Round 3 (PILOT.md section 7): all baselines on ETH3D / Mip-NeRF 360 / Tanks and Temples and the
pre-registered T&T decision (7.4).

  python scripts/evaluate_r3.py --out RUN3 [--json results/summary_r3.json] [--md results/tables_r3.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import load_sets, mean, orient_summary, orientation_rows, pose_auc, sel  # noqa: E402

MODELS = ["vggt1b", "pi3", "vggtomega", "da3large"]
BASELINES = ["cls", "effv2", "cls+prior0", "effv2+prior0", "cls10", "imc_mst", "ffroll", "g3t", "tta"]
SHOW = ["none", "cls", "effv2", "cls+prior0", "effv2+prior0", "cls10", "imc_mst", "mst+cls", "ffroll", "g3t",
        "tta", "z4_r1", "z4map[effv2]", "z4map", "oracle"]
DATASETS = ["tnt", "eth3d", "m360"]


def load_ff(out: Path, model: str, sid: str):
    f = out / "ff" / model / f"{sid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    turns = [tuple(int(x) for x in row) for row in z["turns"]]
    return {"index": {t: i for i, t in enumerate(turns)}, "R": z["R"], "t": z["t"],
            "tta": json.loads(str(z["tta"])), "extra": json.loads(str(z["extra"]))}


def collect(out: Path):
    rows = []
    for rec in load_sets(out):
        for model in MODELS:
            fwd = load_ff(out, model, rec["id"])
            if fwd is None:
                continue
            for cname, c in rec["conditions"].items():
                applied = dict(c["applied"])
                for v in ("tta", "tta_own"):
                    if f"{cname}/{v}" in fwd["tta"]:
                        applied[v] = fwd["tta"][f"{cname}/{v}"]
                applied["ffroll"] = fwd["extra"][f"{cname}/ffroll"]
                for m, a in applied.items():
                    if m in ("z4", "z4+cls"):  # Round-1 names; z4_r1 is the same solution
                        continue
                    row = {"model": model, "dataset": rec["dataset"], "set": rec["id"], "cond": cname, "method": m}
                    row.update(orientation_rows(rec, cname, a))
                    row.update(pose_auc(rec, fwd, a))
                    rows.append(row)
    return rows


def keyed(rows, method, metric):
    return {(r["set"], r["cond"]): r[metric] for r in rows if r["method"] == method}


def delta_vs_best(rows, bases, metric="auc10", n_boot=10000, seed=0):
    """z4map minus the best base (by mean on these rows), paired bootstrap over set-conditions."""
    vals = {m: keyed(rows, m, metric) for m in ["z4map"] + bases}
    bases = [m for m in bases if vals[m]]
    keys = sorted(set(vals["z4map"]).intersection(*[set(vals[m]) for m in bases]))
    if not keys:
        return None
    arr = {m: np.array([vals[m][k] for k in keys]) for m in ["z4map"] + bases}
    best = max(bases, key=lambda m: arr[m].mean())
    d = arr["z4map"] - arr[best]
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"best": best, "best_mean": float(arr[best].mean()), "z4map": float(arr["z4map"].mean()),
            "oracle": float(np.mean([r[metric] for r in rows if r["method"] == "oracle"
                                     and (r["set"], r["cond"]) in set(keys)])),
            "delta": float(d.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "n": len(keys)}


def decision(rows):
    tnt = sel(rows, dataset="tnt")
    pm = {m: delta_vs_best(sel(tnt, model=m), BASELINES) for m in MODELS}
    pm = {m: v for m, v in pm.items() if v}
    if len(pm) < len(MODELS):
        return {"verdict": "INCOMPLETE", "per_model": pm}
    ff = orient_summary(sel(tnt, method="z4map", model=MODELS[0]))["FF"]
    dm = float(np.mean([v["delta"] for v in pm.values()]))
    pos = sum(v["lo"] > 0 for v in pm.values())
    neg = sum(v["hi"] < 0 for v in pm.values())
    no_headroom = all(v["best_mean"] >= v["oracle"] - 0.01 for v in pm.values())
    if dm < 0 or neg >= 2:
        verdict = "KILL"
    elif no_headroom:
        verdict = "INCONCLUSIVE (no headroom)"
    elif dm >= 0.01 and pos >= 2 and neg == 0 and ff <= 0.01:
        verdict = "GO"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "per_model": pm, "delta_mean": dm, "ci_positive_models": pos,
            "ci_negative_models": neg, "FF_z4map_tnt": ff, "no_headroom": no_headroom}


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=Path("results/summary_r3.json"))
    ap.add_argument("--md", type=Path, default=Path("results/tables_r3.md"))
    args = ap.parse_args()
    rows = collect(args.out)
    dec = decision(rows)
    # dev: TTA exists only for some conditions and 3 models there, so it is left out of the dev comparison
    dev_bases = [b for b in BASELINES if b != "tta"]
    dev = {ds: {m: delta_vs_best(sel(rows, dataset=ds, model=m), dev_bases) for m in MODELS} for ds in ("eth3d", "m360")}

    L = ["# Z4-Sync Round 3: prior-work baselines and held-out Tanks and Temples\n",
         f"**Pre-registered T&T verdict: {dec['verdict']}**\n"]
    if "delta_mean" in dec:
        L.append(f"- mean Δ AUC@10 vs best baseline: {dec['delta_mean']:+.4f}; CI > 0 on {dec['ci_positive_models']}/4 "
                 f"models, CI < 0 on {dec['ci_negative_models']}/4; FF(z4map) on T&T {dec['FF_z4map_tnt'] * 100:.2f}%; "
                 f"no-headroom {dec['no_headroom']}\n")
    L.append("| model | best baseline (T&T) | baseline | z4map | oracle | Δ [95% CI] |")
    L.append("|---|---|---:|---:|---:|---|")
    for m, v in dec["per_model"].items():
        L.append(f"| {m} | {v['best']} | {v['best_mean']:.3f} | {v['z4map']:.3f} | {v['oracle']:.3f} | "
                 f"{v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] |")
    for ds in ("eth3d", "m360"):
        L.append(f"\n**{ds} (development, not decisive), Δ vs best non-TTA baseline:** " + "; ".join(
            f"{m} {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] vs {v['best']}" for m, v in dev[ds].items() if v))

    for metric in ("auc10", "auc30"):
        for ds in DATASETS:
            L.append(f"\n## {ds}: pose {metric.upper()} (all conditions pooled)\n")
            L.append("| method | " + " | ".join(MODELS) + " |")
            L.append("|---|" + "---:|" * len(MODELS))
            for meth in SHOW:
                vals = [mean(sel(rows, dataset=ds, model=m, method=meth), metric) for m in MODELS]
                if all(not np.isfinite(v) for v in vals):
                    continue
                L.append(f"| {meth} | " + " | ".join(fmt(v) for v in vals) + " |")

    L.append("\n## Orientation (OA / FF / rotated photos fixed / exact sets), model-independent methods use "
             f"{MODELS[0]}'s rows; ffroll and tta per model\n")
    L.append("| dataset | method | OA | FF | fix | set exact |")
    L.append("|---|---|---:|---:|---:|---:|")
    orient = {}
    for ds in DATASETS:
        for meth in SHOW:
            for m in (MODELS if meth in ("ffroll", "tta") else MODELS[:1]):
                r = sel(rows, dataset=ds, model=m, method=meth)
                if not r:
                    continue
                o = orient_summary(r)
                name = f"{meth}@{m}" if meth in ("ffroll", "tta") else meth
                orient[f"{ds}/{name}"] = o
                L.append(f"| {ds} | {name} | {o['OA']:.4f} | {o['FF'] * 100:.2f}% | {o['fix'] * 100:.1f}% | "
                         f"{o['set_exact'] * 100:.1f}% |")

    L.append("\n## T&T AUC@10 by condition\n")
    conds = ["clean", "synth0", "synth1", "synth50"]
    L.append("| model | method | " + " | ".join(conds) + " |")
    L.append("|---|---|" + "---:|" * len(conds))
    for m in MODELS:
        for meth in ("none", "cls+prior0", "effv2+prior0", "imc_mst", "ffroll", "g3t", "tta", "z4map", "oracle"):
            vals = [mean(sel(rows, dataset="tnt", model=m, method=meth, cond=c), "auc10") for c in conds]
            L.append(f"| {m} | {meth} | " + " | ".join(fmt(v) for v in vals) + " |")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"decision": dec, "dev": dev, "orientation": orient}, indent=2))
    args.md.write_text("\n".join(L) + "\n")
    print(args.md.read_text())


if __name__ == "__main__":
    main()
