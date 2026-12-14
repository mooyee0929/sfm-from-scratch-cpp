"""Evaluate Z4-Sync Round 2 (Joint-MAP z4map) + cls+prior0 + unseen synth50 OOD test."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import MODELS, decision, fmt, load_ff, load_sets, margin, mean, orient_summary, pose_auc, sel  # noqa: E402


def collect_r2(out: Path):
    sets = load_sets(out)
    rows_main, rows_ood = [], []
    for rec in sets:
        for model in MODELS:
            fwd = load_ff(out, model, rec["id"])
            if fwd is None:
                continue
            for cname, c in rec["conditions"].items():
                applied = dict(c["applied"])
                for v in ("tta", "tta_own"):
                    if f"{cname}/{v}" in fwd["tta"]:
                        applied[v] = fwd["tta"][f"{cname}/{v}"]
                target = rows_ood if cname == "synth50" else rows_main
                for m, a in applied.items():
                    row = {"model": model, "dataset": rec["dataset"], "set": rec["id"], "cond": cname, "method": m}
                    row.update(orient_summary_one(rec, cname, a))
                    row.update(pose_auc(rec, fwd, a))
                    target.append(row)
    return sets, rows_main, rows_ood


def orient_summary_one(rec, cname, applied):
    from scripts.evaluate import orientation_rows
    return orientation_rows(rec, cname, applied)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=Path("results/summary_r2.json"))
    ap.add_argument("--md", type=Path, default=Path("results/tables_r2.md"))
    args = ap.parse_args()

    sets, rows_main, rows_ood = collect_r2(args.out)

    # Remap z4map -> z4+cls for exact pre-registered Section 2 decision() function
    rows_for_dec = []
    for r in rows_main:
        rr = dict(r)
        if rr["method"] == "z4_r1":
            continue
        if rr["method"] == "z4map":
            rr["method"] = "z4+cls"
        elif rr["method"] == "z4+cls":
            continue
        rows_for_dec.append(rr)

    dec = decision(rows_for_dec)

    # Extra Round-2 check: z4map vs cls+prior0 on ETH3D (all 129) and Mip-NeRF 360 (all 42)
    vs_cp = {}
    for model in MODELS:
        eth = sel(rows_for_dec, dataset="eth3d", model=model)
        m360 = sel(rows_for_dec, dataset="m360", model=model)
        vs_cp[model] = {
            "eth3d": margin(eth, ["cls+prior0"]),
            "m360": margin(m360, ["cls+prior0"]),
        }

    # Orientation & AUC summary on synth50 (unseen OOD 6/12 rotated)
    ood_summary = {"orient": {}, "auc10": {}}
    if rows_ood:
        m0 = MODELS[0]
        for ds in ("eth3d", "m360"):
            for m in ("none", "oracle", "cls", "cls+prior0", "z4_r1", "z4map"):
                ood_summary["orient"][f"{ds}/{m}"] = orient_summary(sel(rows_ood, dataset=ds, model=m0, method=m))
        for model in MODELS:
            for ds in ("eth3d", "m360"):
                for m in ("none", "oracle", "cls", "cls+prior0", "z4_r1", "z4map"):
                    ood_summary["auc10"][f"{model}/{ds}/{m}"] = mean(sel(rows_ood, dataset=ds, model=model, method=m), "auc10")

    payload = {"decision_r2": dec, "vs_cls_prior0": vs_cp, "ood_synth50": ood_summary}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2))

    # Format concise tables
    lines = ["# Z4-Sync Round 2 (Joint-MAP) Results\n"]
    q = dec.get("quantities", {})
    lines.append(f"**Verdict:** `{dec.get('verdict')}`  ")
    lines.append(f"- `OA_synth`: {fmt(q.get('OA_z4cls_synth'), 4)}, `FF_eth3d`: {fmt(q.get('FF_z4cls', 0)*100, 2)}%, `recovery`: {fmt(q.get('recovery_z4cls_mean'), 3)}, `delta_mean`: {fmt(q.get('delta_mean'), 4)}, `pos_models`: {q.get('delta_ci_positive_models')}/3, `m360_delta`: {fmt(q.get('delta_m360_mean'), 4)}\n")
    lines.append("\n## Round 2 Pose AUC@10 vs baselines (`cls`, `cls+prior0`, `tta`, `oracle`)\n")
    lines.append("| model | none | cls | cls+prior0 | z4_r1 | z4map (ours) | oracle | Δ vs max(cls,tta) [CI] | Δ vs cls+prior0 [CI] |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for model in MODELS:
        r = sel(rows_main, dataset="eth3d", model=model)
        pm = dec["per_model"][model]
        dp = pm["delta_pool"]
        dcp = vs_cp[model]["eth3d"]
        lines.append(
            f"| {model} | {fmt(mean(sel(r, method='none'), 'auc10'))} | {fmt(mean(sel(r, method='cls'), 'auc10'))} | "
            f"{fmt(mean(sel(r, method='cls+prior0'), 'auc10'))} | {fmt(mean(sel(r, method='z4_r1'), 'auc10'))} | "
            f"{fmt(mean(sel(r, method='z4map'), 'auc10'))} | {fmt(mean(sel(r, method='oracle'), 'auc10'))} | "
            f"{dp['delta']:+.3f} [{dp['lo']:+.3f}, {dp['hi']:+.3f}] | {dcp['delta']:+.3f} [{dcp['lo']:+.3f}, {dcp['hi']:+.3f}] |"
        )
    if rows_ood:
        lines.append("\n## OOD Stress Test (`synth50`: 6/12 rotated)\n")
        lines.append("| dataset | method | OA | FF | fix | VGGT-1B AUC@10 | π³ AUC@10 | VGGT-Ω AUC@10 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for ds in ("eth3d", "m360"):
            for m in ("none", "cls", "cls+prior0", "z4_r1", "z4map", "oracle"):
                o = ood_summary["orient"][f"{ds}/{m}"]
                a1 = ood_summary["auc10"][f"vggt1b/{ds}/{m}"]
                a2 = ood_summary["auc10"][f"pi3/{ds}/{m}"]
                a3 = ood_summary["auc10"][f"vggtomega/{ds}/{m}"]
                lines.append(f"| {ds} | {m} | {o['OA']:.4f} | {o['FF']*100:.2f}% | {o['fix']*100:.1f}% | {a1:.3f} | {a2:.3f} | {a3:.3f} |")
    args.md.write_text("\n".join(lines) + "\n")
    print(args.md.read_text())


if __name__ == "__main__":
    main()
