"""PILOT.md section 9: is VGGT-Omega's own roll (ffroll) still exact on DTU (table-top objects, weak gravity cues)?

  python scripts/eval_dtu_roll.py --out RUN_DTU -> results/dtu_roll.md + results/dtu_roll.json (pre-registered verdict)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import mean, orient_summary, sel  # noqa: E402
from scripts.evaluate_r3 import collect  # noqa: E402

METHODS = ["none", "cls", "effv2", "cls+prior0", "effv2+prior0", "cls10", "imc_mst", "mst+cls", "ffroll", "z4_r1",
           "z4map", "oracle"]
CONDS = ["clean", "synth0", "synth1", "synth50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="vggtomega")
    args = ap.parse_args()
    rows = [r for r in collect(args.out) if r["dataset"] == "dtu" and r["model"] == args.model]
    L = [f"# DTU roll check (PILOT.md section 9), model {args.model}, {len({r['set'] for r in rows})} sets\n",
         "| method | orientation acc. | false flips | rotated photos fixed | sets exact | AUC@10 | " + " | ".join(f"AUC@10 {c}" for c in CONDS) + " |",
         "|---|---:|---:|---:|---:|---:|" + "---:|" * len(CONDS)]
    res = {}
    for m in METHODS:
        r = sel(rows, method=m)
        if not r:
            continue
        o = orient_summary(r)
        o["auc10"] = mean(r, "auc10")
        o["auc10_by_cond"] = {c: mean(sel(r, cond=c), "auc10") for c in CONDS}
        res[m] = o
        L.append(f"| {m} | {o['OA']:.4f} | {o['FF'] * 100:.2f}% | {o['fix'] * 100:.1f}% | {o['set_exact'] * 100:.1f}% | "
                 f"{o['auc10']:.3f} | " + " | ".join(f"{o['auc10_by_cond'][c]:.3f}" for c in CONDS) + " |")
    v = "INCOMPLETE"
    if "ffroll" in res and "z4map" in res:
        ff, z4 = res["ffroll"]["OA"], res["z4map"]["OA"]
        if ff >= 0.99:
            v = "STOP (VGGT-Omega's own roll is still exact)"
        elif ff < 0.97 and z4 >= ff + 0.02:
            v = "ROUND-4 CANDIDATE (own roll fails, z4map does better)"
        else:
            v = "LEAN-STOP (own roll imperfect but z4map not clearly better)"
        L.append(f"\nffroll OA {ff:.4f}, z4map OA {z4:.4f}")
    L.append(f"\n**Pre-registered verdict: {v}**")
    Path("results").mkdir(exist_ok=True)
    Path("results/dtu_roll.md").write_text("\n".join(L) + "\n")
    Path("results/dtu_roll.json").write_text(json.dumps({"verdict": v, "methods": res}, indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
