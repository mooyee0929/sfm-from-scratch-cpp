"""Aggregate the IGPS pilot runs, apply the pre-registered decision rule (PILOT.md),
write results/igps/summary.json + summary.md and the curve figure.

  python scripts/igps/analyze.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "igps" / "runs"
PREP = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/igps_pilot")
FRACS = ["0.05", "0.1", "0.15", "0.2", "0.3", "0.5"]
SEL = ["RET", "FFO", "IGPS", "ORACLE"]
SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
          "playground", "relief", "relief_2", "terrace", "terrains"]
COLORS = {"RET": "#257de0", "FFO": "#f47230", "IGPS": "#00b894", "ORACLE": "#f2a600"}  # palette slots 1-4
STYLE = {"RET": ("o", "-"), "FFO": ("s", "-"), "IGPS": ("D", "-"), "ORACLE": ("^", "--")}
LABEL = {"RET": "retrieval top-k", "FFO": "FF overlap only", "IGPS": "IGPS (closed loop)",
         "ORACLE": "oracle information (upper bound)"}


def load():
    return {s: json.loads((RUNS / f"{s}.json").read_text()) for s in SCENES if (RUNS / f"{s}.json").exists()}


def _retrieval_seconds(scene: str) -> float:
    p = PREP / scene / "retrieval.json"
    return json.loads(p.read_text())["coarse_match_seconds"] if p.exists() else 0.0


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def main() -> None:
    R = load()
    missing = [s for s in SCENES if s not in R]
    scenes = [s for s in SCENES if s in R]
    get = lambda s, key, m="auc5": R[s].get(key, {}).get(m)  # noqa: E731
    A = {"EXH": mean([get(s, "EXH@1.0") for s in scenes])}
    tab = {}
    for sel in SEL:
        for f in FRACS:
            vals = [get(s, f"{sel}@{f}") for s in scenes]
            if any(v is None for v in vals):
                continue
            tab[(sel, f)] = {m: mean([get(s, f"{sel}@{f}", m) for s in scenes]) for m in ("auc1", "auc3", "auc5", "auc10")}
            tab[(sel, f)]["auc5_wo_meadow"] = mean([get(s, f"{sel}@{f}") for s in scenes if s != "meadow"])
            tab[(sel, f)]["registered"] = sum(R[s][f"{sel}@{f}"]["num_registered"] for s in scenes)
    exh = {m: mean([get(s, "EXH@1.0", m) for s in scenes]) for m in ("auc1", "auc3", "auc5", "auc10")}
    exh["auc5_wo_meadow"] = mean([get(s, "EXH@1.0") for s in scenes if s != "meadow"])
    exh["registered"] = sum(R[s]["EXH@1.0"]["num_registered"] for s in scenes)
    P = sum(R[s]["meta"]["P"] for s in scenes)
    pairs = {f: sum(R[s]["meta"]["budgets"][f if f in R[s]["meta"]["budgets"] else str(float(f))] for s in scenes)
             for f in FRACS}

    a = lambda sel, f: tab.get((sel, f), {}).get("auc5", float("nan"))  # noqa: E731
    BL = {f: max(a("RET", f), a("FFO", f)) for f in FRACS}
    rho = [R[s]["IGPS_rounds"][0]["spearman_gain"] for s in scenes if R[s].get("IGPS_rounds")]
    rho_inl = [R[s]["IGPS_rounds"][0]["spearman_inliers"] for s in scenes if R[s].get("IGPS_rounds")]
    rho_ov = [R[s]["IGPS_rounds"][0]["spearman_overlap_vs_oracle_gain"] for s in scenes if R[s].get("IGPS_rounds")]
    rho_med = statistics.median(rho) if rho else float("nan")

    def wins(f):
        n = 0
        for s in scenes:
            bl = max(get(s, f"RET@{f}"), get(s, f"FFO@{f}"))
            n += get(s, f"IGPS@{f}") >= bl
        return n

    d = {}
    d["K1"] = a("RET", "0.2") >= A["EXH"] - 0.005
    d["K1p"] = all(a("ORACLE", f) - a("RET", f) < 0.01 for f in ("0.1", "0.2"))
    d["K2"] = all(a("IGPS", f) - BL[f] < 0.005 for f in ("0.1", "0.2"))
    d["K3"] = rho_med < 0.3 and all(a("IGPS", f) - BL[f] < 0.01 for f in ("0.1", "0.2"))
    kill = d["K1"] or d["K1p"] or d["K2"] or d["K3"]
    go_f = [f for f in ("0.1", "0.2") if a("IGPS", f) - BL[f] >= 0.01 and wins(f) >= 8]
    d["G_margin_and_wins_at"] = go_f
    d["G_headline"] = a("IGPS", "0.2") >= A["EXH"] - 0.005
    d["G_rho"] = rho_med >= 0.5
    go = (not kill) and bool(go_f) and d["G_headline"] and d["G_rho"]
    verdict = "KILL" if kill else ("GO" if go else "INCONCLUSIVE")
    if missing:
        verdict += f" (incomplete: missing {missing})"

    # wall-clock accounting (secondary)
    wc = {}
    for sel in ("RET", "FFO", "IGPS", "ORACLE"):
        for f in ("0.1", "0.2"):
            match = sum(R[s]["meta"]["match_seconds_per_pair"] * R[s][f"{sel}@{f}"]["num_pairs"] for s in scenes
                        if f"{sel}@{f}" in R[s])
            mapper = 0.0
            sel_s = 0.0
            for s in scenes:
                if sel in ("IGPS", "ORACLE"):
                    B = R[s][f"{sel}@{f}"]["num_pairs"] if f"{sel}@{f}" in R[s] else 0
                    for r in R[s].get(f"{sel}_rounds", []):
                        if r["num_pairs"] < B:
                            mapper += r["mapper_seconds"]
                            sel_s += r["select_seconds"]
                    mapper += R[s][f"{sel}@{f}"]["mapper_seconds"] if f"{sel}@{f}" in R[s] else 0
                else:
                    mapper += R[s][f"{sel}@{f}"]["mapper_seconds"] if f"{sel}@{f}" in R[s] else 0
            # one-off scoring cost of the open-loop score each selector starts from (π³ inference
            # itself is not counted: the hybrid mapper needs the π³ poses anyway)
            if sel == "RET":
                sel_s += sum(_retrieval_seconds(s) for s in scenes)
            else:
                sel_s += sum(R[s]["meta"].get("ff_overlap_seconds", 0.0) for s in scenes)
            wc[f"{sel}@{f}"] = {"matching_s": match, "mapper_s": mapper, "selection_s": sel_s,
                                "total_s": match + mapper + sel_s}
    wc["EXH"] = {"matching_s": sum(R[s]["meta"]["match_seconds_per_pair"] * R[s]["meta"]["P"] for s in scenes),
                 "mapper_s": sum(R[s]["EXH@1.0"]["mapper_seconds"] for s in scenes), "selection_s": 0.0}
    wc["EXH"]["total_s"] = wc["EXH"]["matching_s"] + wc["EXH"]["mapper_s"]

    summary = {"verdict": verdict, "decision": d, "A_EXH": A["EXH"], "exh": exh, "BL": BL,
               "table": {f"{k[0]}@{k[1]}": v for k, v in tab.items()}, "pairs": pairs, "P": P,
               "wins": {f: wins(f) for f in FRACS if ("IGPS", f) in tab},
               "spearman_gain": dict(zip(scenes, rho)), "spearman_gain_median": rho_med,
               "spearman_inliers_median": statistics.median(rho_inl) if rho_inl else None,
               "spearman_overlap_vs_oracle_gain_median": statistics.median(rho_ov) if rho_ov else None,
               "flagged_round0": {s: R[s]["IGPS_rounds"][0]["flagged"] for s in scenes if R[s].get("IGPS_rounds")},
               "wallclock": wc}
    out = ROOT / "results" / "igps"
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # markdown tables
    L = ["| selector | " + " | ".join(f"{float(f):.0%} ({pairs[f]})" for f in FRACS) + f" | 100% ({P}) |",
         "|---|" + "---:|" * (len(FRACS) + 1)]
    for sel in SEL:
        L.append(f"| {sel} | " + " | ".join(f"{a(sel, f):.3f}" for f in FRACS) + " | |")
    L.append("| EXH | " + " | " * len(FRACS) + f"{A['EXH']:.3f} |")
    L += ["", "Per scene AUC@5 at 10% / 20% of pairs (RET, FFO, IGPS, ORACLE; EXH):", "",
          "| scene | N | RET | FFO | IGPS | ORACLE | EXH |", "|---|---:|---|---|---|---|---:|"]
    for s in scenes:
        cell = lambda sel: "/".join(f"{get(s, f'{sel}@{f}'):.3f}" if get(s, f"{sel}@{f}") is not None else "–"  # noqa: E731
                                    for f in ("0.1", "0.2"))
        L.append(f"| {s} | {R[s]['meta']['N']} | {cell('RET')} | {cell('FFO')} | {cell('IGPS')} | {cell('ORACLE')} "
                 f"| {get(s, 'EXH@1.0'):.3f} |")
    L += ["", "Wall-clock, summed over scenes (s): matching (cached per-pair rate x pairs), mapper runs "
          "(all rounds up to the budget for the closed loops), selection (scoring + closed-loop selection):", "",
          "| selector@f | matching | mapper | selection | total |", "|---|---:|---:|---:|---:|"]
    for k, v in wc.items():
        L.append(f"| {k} | {v['matching_s']:.0f} | {v['mapper_s']:.0f} | {v['selection_s']:.0f} | {v['total_s']:.0f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({k: summary[k] for k in ("verdict", "decision", "A_EXH", "BL", "wins", "spearman_gain_median",
                                               "spearman_inliers_median", "spearman_overlap_vs_oracle_gain_median")},
                     indent=1))
    plot(tab, A, exh, pairs, P, out / "igps_curve.png")


def plot(tab, A, exh, pairs, P, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m, title in ((axes[0], "auc5", "mean AUC@5° (13 ETH3D scenes)"),
                         (axes[1], "auc1", "mean AUC@1° (13 ETH3D scenes)")):
        x_all = []
        for sel in SEL:
            fs = [f for f in FRACS if (sel, f) in tab]
            if not fs:
                continue
            x = [pairs[f] / P for f in fs]
            y = [tab[(sel, f)][m] for f in fs]
            x_all += x
            mk, ls = STYLE[sel]
            ax.plot(x, y, ls, marker=mk, color=COLORS[sel], lw=2, ms=8, mec="white", mew=1.5,
                    label=LABEL[sel], zorder=3)
        ax.axhline(exh[m], color="#666666", lw=1.2, ls=":", zorder=2)
        ax.plot([1.0], [exh[m]], marker="*", ms=12, color="#191919", ls="none", label="exhaustive (all pairs)")
        ax.annotate(f"exhaustive {exh[m]:.3f}", (0.045, exh[m]), xytext=(0, 4), textcoords="offset points",
                    fontsize=9, color="#666666")
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(["5%", "10%", "20%", "50%", "100%"])
        ax.set_xlabel("matched pairs, share of all pairs (summed over scenes)")
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
