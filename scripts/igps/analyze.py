"""Aggregate the IGPS pilot runs, apply the pre-registered decision rule (PILOT.md),
write results/igps/summary.json + summary.md and the curve figure.

  python scripts/igps/analyze.py
"""

from __future__ import annotations

import json
import math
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


# ============================================================================ round 2

R2_ARMS = ["IGPS2", "IGPS2B", "IGPS2W", "IGPS2R", "ORACLE2"]
SEEDS = (1, 2)
ORDER = {"KILL": 0, "INCONCLUSIVE": 1, "GO": 2}


def _decide(a, wins, rho_med, A_exh, a_igps_r1_20, wall_ok):
    """Round-2 rule (PILOT.md, Amendment B). a(sel, f) -> mean AUC@5; wins(f) -> scene wins."""
    BL = {f: max(a("RET", f), a("FFO", f)) for f in ("0.1", "0.2")}
    d = {"BL": BL}
    d["K1"] = a("RET", "0.2") >= A_exh - 0.005
    d["K1p"] = all(a("ORACLE2", f) - a("RET", f) < 0.01 for f in ("0.1", "0.2"))
    d["K2"] = all(a("IGPS2", f) - BL[f] < 0.005 for f in ("0.1", "0.2"))
    d["K3"] = rho_med < 0.3 and all(a("IGPS2", f) - BL[f] < 0.01 for f in ("0.1", "0.2"))
    d["K4_gain_over_r1"] = a("IGPS2", "0.2") - a_igps_r1_20
    d["K4"] = d["K4_gain_over_r1"] < 0.02
    kill = d["K1"] or d["K1p"] or d["K2"] or d["K3"] or d["K4"]
    d["G_margin_and_wins_at"] = [f for f in ("0.1", "0.2") if a("IGPS2", f) - BL[f] >= 0.01 and wins(f) >= 8]
    d["G_headline"] = a("IGPS2", "0.2") >= A_exh - 0.005
    d["G_rho"] = rho_med >= 0.5
    d["G_wallclock"] = wall_ok
    acc = (not kill) and bool(d["G_margin_and_wins_at"]) and d["G_headline"] and d["G_rho"]
    d["verdict"] = "KILL" if kill else ("GO" if acc and wall_ok else "INCONCLUSIVE")
    return d


def _wallclock(R, scenes, sel, f, exh_key="EXH2@1.0"):
    match = mapper = sel_s = 0.0
    for s in scenes:
        e = R[s].get(f"{sel}@{f}")
        if e is None:
            continue
        match += R[s]["meta"]["match_seconds_per_pair"] * e["num_pairs"]
        if f"{sel}_rounds" in R[s]:
            for r in R[s][f"{sel}_rounds"]:
                if r["num_pairs"] < e["num_pairs"]:
                    mapper += r["mapper_seconds"]
                    sel_s += r["select_seconds"]
        mapper += e["mapper_seconds"]
        if sel.startswith("RET"):
            sel_s += _retrieval_seconds(s)
        else:
            sel_s += R[s]["meta"].get("ff_overlap_seconds", 0.0)
        if sel.startswith("IGPS2R"):
            # coarse retrieval cost of the cross-component pairs whose score was looked up (all rounds)
            sel_s += _retrieval_seconds(s) / R[s]["meta"]["P"] * R[s].get(f"{sel}_scored_pairs", 0)
    return {"matching_s": match, "mapper_s": mapper, "selection_s": sel_s, "total_s": match + mapper + sel_s}


def main_r2() -> None:
    R = load()
    scenes = [s for s in SCENES if s in R]
    missing = [s for s in SCENES if s not in R or "IGPS2@0.2" not in R[s] or "ORACLE2@0.2" not in R[s]]
    get = lambda s, key, m="auc5": R[s].get(key, {}).get(m)  # noqa: E731
    r1 = json.loads((ROOT / "results" / "igps" / "summary.json").read_text())
    A_exh = r1["A_EXH"]
    a_r1_20 = r1["table"]["IGPS@0.2"]["auc5"]

    def a0(sel, f):
        v = [get(s, f"{sel}@{f}") for s in scenes]
        return mean(v) if all(x is not None for x in v) else float("nan")

    def wins_of(A_scene):
        return lambda f: sum(A_scene("IGPS2", s, f) >= max(A_scene("RET", s, f), A_scene("FFO", s, f)) for s in scenes)

    def seed_vals(sel, s, f):
        keys = [f"{sel}@{f}"] + [f"{sel}_s{k}@{f}" for k in SEEDS]
        if sel == "EXH":
            keys = ["EXH@1.0"] + [f"EXH_s{k}@1.0" for k in SEEDS]
        return [get(s, k) for k in keys if get(s, k) is not None]

    A0_scene = lambda sel, s, f: get(s, f"{sel}@{f}")  # noqa: E731
    Am_scene = lambda sel, s, f: mean(seed_vals(sel, s, f))  # noqa: E731
    rho = [R[s]["IGPS2_rounds"][0]["spearman_gain"] for s in scenes if R[s].get("IGPS2_rounds")]
    rho_med = statistics.median(rho) if rho else float("nan")

    wc = {}
    for sel in ("RET", "FFO", "IGPS", "ORACLE") + tuple(R2_ARMS):
        for f in ("0.1", "0.2"):
            wc[f"{sel}@{f}"] = _wallclock(R, scenes, sel, f)
    exh_map = sum(R[s].get("EXH2@1.0", R[s]["EXH@1.0"])["mapper_seconds"] for s in scenes)
    exh_match = sum(R[s]["meta"]["match_seconds_per_pair"] * R[s]["meta"]["P"] for s in scenes)
    wc["EXH (re-timed, EXH2)"] = {"matching_s": exh_match, "mapper_s": exh_map, "selection_s": 0.0,
                                  "total_s": exh_match + exh_map}
    wc["EXH (round 1)"] = r1["wallclock"]["EXH"]
    wall_ok = wc["IGPS2@0.2"]["total_s"] < wc["EXH (re-timed, EXH2)"]["total_s"]

    d0 = _decide(a0, wins_of(A0_scene), rho_med, A_exh, a_r1_20, wall_ok)
    d0["wins"] = {f: wins_of(A0_scene)(f) for f in ("0.1", "0.2")}
    have_seeds = all(f"IGPS2_s{k}@0.2" in R[s] and f"ORACLE2_s{k}@0.2" in R[s] and f"RET_s{k}@0.2" in R[s]
                     for s in scenes for k in SEEDS)
    if have_seeds:
        am = lambda sel, f: mean([Am_scene(sel, s, f) for s in scenes])  # noqa: E731
        A_exh_m = mean([Am_scene("EXH", s, "1.0") for s in scenes])
        dm = _decide(am, wins_of(Am_scene), rho_med, A_exh_m, a_r1_20, wall_ok)
        dm["wins"] = {f: wins_of(Am_scene)(f) for f in ("0.1", "0.2")}
        dm["A_EXH"] = A_exh_m
        verdict = min(d0["verdict"], dm["verdict"], key=ORDER.get)
    else:
        dm, verdict = None, d0["verdict"] + " (seed repeats missing)"
    if missing:
        verdict += f" (incomplete: {missing})"

    # tables
    sels = ["RET", "FFO", "IGPS", "ORACLE"] + R2_ARMS
    tab = {sel: {f: a0(sel, f) for f in FRACS} for sel in sels}
    sd = {}
    for sel in ("IGPS2", "ORACLE2", "RET", "FFO"):
        for f in ("0.1", "0.2"):
            v = [np.std(seed_vals(sel, s, f)) for s in scenes if len(seed_vals(sel, s, f)) == 3]
            means = []
            for k in (0,) + SEEDS:
                key = f"{sel}@{f}" if k == 0 else f"{sel}_s{k}@{f}"
                vv = [get(s, key) for s in scenes]
                if all(x is not None for x in vv):
                    means.append(mean(vv))
            sd[f"{sel}@{f}"] = {"per_scene_sd_mean": mean(v) if v else None,
                                "per_scene_sd_max": float(max(v)) if v else None,
                                "seed_means": means}
    # mapper mode (cold / warm / reanchor) of every mapper run up to and including the 20% budget
    modes = {}
    for sel in R2_ARMS:
        c = {}
        for s in scenes:
            B = R[s].get(f"{sel}@0.2", {}).get("num_pairs", 0)
            for r in R[s].get(f"{sel}_rounds", []):
                if r["num_pairs"] <= B:
                    c[r["mode"]] = c.get(r["mode"], 0) + 1
        modes[sel] = c

    summary = {"verdict": verdict, "decision_seed0": d0, "decision_seed_mean": dm, "A_EXH": A_exh,
               "A_IGPS_r1_20": a_r1_20, "table": tab, "seed_spread": sd, "spearman_gain_median": rho_med,
               "spearman_gain": dict(zip(scenes, rho)), "wallclock": wc, "round_modes_up_to_20pct": modes}
    out = ROOT / "results" / "igps"
    (out / "summary_r2.json").write_text(json.dumps(summary, indent=1))

    pairs = {f: sum(R[s]["meta"]["budgets"][f] for s in scenes) for f in FRACS}
    P = sum(R[s]["meta"]["P"] for s in scenes)
    L = ["| selector | " + " | ".join(f"{float(f):.0%} ({pairs[f]})" for f in FRACS) + f" | 100% ({P}) |",
         "|---|" + "---:|" * (len(FRACS) + 1)]
    name = {"IGPS": "IGPS (round 1)", "ORACLE": "ORACLE (round 1)"}
    for sel in sels:
        L.append(f"| {name.get(sel, sel)} | " + " | ".join(f"{tab[sel][f]:.3f}" for f in FRACS) + " | |")
    L.append("| EXH | " + " | " * len(FRACS) + f"{A_exh:.3f} |")
    L += ["", "Per scene AUC@5 at 10% / 20% (IGPS2 seed sd over 3 seeds at 20% in brackets):", "",
          "| scene | RET | FFO | IGPS r1 | IGPS2 | IGPS2B | IGPS2W | ORACLE r1 | ORACLE2 | EXH |",
          "|---|---|---|---|---|---|---|---|---|---:|"]
    for s in scenes:
        def cell(sel):
            return "/".join(f"{get(s, f'{sel}@{f}'):.3f}" if get(s, f"{sel}@{f}") is not None else "–"
                            for f in ("0.1", "0.2"))
        sv = seed_vals("IGPS2", s, "0.2")
        sdtxt = f" [{np.std(sv):.3f}]" if len(sv) == 3 else ""
        L.append(f"| {s} | {cell('RET')} | {cell('FFO')} | {cell('IGPS')} | {cell('IGPS2')}{sdtxt} | {cell('IGPS2B')} "
                 f"| {cell('IGPS2W')} | {cell('ORACLE')} | {cell('ORACLE2')} | {get(s, 'EXH@1.0'):.3f} |")
    L += ["", "Wall-clock summed over scenes (s):", "", "| selector@f | matching | mapper | selection | total |",
          "|---|---:|---:|---:|---:|"]
    for k, v in wc.items():
        L.append(f"| {k} | {v['matching_s']:.0f} | {v['mapper_s']:.0f} | {v['selection_s']:.0f} | {v['total_s']:.0f} |")
    (out / "summary_r2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({"verdict": verdict, "seed0": d0, "seed_mean": dm, "rho": rho_med, "seed_spread": sd,
                      "modes": modes}, indent=1, default=str))
    plot_r2(tab, A_exh, pairs, P, out / "igps_curve_r2.png")


def plot_r2(tab, A_exh, pairs, P, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    col = {"RET": "#257de0", "FFO": "#f47230", "IGPS": "#00b894", "ORACLE": "#f2a600", "IGPS2": "#ee7fac",
           "ORACLE2": "#008a17", "IGPS2B": "#6a4ce2", "IGPS2W": "#ec4647"}
    lab = {"RET": "retrieval top-k", "FFO": "FF overlap only", "IGPS": "IGPS round 1",
           "ORACLE": "oracle round 1", "IGPS2": "IGPS2 (a)+(b), round 2", "ORACLE2": "oracle round 2",
           "IGPS2B": "IGPS2B: (a) bridging only", "IGPS2W": "IGPS2W: (b) warm start only"}
    mk = {"RET": "o", "FFO": "s", "IGPS": "D", "ORACLE": "^", "IGPS2": "P", "ORACLE2": "v", "IGPS2B": "X",
          "IGPS2W": "h"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    panels = ((axes[0], ["RET", "FFO", "IGPS", "IGPS2", "ORACLE", "ORACLE2"], "round 1 vs round 2"),
              (axes[1], ["IGPS", "IGPS2B", "IGPS2W", "IGPS2"], "ablation of the two changes"))
    for ax, sels, title in panels:
        for sel in sels:
            fs = [f for f in FRACS if not math.isnan(tab[sel][f])]
            if not fs:
                continue
            ls = "--" if sel in ("ORACLE", "ORACLE2") else "-"
            ax.plot([pairs[f] / P for f in fs], [tab[sel][f] for f in fs], ls, marker=mk[sel], color=col[sel],
                    lw=2, ms=8, mec="white", mew=1.5, label=lab[sel], zorder=3)
        ax.axhline(A_exh, color="#666666", lw=1.2, ls=":", zorder=2)
        ax.annotate(f"exhaustive {A_exh:.3f}", (0.045, A_exh), xytext=(0, 4), textcoords="offset points",
                    fontsize=9, color="#666666")
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5])
        ax.set_xticklabels(["5%", "10%", "20%", "50%"])
        ax.set_xlabel("matched pairs, share of all pairs (summed over scenes)")
        ax.set_title(f"mean AUC@5° over 13 ETH3D scenes: {title}", loc="left", fontsize=10.5, color="#191919")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    if "--round" in sys.argv and sys.argv[sys.argv.index("--round") + 1] == "2":
        main_r2()
    else:
        main()
