"""Figures and tables of the improvement study, from results/improve/*.json.

  python scripts/make_improve_figures.py      # assets/improve_*.png + results/improve/SUMMARY.md

Totals are sums over the 13 ETH3D high-res training scenes; accuracy is the
mean over scenes of the pairwise pose AUC (unregistered images count as
failures, as in scripts/eval_eth3d.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "improve"
ASSETS = ROOT / "assets"

# Reference palette (categorical slots in fixed order), text and grid inks:
# the same values as scripts/make_readme_figures.py.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OURS, COLMAP = SLOTS[0], SLOTS[1]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text())["scenes"]


def scenes() -> list[str]:
    return sorted(load("blas"))


def end_to_end(run: dict) -> float:
    """Wall time of one scene over the same stages for every pipeline. A mapper-only
    run that reused features gets the front-end time of the run that made them added
    (extraction + matching, plus the learned models' loading); a hybrid run also gets
    the π³ image loading + inference. The π³ model load (once per process, for all
    scenes) is added once in summary()."""
    t = run.get("wall_seconds", 0.0)
    fe = run.get("frontend") or {}
    if fe.get("reused_from"):
        t += ((fe.get("extract_seconds") or 0.0) + (fe.get("match_seconds") or 0.0)
              + (fe.get("model_load_seconds") or 0.0))
    init = run.get("init_stats") or {}
    t += init.get("load_seconds", 0.0) + init.get("inference_seconds", 0.0)
    return t


def pi3_seconds(runs: list[dict]) -> float:
    """π³ on the V100: image loading + inference per scene, model load once."""
    st = [r.get("init_stats") or {} for r in runs]
    if not any(st):
        return 0.0
    return (sum(s.get("load_seconds", 0.0) + s.get("inference_seconds", 0.0) for s in st)
            + max(s.get("model_load_seconds", 0.0) for s in st))


def summary(name: str) -> dict:
    d = load(name)
    ss = scenes()
    missing = [s for s in ss if s not in d]
    if missing:
        raise KeyError(f"{name}: missing scenes {missing}")
    ev = [d[s]["eval"] for s in ss]
    run = [d[s]["run"] for s in ss]
    out = {
        "auc5": float(np.mean([e["auc5"] for e in ev])),
        "auc10": float(np.mean([e["auc10"] for e in ev])),
        # meadow has 15 images: one image more or less registered moves the 13-scene mean by 0.01-0.02
        "auc5_no_meadow": float(np.mean([d[s]["eval"]["auc5"] for s in ss if s != "meadow"])),
        "registered": sum(e["num_registered"] for e in ev),
        "images": sum(e["num_gt_images"] for e in ev),
        "wall": sum(end_to_end(r) for r in run),
    }
    if name.startswith("hybrid") and not all(r.get("init_stats") for r in run):
        raise KeyError(f"{name}: π³ timing (init_stats) missing, so the total would be incomplete")
    out["pi3"] = pi3_seconds(run)
    st = [r.get("init_stats") or {} for r in run]
    out["wall"] += max((s.get("model_load_seconds", 0.0) for s in st), default=0.0)
    fe0 = [r.get("frontend") or {} for r in run]
    out["hardware"] = ("8 CPU threads + V100 (π³)" if out["pi3"] else
                       "8 CPU threads + V100 (features)" if any(f.get("gpu") for f in fe0) else
                       "8 CPU threads")
    if name == "colmap" or name.startswith("colmap_r"):
        out["extract"] = sum(r["extract_seconds"] for r in run)
        out["match"] = sum(r["match_seconds"] for r in run)
        out["mapper"] = sum(r["mapper_seconds"] for r in run)
    else:
        fe = [r.get("frontend") or {} for r in run]
        out["extract"] = sum(f.get("extract_seconds") or 0.0 for f in fe)
        out["match"] = sum(f.get("match_seconds") or 0.0 for f in fe)
        out["mapper"] = sum(r["seconds_mapper"] for r in run)
        for k in ("verify", "local_ba", "global_ba", "register", "triangulate", "filter", "init",
                  "tracks", "focal_search"):
            out[k] = sum(r.get(f"seconds_{k}", 0.0) for r in run)
    return out


def _style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def stage_chart(rows: list[tuple[str, str]], out: Path) -> None:
    """Stacked horizontal bars: where the time goes, summed over all scenes."""
    stages = [("extract", "feature extraction"), ("match", "matching"),
              ("verify", "geometric verification"), ("local_ba", "local BA"),
              ("global_ba", "global BA"), ("other", "rest (other mapper stages, I/O)")]
    colors = dict(zip([k for k, _ in stages], SLOTS))
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(rows) + 1.5), dpi=150)
    y = np.arange(len(rows))[::-1]
    for yi, (name, label) in zip(y, rows):
        s = summary(name)
        if name == "colmap":
            parts = {"extract": s["extract"], "match": s["match"]}
        else:
            parts = {k: s.get(k, 0.0) for k in ("extract", "match", "verify", "local_ba", "global_ba")}

        # The rest makes the bar end at the end-to-end wall time (mapper stages not shown,
        # process start-up, reading and writing files).
        parts["other"] = s["wall"] - sum(parts.values())
        left = 0.0
        for k, _ in stages:
            v = parts.get(k, 0.0)
            if v <= 0:
                continue
            ax.barh(yi, v, left=left, height=0.56, color=colors[k], edgecolor="white", linewidth=2)
            left += v
        ax.text(left + 15, yi, f"{left / 60:.1f} min", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [label for _, label in rows])
    ax.set_xlabel("seconds, summed over 13 ETH3D scenes (8 CPU threads)")
    ax.set_title("Where the time goes", loc="left", fontsize=11, color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k, _ in stages]
    ax.legend(handles, [lab for _, lab in stages], ncols=3, frameon=False, fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# Label placement (points offset, alignment) where the default would collide.
LABEL_OFFSETS = {
    "hybrid_best": (-8, 4, "right"),
    "hybrid_colmap_sift": (8, 0, "left"),
    "colmap": (8, 0, "left"),
    "final_colmap_sift": (8, -6, "left"),
    "final": (8, -7, "left"),
    "blas": (8, 0, "left"),
    "baseline": (-8, 6, "right"),
    "aliked_lg_rot": (-8, 0, "right"),
}


def speed_accuracy_chart(points: list[tuple[str, str, str]], out: Path) -> None:
    """End-to-end time vs mean AUC@5; one marker per pipeline, labelled directly."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    have = {p.stem for p in RES.glob("*.json")}
    for name, label, color in points:
        s = summary(name)
        x, y = s["wall"] / 60, s["auc5"]
        reps = [n for n in ("colmap", "colmap_r2", "colmap_r3") if n in have]
        if name == "colmap" and len(reps) > 1:
            # COLMAP is not deterministic: mean of the repeated runs, bar = min to max.
            runs = [summary(n) for n in reps]
            x = np.mean([r["wall"] for r in runs]) / 60
            a = [r["auc5"] for r in runs]
            y = float(np.mean(a))
            ax.vlines(x, min(a), max(a), color=color, lw=2, zorder=2)
            label = f"{label} (mean of {len(reps)} runs, bar: min–max)"
        ax.scatter(x, y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)
        dx, dy, ha = LABEL_OFFSETS.get(name, (7, 4, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha=ha, va="center")
    fam = [(OURS, "our incremental SfM"), (SLOTS[2], "hybrid (π³ init)"), (SLOTS[3], "learned features"),
           (COLMAP, "COLMAP")]
    used = {c for _, _, c in points}
    ax.legend([plt.Line2D([], [], ls="", marker="o", ms=8, color=c) for c, _ in fam if c in used],
              [lab for c, lab in fam if c in used], frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    ax.set_xscale("log")
    ax.set_xlim(5.5, 130)
    ax.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("end-to-end time, minutes summed over 13 scenes (log scale)")
    ax.set_ylabel("mean pose AUC@5°")
    ax.set_title("Speed vs accuracy (up and to the left is better)", loc="left", fontsize=11, color=TEXT)
    _style(ax, "both")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def ablation_chart(rows: list[tuple[str, str]], out: Path) -> None:
    """Change of mean AUC@5 and of mapper time against the default mapper."""
    base = summary("blas")
    names = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    dauc = [100 * (summary(n)["auc5"] - base["auc5"]) for n in names]
    dtime = [100 * (summary(n)["mapper"] / base["mapper"] - 1) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.36 * len(rows) + 1.4), dpi=150, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, vals, title, unit in [(axes[0], dauc, "Mean AUC@5 change", "points (x100)"),
                                  (axes[1], dtime, "Mapper time change", "%")]:
        ax.barh(y, vals, height=0.6, color=OURS)
        ax.axvline(0, color=TEXT2, lw=0.8)
        for yi, v in zip(y, vals):
            ax.text(v + (0.03 if v >= 0 else -0.03) * max(1e-9, max(map(abs, vals))), yi,
                    f"{v:+.2f}" if unit.startswith("points") else f"{v:+.0f}%",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel(unit)
        _style(ax)
    axes[0].set_yticks(y, labels)
    lim = max(map(abs, dauc)) * 1.35
    axes[0].set_xlim(-lim, lim)
    lim = max(map(abs, dtime)) * 1.35
    axes[1].set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


ABLATIONS = [
    ("msac", "MSAC scoring"), ("lo", "LO-RANSAC"), ("msac_lo", "MSAC + LO-RANSAC"),
    ("complete", "track completion"), ("merge", "track merging"),
    ("tri1", "min tri. angle 1.0°"), ("tri2", "min tri. angle 2.0°"), ("tri3", "min tri. angle 3.0°"),
    ("loss_none", "no robust loss"), ("loss_huber1", "Huber 1 px"), ("loss_cauchy", "Cauchy 2 px"),
    ("gba105", "global BA every +5%"), ("gba130", "global BA every +30%"),
    ("lba5", "local BA 5 images"), ("lba12", "local BA 12 images"),
    ("lba_it10", "local BA 10 iterations"), ("refine5", "≤5 final refinements"),
    ("cauchy_tri1", "Cauchy + min angle 1.0°"), ("cauchy_lba10", "Cauchy + local BA 10 it."),
    ("best", "all helpful changes"),
]


def table(rows: list[tuple[str, str]]) -> str:
    lines = ["| pipeline | mean AUC@5 | AUC@5 without meadow | mean AUC@10 | registered | extract (s) | match (s) "
             "| π³ (s) | mapper (s) | total (s) | hardware |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, label in rows:
        s = summary(name)
        pi3 = f"{s['pi3']:.0f}" if s["pi3"] else "–"
        lines.append(f"| {label} | {s['auc5']:.3f} | {s['auc5_no_meadow']:.3f} | {s['auc10']:.3f} | {s['registered']}/{s['images']} | "
                     f"{s['extract']:.0f} | {s['match']:.0f} | {pi3} | {s['mapper']:.0f} | {s['wall']:.0f} "
                     f"| {s['hardware']} |")
    return "\n".join(lines)


def per_scene_table(rows: list[tuple[str, str]]) -> str:
    """AUC@5 (registered/images) per scene; the best value of each row in bold."""
    data = [(label, load(name)) for name, label in rows]
    lines = ["| scene | " + " | ".join(l for l, _ in data) + " |", "|---" * (len(data) + 1) + "|"]
    for sc in scenes():
        vals = [d[sc]["eval"] for _, d in data]
        best = max(v["auc5"] for v in vals)
        cells = [(f"**{v['auc5']:.3f}**" if v["auc5"] == best else f"{v['auc5']:.3f}")
                 + f" ({v['num_registered']}/{v['num_gt_images']})" for v in vals]
        lines.append(f"| {sc} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def colmap_spread(names: list[str]) -> str:
    vals = [summary(n) for n in names]
    a = [v["auc5"] for v in vals]
    b = [v["auc5_no_meadow"] for v in vals]
    t = [v["wall"] for v in vals]
    return (f"COLMAP over {len(vals)} identical runs: mean AUC@5 {np.mean(a):.4f} "
            f"(min {min(a):.4f}, max {max(a):.4f}); without meadow {np.mean(b):.4f} "
            f"(min {min(b):.4f}, max {max(b):.4f}); total time {np.mean(t):.0f} s "
            f"(min {min(t):.0f}, max {max(t):.0f}).")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    # Only configurations that ran on every scene (a run in progress writes partial files).
    n_scenes = len(scenes())
    have = {p.stem for p in RES.glob("*.json") if len(load(p.stem)) == n_scenes}
    pipelines = [(n, l) for n, l in [
        ("baseline", "before: OpenCV BFMatcher"), ("blas", "BLAS matcher"),
        ("coarse20", "+ retrieval (k=20)"), ("cauchy_lba10", "+ Cauchy, 10 local BA iterations"),
        ("best", "+ all helpful mapper options"),
        ("final", "fast: retrieval + Cauchy + 10 local BA it."), ("hybrid_pi3", "hybrid: π³ init + global BA"),
        ("hybrid_best", "hybrid, fast + all options"), ("hybrid_cauchy", "hybrid, fast + Cauchy"),
        ("hybrid_final", "hybrid final: retrieval + π³ + Cauchy"),
        ("final_colmap_sift", "accurate: COLMAP's SIFT + retrieval + Cauchy"),
        ("final_colmap_sift_best", "COLMAP's SIFT + retrieval + all options"),
        ("hybrid_colmap_sift", "hybrid on COLMAP's SIFT + retrieval"),
        ("aliked_lg", "ALIKED+LightGlue, upright only"),
        ("aliked_lg_rot", "ALIKED+LightGlue + test-time rotation"),
        ("aliked_lg_rot_best", "ALIKED+LightGlue rot. + best mapper"),
        ("colmap_feats", "our mapper on COLMAP features"),
        ("colmap_feats_best", "best mapper on COLMAP features"), ("colmap", "COLMAP 4")] if n in have]
    stage_rows = [(n, l) for n, l in pipelines
                  if n in ("baseline", "blas", "final", "final_colmap_sift", "colmap")]
    stage_chart(stage_rows, ASSETS / "improve_stages.png")
    pts = [(n, l, COLMAP if n == "colmap" else (SLOTS[2] if "hybrid" in n else
                                               SLOTS[3] if "aliked" in n else OURS))
           for n, l in pipelines
           if n in ("baseline", "blas", "final", "final_colmap_sift", "hybrid_best",
                    "hybrid_colmap_sift", "aliked_lg_rot", "colmap")]
    speed_accuracy_chart(pts, ASSETS / "improve_speed_accuracy.png")
    abl = [(n, l) for n, l in ABLATIONS if n in have]
    ablation_chart(abl, ASSETS / "improve_ablations.png")
    md = ["# Improvement study (generated by scripts/make_improve_figures.py)", "",
          "Sums over the 13 ETH3D high-res training scenes, 8 CPU threads (Xeon Gold 6254); "
          "ALIKED+LightGlue and π³ times are on one V100 and are part of the totals.", "",
          table(pipelines), "", "## One change at a time (mapper only, on the BLAS-matcher features)", "",
          table([("blas", "default mapper")] + abl)]
    fe = [(n, l) for n, l in [
        ("blas", "OpenCV SIFT, our matcher (default)"), ("sift_c013", "OpenCV SIFT, lower contrast threshold"),
        ("sift_angular", "OpenCV SIFT, COLMAP's angular ratio test"),
        ("sift_pycolmap", "COLMAP's SIFT, our matcher"),
        ("sift_pycolmap_angular", "COLMAP's SIFT, angular ratio test"),
        ("sift_pycolmap_angular_best", "COLMAP's SIFT, angular ratio test, best mapper"),
        ("colmap_feats", "COLMAP's keypoints and matches, our default mapper (time: mapper only)"),
        ("colmap_feats_best", "COLMAP's keypoints and matches, best mapper (time: mapper only)"),
        ("colmap", "COLMAP end to end")] if n in have]
    md += ["", "## Where the accuracy gap to COLMAP is (front-end attribution)", "", table(fe)]
    reps = [n for n in ("colmap", "colmap_r2", "colmap_r3") if n in have]
    if len(reps) > 1:
        md += ["", "## COLMAP run-to-run spread", "", colmap_spread(reps)]
    cols = [(n, l) for n, l in [("blas", "ours (BLAS, default)"), ("final", "ours final"),
                                ("hybrid_best", "hybrid, fast + all options"),
                                ("hybrid_final", "hybrid final"), ("colmap", "COLMAP")] if n in have]
    md += ["", "## Per scene: AUC@5 (registered / images)", "", per_scene_table(cols)]
    (RES / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
