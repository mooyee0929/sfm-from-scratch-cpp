"""Score the Z4-Sync pilot (CPU): orientation, pair relative-roll accuracy, pose AUC, and the
pre-registered decision quantities of PILOT.md section 2.

  python scripts/evaluate.py --out DIR [--json results/summary.json] [--md results/tables.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import metrics  # noqa: E402
from z4pilot.data import rz  # noqa: E402

MODELS = ["vggt1b", "pi3", "vggtomega"]
METHODS = ["none", "oracle", "cls", "tta", "tta_own", "z4", "z4+cls"]
COND_GROUPS = {"synth": ("synth0", "synth1"), "clean": ("clean",), "native": ("native",)}


def load_sets(out: Path):
    return [json.loads(f.read_text()) for f in sorted((out / "sets").glob("*.json"))]


def orientation_rows(rec, cname, applied):
    c = rec["conditions"][cname]
    up, amb, inp = np.array(rec["upright"]), np.array(rec["ambiguous"]), np.array(c["input"])
    a = np.array(applied)
    ok = ~amb
    upright_in = (inp == up) & ok
    rotated_in = (inp != up) & ok
    return {
        "n": int(ok.sum()), "correct": int(((a == up) & ok).sum()),
        "n_upright_in": int(upright_in.sum()), "false_flip": int((upright_in & (a != inp)).sum()),
        "n_rot_in": int(rotated_in.sum()), "fixed": int((rotated_in & (a == up)).sum()),
        "set_exact": bool(((a == up) | amb).all()),
    }


def pose_auc(rec, fwd, applied):
    key = tuple(int(x) % 4 for x in applied)
    k = fwd["index"][key]
    R_out, t_out = fwd["R"][k], fwd["t"][k]
    Rb = np.stack([rz(a).T @ R for a, R in zip(key, R_out)])
    tb = np.stack([rz(a).T @ t for a, t in zip(key, t_out)])
    _, r, t = metrics.relative_pose_errors(Rb, tb, np.array(rec["R"]), np.array(rec["t"]))
    err = np.maximum(r, t)
    return {f"auc{T}": metrics.auc(err, T) for T in (5, 10, 30)}


def load_ff(out: Path, model: str, sid: str):
    f = out / "ff" / model / f"{sid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    turns = [tuple(int(x) for x in row) for row in z["turns"]]
    return {"index": {t: i for i, t in enumerate(turns)}, "R": z["R"], "t": z["t"], "tta": json.loads(str(z["tta"]))}


def collect(out: Path):
    sets = load_sets(out)
    rows = []  # one per (model or '-', set, condition, method)
    edge_rows = []
    for rec in sets:
        for cname, c in rec["conditions"].items():
            edge_rows.append({"dataset": rec["dataset"], "cond": cname, "edges": len(c["edges"]),
                              "correct": sum(c["edge_correct"])})
        for model in MODELS:
            fwd = load_ff(out, model, rec["id"])
            if fwd is None:
                continue
            for cname, c in rec["conditions"].items():
                applied = dict(c["applied"])
                for v in ("tta", "tta_own"):
                    if f"{cname}/{v}" in fwd["tta"]:
                        applied[v] = fwd["tta"][f"{cname}/{v}"]
                for m, a in applied.items():
                    row = {"model": model, "dataset": rec["dataset"], "set": rec["id"], "cond": cname, "method": m}
                    row.update(orientation_rows(rec, cname, a))
                    row.update(pose_auc(rec, fwd, a))
                    rows.append(row)
    return sets, rows, edge_rows


def mean(rows, key):
    v = [r[key] for r in rows]
    return float(np.mean(v)) if v else float("nan")


def sel(rows, **kw):
    out = rows
    for k, v in kw.items():
        if isinstance(v, (tuple, list, set)):
            out = [r for r in out if r[k] in v]
        else:
            out = [r for r in out if r[k] == v]
    return out


def orient_summary(rows):
    n = sum(r["n"] for r in rows)
    nu = sum(r["n_upright_in"] for r in rows)
    nr = sum(r["n_rot_in"] for r in rows)
    return {"OA": sum(r["correct"] for r in rows) / max(n, 1),
            "FF": sum(r["false_flip"] for r in rows) / max(nu, 1),
            "fix": sum(r["fixed"] for r in rows) / max(nr, 1) if nr else float("nan"),
            "set_exact": float(np.mean([r["set_exact"] for r in rows])) if rows else float("nan"),
            "n_sets": len(rows)}


def paired_keys(rows, methods):
    """Set-condition keys present for every method."""
    keys = None
    for m in methods:
        k = {(r["set"], r["cond"]) for r in rows if r["method"] == m}
        keys = k if keys is None else keys & k
    return sorted(keys or [])


def margin(rows, base_methods, metric="auc10", n_boot=10000, seed=0):
    """Delta = mean(z4+cls) - max over base methods of mean(base), with a paired bootstrap CI."""
    methods = ["z4+cls"] + base_methods
    keys = paired_keys(rows, methods)
    if not keys:
        return None
    val = {m: np.array([{(r["set"], r["cond"]): r[metric] for r in rows if r["method"] == m}[k] for k in keys])
           for m in methods}
    d = val["z4+cls"].mean() - max(val[m].mean() for m in base_methods)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    boots = val["z4+cls"][idx].mean(1) - np.max(np.stack([val[m][idx].mean(1) for m in base_methods]), 0)
    return {"delta": float(d), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "n": len(keys)}


def decision(rows):
    eth = sel(rows, dataset="eth3d")
    res = {"per_model": {}}
    for model in MODELS:
        r = sel(eth, model=model)
        if not r:
            continue
        syn = sel(r, cond=("synth0", "synth1"))
        syn_tta = paired_keys(syn, ["tta"])
        syn_t = [x for x in syn if (x["set"], x["cond"]) in set(syn_tta)]  # set-conditions where TTA was run
        G = mean(sel(syn, method="oracle"), "auc10") - mean(sel(syn, method="none"), "auc10")
        G_t = mean(sel(syn_t, method="oracle"), "auc10") - mean(sel(syn_t, method="none"), "auc10")
        rec = {}
        for m in ("cls", "z4", "z4+cls"):
            rec[m] = (mean(sel(syn, method=m), "auc10") - mean(sel(syn, method="none"), "auc10")) / G
        for m in ("tta", "tta_own"):
            rec[m] = (mean(sel(syn_t, method=m), "auc10") - mean(sel(syn_t, method="none"), "auc10")) / G_t
        tta_rows = sel(r, method="tta")
        ff_tta = orient_summary(tta_rows)["FF"]
        pool_keys = set(paired_keys(r, ["oracle", "cls", "tta", "z4+cls"]))
        pool = [x for x in r if (x["set"], x["cond"]) in pool_keys]
        best_base = max(mean(sel(pool, method="cls"), "auc10"), mean(sel(pool, method="tta"), "auc10"))
        res["per_model"][model] = {
            "G": G, "G_tta_subset": G_t, "recovery": rec, "FF_tta": ff_tta,
            "oracle_pool": mean(sel(pool, method="oracle"), "auc10"), "best_base_pool": best_base,
            "z4cls_pool": mean(sel(pool, method="z4+cls"), "auc10"),
            "delta_pool": margin(pool, ["cls", "tta"]),
            "delta_pool_vs_cls_only": margin(sel(r, cond=tuple(c for g in COND_GROUPS.values() for c in g)), ["cls"]),
        }
        m360 = sel(rows, dataset="m360", model=model)
        has_tta = bool(sel(m360, method="tta"))
        res["per_model"][model]["delta_m360"] = margin(m360, ["cls", "tta"] if has_tta else ["cls"])
        res["per_model"][model]["delta_m360_bases"] = ["cls", "tta"] if has_tta else ["cls"]
    pm = res["per_model"]
    if not pm:
        return res
    ms = list(pm)
    synth_or = orient_summary(sel(rows, dataset="eth3d", cond=("synth0", "synth1"), method="z4+cls", model=ms[0]))
    all_or = orient_summary(sel(rows, dataset="eth3d", method="z4+cls", model=ms[0]))
    q = {
        "G_all_models": {m: pm[m]["G"] for m in ms},
        "recovery_tta_mean": float(np.mean([pm[m]["recovery"]["tta"] for m in ms])),
        "FF_tta_mean": float(np.mean([pm[m]["FF_tta"] for m in ms])),
        "recovery_z4cls_mean": float(np.mean([pm[m]["recovery"]["z4+cls"] for m in ms])),
        "OA_z4cls_synth": synth_or["OA"],
        "FF_z4cls": all_or["FF"],
        "delta_mean": float(np.mean([pm[m]["delta_pool"]["delta"] for m in ms])),
        "delta_ci_positive_models": int(sum(pm[m]["delta_pool"]["lo"] > 0 for m in ms)),
        "delta_m360_mean": float(np.mean([pm[m]["delta_m360"]["delta"] for m in ms if pm[m]["delta_m360"]])),
        "headroom_none": all(pm[m]["best_base_pool"] >= pm[m]["oracle_pool"] - 0.01 for m in ms),
    }
    K = {
        "K0_no_problem": all(pm[m]["G"] < 0.03 for m in ms),
        "K1_tta_enough": q["recovery_tta_mean"] >= 0.80 and q["FF_tta_mean"] <= 0.005,
        "K2_no_headroom": q["headroom_none"],
        "K3_method_fails": q["OA_z4cls_synth"] < 0.97 or q["recovery_z4cls_mean"] < 0.80,
    }
    go = (not any(K.values()) and q["delta_mean"] >= 0.02 and q["delta_ci_positive_models"] >= 2
          and q["FF_z4cls"] <= 0.005 and q["delta_m360_mean"] >= -0.005)
    res.update(quantities=q, kill=K, verdict="KILL" if any(K.values()) else ("GO" if go else "INCONCLUSIVE"),
               models=ms)
    return res


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tables(sets, rows, edge_rows, dec):
    L = []
    # Orientation (model-independent methods use one model's rows; TTA is per model).
    L.append("### Orientation (non-ambiguous photos)\n")
    L.append("| dataset | condition | method | model | OA | false-flip rate | rotated fixed | sets exactly right | set-conds |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    m0 = next((m for m in MODELS if sel(rows, model=m)), None)
    for ds in ("eth3d", "m360"):
        for g, conds in COND_GROUPS.items():
            for meth in ("none", "cls", "z4", "z4+cls", "tta", "tta_own"):
                for model in (MODELS if meth.startswith("tta") else [m0]):
                    rr = sel(rows, dataset=ds, cond=conds, method=meth, model=model)
                    if not rr:
                        continue
                    s = orient_summary(rr)
                    L.append(f"| {ds} | {g} | {meth} | {model if meth.startswith('tta') else 'any'} | {fmt(s['OA'])} | "
                             f"{fmt(s['FF'])} | {fmt(s['fix'])} | {fmt(s['set_exact'])} | {s['n_sets']} |")
    L.append("\n### Pairwise relative turn from the rotation-augmented matcher (edges kept, ≥20 inliers)\n")
    L.append("| dataset | condition | edges | correct | accuracy |")
    L.append("|---|---|---|---|---|")
    for ds in ("eth3d", "m360"):
        for g, conds in COND_GROUPS.items():
            er = [e for e in edge_rows if e["dataset"] == ds and e["cond"] in conds]
            if er:
                n, c = sum(e["edges"] for e in er), sum(e["correct"] for e in er)
                L.append(f"| {ds} | {g} | {n} | {c} | {fmt(c / max(n, 1))} |")
    L.append("\n### Pose AUC@5 / AUC@10 (mean over set-conditions)\n")
    L.append("| model | dataset | condition | " + " | ".join(METHODS) + " |")
    L.append("|---|---|---|" + "---|" * len(METHODS))
    for model in MODELS:
        for ds in ("eth3d", "m360"):
            for g, conds in COND_GROUPS.items():
                rr = sel(rows, model=model, dataset=ds, cond=conds)
                if not rr:
                    continue
                cells = []
                for meth in METHODS:
                    x = sel(rr, method=meth)
                    cells.append(f"{fmt(mean(x, 'auc5'))} / {fmt(mean(x, 'auc10'))}" if x else "–")
                L.append(f"| {model} | {ds} | {g} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=Path("results/summary.json"))
    ap.add_argument("--md", type=Path, default=Path("results/tables.md"))
    args = ap.parse_args()
    sets, rows, edge_rows = collect(args.out)
    dec = decision(rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"decision": dec, "rows": rows}, indent=1, default=float))
    md = tables(sets, rows, edge_rows, dec)
    args.md.write_text(md + "\n")
    print(md)
    print(json.dumps({k: v for k, v in dec.items() if k != "per_model"}, indent=1, default=float))
    for m, v in dec.get("per_model", {}).items():
        print(m, json.dumps(v, default=float))


if __name__ == "__main__":
    main()
