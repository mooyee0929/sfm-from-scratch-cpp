"""Pre-registered TTA-scope rule (PILOT.md section 2), from smoke-test timing only.

Projected V100-h of the full run with TTA everywhere = prep time + for each model
(seconds per forward x forwards needed). If it exceeds 7.0 h (8 h budget minus margin),
TTA is restricted to ETH3D (synth draw 0, clean, native)."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
prep_h = float(sys.argv[2]) / 3600 if len(sys.argv) > 2 else 0.5
sets = [json.loads(f.read_text()) for f in sorted((out / "sets").glob("*.json"))]
n_conds = sum(len(s["conditions"]) for s in sets)
eth_tta = sum(len([c for c in s["conditions"] if c != "synth1"]) for s in sets if s["dataset"] == "eth3d")
total = {"all": prep_h, "eth3d": prep_h}
for m in ("vggt1b", "pi3", "vggtomega"):
    t = json.loads((out / "ff" / m / "timing.json").read_text())
    spf = t["t_fwd"] / t["n_fwd"]
    overhead = (t["elapsed"] - t["t_fwd"]) / t["n_fwd"]  # image loading, transfer, model load amortised
    per = spf + overhead
    total["all"] += per * (n_conds * 40) / 3600
    total["eth3d"] += per * (eth_tta * 40 + (n_conds - eth_tta) * 5) / 3600
    print(f"{m}: {spf:.3f} s/forward (+{overhead:.3f} s overhead)")
scope = "all" if total["all"] <= 7.0 else "eth3d"
print(f"projected V100-h: all {total['all']:.2f}, eth3d {total['eth3d']:.2f} -> scope {scope}")
(out / "tta_scope").write_text(scope)
