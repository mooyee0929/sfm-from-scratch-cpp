"""G3T baseline (PILOT.md section 7.2): per-photo roll from G3T's gravity-to-camera rotation.

Run with ONLY the G3T repository on PYTHONPATH (its package is also named `vggt`):
  PYTHONPATH=$FF3D/third_party/g3t python scripts/run_g3t.py --out RUN3

For each set and condition, G3T sees the 12 photos as given (same white-padded 518 canvas as the
other models) and the method `g3t` is written into the set JSON. Resumable (skips conditions that
already have it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import baselines, data  # noqa: E402
from scripts.run_pilot import canvas, load_base, resize_long  # noqa: E402

SIZE = 518


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from vggt.models.g3t import G3T
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dev = torch.device(os.environ.get("Z4_DEVICE", "cuda"))
    model = G3T.from_pretrained("thatbrguy/g3t")
    model.point_head, model.depth_head = None, None  # only the camera heads are needed
    model = model.to(dev).eval()
    t0, n = time.time(), 0
    for f in sorted((args.out / "sets").glob("*.json")):
        rec = json.loads(f.read_text())
        if all("g3t" in c["applied"] for c in rec["conditions"].values()):
            continue
        sc = data.load_scene(rec["dataset"], rec["scene"])
        name_idx = {nm: i for i, nm in enumerate(sc.names)}
        imgs = [resize_long(load_base(sc.paths[name_idx[nm]]), SIZE) for nm in rec["names"]]
        for cname, c in rec["conditions"].items():
            inp = np.array(c["input"])
            x = torch.stack([canvas(im, a, SIZE) for im, a in zip(imgs, inp)]).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                pred = model(x)
            g2c, _ = pose_encoding_to_extri_intri(pred["local_pose_enc"].float(), (SIZE, SIZE),
                                                  pose_encoding_type="noT_quaR_FoV")
            g2c = g2c[0, :, :3, :3].double().cpu().numpy()
            o = baselines.g3t_offsets(g2c)
            c["applied"]["g3t"] = ((inp - o) % 4).tolist()
            c["g3t_g2c"] = g2c.round(5).tolist()
            n += 1
        f.write_text(json.dumps(rec))
        print(f"g3t {rec['id']}: {n} passes, {time.time() - t0:.0f}s", flush=True)
    print("G3T_DONE", flush=True)


if __name__ == "__main__":
    main()
