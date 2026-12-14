"""VGGT-1B, π³ and VGGT-Ω runners (fp16 on V100), adapted from feedforward-3d-zoom
scripts/run_models.py (same loading and autocast choices). Each returns w2c poses of the
input frames and one confidence summary per frame for the TTA baseline."""

from __future__ import annotations

import numpy as np
import torch


class VGGTRunner:
    name = "vggt1b"
    size = 518

    def __init__(self, device):
        from vggt.models.vggt import VGGT

        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

    @torch.no_grad()
    def __call__(self, imgs):  # (S, 3, H, W) in [0, 1]
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        H, W = imgs.shape[-2:]
        with torch.autocast("cuda", dtype=torch.float16):  # V100: no bf16; heads run fp32 inside
            pred = self.model(imgs[None])
        extri, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (H, W))
        extri = extri[0].double().cpu().numpy()
        depth_conf = pred["depth_conf"]
        conf = torch.log(depth_conf[0].float().clamp_min(1.0)).mean((1, 2)).cpu().numpy()
        return extri[:, :3, :3], extri[:, :3, 3], conf


class Pi3Runner:
    name = "pi3"
    size = 518

    def __init__(self, device):
        from pi3.models.pi3 import Pi3

        self.model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()

    @torch.no_grad()
    def __call__(self, imgs):
        with torch.autocast("cuda", dtype=torch.float16):
            pred = self.model(imgs[None])
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        w2c = np.linalg.inv(c2w)
        conf = torch.sigmoid(pred["conf"][0, ..., 0].float()).mean((1, 2)).cpu().numpy()
        return w2c[:, :3, :3], w2c[:, :3, 3], conf


class VGGTOmegaRunner:
    name = "vggtomega"
    size = 512
    checkpoint = "vggt_omega_1b_416_reproduce.pt"

    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from vggt_omega.models import VGGTOmega

        path = hf_hub_download("facebook/VGGT-Omega", self.checkpoint)
        self.model = VGGTOmega(autocast=False).to(device).eval()
        self.model.load_state_dict(torch.load(path, map_location="cpu"))

    @torch.no_grad()
    def __call__(self, imgs):
        from vggt_omega.utils.pose_enc import encoding_to_camera

        H, W = imgs.shape[-2:]
        m = self.model
        with torch.autocast("cuda", dtype=torch.float16):
            agg, start = m.aggregator(imgs[None])
        with torch.autocast("cuda", enabled=False):
            pose_enc = m.camera_head(agg, patch_token_start=start)
            _, depth_conf = m.dense_head(agg, images=imgs[None], patch_token_start=start)
        extri, _ = encoding_to_camera(pose_enc.float(), (H, W))
        extri = extri[0].double().cpu().numpy()
        conf = torch.log(depth_conf[0].float().clamp_min(1.0)).mean((1, 2)).cpu().numpy()
        return extri[:, :3, :3], extri[:, :3, 3], conf


class DA3LargeRunner:
    name = "da3large"
    size = 518
    repo = "depth-anything/DA3-LARGE-1.1"

    def __init__(self, device):
        import json
        from pathlib import Path
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from depth_anything_3.cfg import create_object

        path = Path(snapshot_download(self.repo))
        cfg = json.loads((path / "config.json").read_text())["config"]
        cfg.pop("gs_head", None)
        cfg.pop("gs_adapter", None)
        self.model = create_object(cfg)
        sd = {k[len("model."):]: v for k, v in load_file(path / "model.safetensors").items() if k.startswith("model.")}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert all("output_conv2_aux" in k for k in missing), missing[:5]
        assert all(k.startswith("gs_") or "output_conv2_aux" in k for k in unexpected), unexpected[:5]
        self.model = self.model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs):
        x = ((imgs - self.mean) / self.std)[None]
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.model(x, None, None, [], False, False, "saddle_balanced")
        ext = out["extrinsics"][0].double().cpu().numpy()[:, :3, :4]
        conf = out["depth_conf"][0].float()
        if conf.dim() == 4:
            conf = conf[..., 0] if conf.shape[-1] == 1 else conf[:, 0]
        return ext[:, :3, :3], ext[:, :3, 3], conf.mean((1, 2)).cpu().numpy()


RUNNERS = {"vggt1b": VGGTRunner, "pi3": Pi3Runner, "vggtomega": VGGTOmegaRunner, "da3large": DA3LargeRunner}
