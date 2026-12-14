"""Per-image upright classifier: check_orientation (ternaus, Apache-2.0), swsl ResNeXt-50, 4 classes.

Training (check_orientation/dataloaders.py): image resized to 224x224, then np.rot90(image, k)
with label k. So class k means "this input is the upright photo turned by k" and the fix is
np.rot90(input, -k). The released timm checkpoint loads 1:1 into torchvision's
resnext50_32x4d (converted once to resnext50_tv.pt).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

WEIGHTS = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/z4sync/weights/check_orientation/resnext50_tv.pt")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class OrientationClassifier:
    def __init__(self, device):
        self.device = device
        m = torchvision.models.resnext50_32x4d(num_classes=4)
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        self.model = m.eval().to(device)

    @torch.no_grad()
    def log_probs(self, images: list[np.ndarray]) -> np.ndarray:
        """images: RGB uint8 arrays (any size). Returns (N, 4) log-probabilities of k."""
        x = np.stack([(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - MEAN) / STD
                      for im in images])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        return torch.log_softmax(self.model(x).float(), 1).cpu().numpy()
