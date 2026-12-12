"""Depth Pro wrapper (official package in third_party/ml-depth-pro, installed with pip -e).

Outputs metric depth in metres and an estimated focal length. If the true focal
length is passed (analysis A2), Depth Pro uses it instead of its own estimate.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np
import torch

from ..paths import WEIGHTS
from .base import DepthModel, DepthPrediction

HF_REPO, HF_FILE = "apple/DepthPro", "depth_pro.pt"


class DepthProModel(DepthModel):
    space = "metric_depth"

    def __init__(self, fp16: bool = True, device: str = "cuda"):
        super().__init__(device)
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(HF_REPO, HF_FILE, local_dir=WEIGHTS / "depth_pro")
        config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=ckpt)
        self.model, self.transform = depth_pro.create_model_and_transforms(
            config=config, device=torch.device(device),
            precision=torch.half if fp16 else torch.float32)
        self.model.eval()
        self.name = "depthpro" + ("_fp16" if fp16 else "")

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, focal_px: Optional[float] = None) -> DepthPrediction:
        x = self.transform(rgb).to(self.device)
        if focal_px is not None:  # infer() calls f_px.squeeze(), so a Python float fails
            focal_px = torch.tensor(float(focal_px), device=self.device)
        out = self.model.infer(x, f_px=focal_px)
        depth = out["depth"].float().cpu().numpy().astype(np.float32)
        return DepthPrediction(pred=depth, space=self.space,
                               focal_px=float(out["focallength_px"]))

    def modules_for_count(self):
        return [self.model]
