"""Depth Anything V2 wrapper (official code in third_party/Depth-Anything-V2).

Relative models output affine-invariant disparity; metric models (fine-tuned on
Hypersim for indoor, Virtual KITTI for outdoor) output depth in metres.
Both official packages are named `depth_anything_v2`, so we import each one from
its own folder and clear the module cache in between.
"""
from __future__ import annotations

import importlib
import sys
from typing import Optional

import cv2
import numpy as np
import torch

from ..paths import THIRD_PARTY, WEIGHTS
from .base import DepthModel, DepthPrediction

REPO = THIRD_PARTY / "Depth-Anything-V2"

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

# Hugging Face repos / files of the official checkpoints
HF_RELATIVE = {
    "vits": ("depth-anything/Depth-Anything-V2-Small", "depth_anything_v2_vits.pth"),
    "vitb": ("depth-anything/Depth-Anything-V2-Base", "depth_anything_v2_vitb.pth"),
    "vitl": ("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth"),
}
HF_METRIC = {
    # (scene, encoder): (repo, file, max_depth used by the official code)
    ("indoor", "vitl"): ("depth-anything/Depth-Anything-V2-Metric-Hypersim-Large",
                         "depth_anything_v2_metric_hypersim_vitl.pth", 20.0),
    ("outdoor", "vitl"): ("depth-anything/Depth-Anything-V2-Metric-VKITTI-Large",
                          "depth_anything_v2_metric_vkitti_vitl.pth", 80.0),
}


def _import_dpt(package_root):
    for mod in [m for m in sys.modules if m == "depth_anything_v2" or m.startswith("depth_anything_v2.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(package_root))
    try:
        return importlib.import_module("depth_anything_v2.dpt").DepthAnythingV2
    finally:
        sys.path.remove(str(package_root))


def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, local_dir=WEIGHTS / "depth_anything_v2")


# DepthAnything-AC (arXiv 2507.01634): DA V2-S fine-tuned for robustness, same architecture and
# disparity output, so the official DA V2 code runs it. Only ViT-S was released.
HF_AC = ("ghost233lism/DepthAnything-AC", "checkpoints/depth_anything_AC_vits.pth")
AC_TRAINING_ONLY = {"geo_prior_gen.weight"}  # extra tensor of the training loss, not used for inference


class DepthAnythingV2Model(DepthModel):
    def __init__(self, encoder: str = "vitl", metric: Optional[str] = None,
                 input_size: int = 518, ac: bool = False, device: str = "cuda"):
        """metric: None for the relative model, or "indoor" / "outdoor". ac: DepthAnything-AC weights."""
        super().__init__(device)
        self.input_size = input_size
        self.metric = metric
        if ac:
            if encoder != "vits" or metric is not None:
                raise ValueError("DepthAnything-AC is released for the relative ViT-S model only")
            from huggingface_hub import hf_hub_download
            self.model = _import_dpt(REPO)(**MODEL_CONFIGS[encoder])
            ckpt = hf_hub_download(*HF_AC, local_dir=WEIGHTS / "depth_anything_ac")
            self.space = "disparity"
            self.name = f"dav2_ac_{encoder}"
        elif metric is None:
            cls = _import_dpt(REPO)
            self.model = cls(**MODEL_CONFIGS[encoder])
            ckpt = _download(*HF_RELATIVE[encoder])
            self.space = "disparity"
            self.name = f"dav2_{encoder}"
        else:
            cls = _import_dpt(REPO / "metric_depth")
            repo, fname, max_depth = HF_METRIC[(metric, encoder)]
            self.model = cls(**MODEL_CONFIGS[encoder], max_depth=max_depth)
            ckpt = _download(repo, fname)
            self.space = "metric_depth"
            self.name = f"dav2_metric_{metric}_{encoder}"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if ac:
            state = {k: v for k, v in state.items() if k not in AC_TRAINING_ONLY}
        self.model.load_state_dict(state)  # strict: every tensor must match
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, focal_px: Optional[float] = None) -> DepthPrediction:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # official infer_image expects BGR (cv2.imread)
        out = self.model.infer_image(bgr, self.input_size)
        return DepthPrediction(pred=out.astype(np.float32), space=self.space)

    def modules_for_count(self):
        return [self.model]
