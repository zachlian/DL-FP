"""Marigold wrapper using the diffusers `MarigoldDepthPipeline` (maintained by the Marigold authors).

Output is affine-invariant depth in [0, 1].
Paper setting (v1-0): DDIM 50 steps, ensemble 10 -> too slow for ~20k images on our GPU,
so the sweep over steps / ensemble size is part of the efficiency analysis.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from PIL import Image

from .base import DepthModel, DepthPrediction

CHECKPOINTS = {
    "v1-0": "prs-eth/marigold-depth-v1-0",   # the CVPR'24 paper checkpoint
    "v1-1": "prs-eth/marigold-depth-v1-1",   # later release, fewer steps by default
}


class MarigoldModel(DepthModel):
    space = "depth"

    def __init__(self, version: str = "v1-0", steps: Optional[int] = None, ensemble: int = 1,
                 processing_resolution: int = 768, fp16: bool = True, seed: int = 0,
                 device: str = "cuda"):
        super().__init__(device)
        from diffusers import MarigoldDepthPipeline

        dtype = torch.float16 if fp16 else torch.float32
        kwargs = {"variant": "fp16"} if fp16 else {}
        self.pipe = MarigoldDepthPipeline.from_pretrained(CHECKPOINTS[version], torch_dtype=dtype, **kwargs)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.ensemble = steps, ensemble
        self.processing_resolution = processing_resolution
        self.seed = seed
        self.name = f"marigold_{version}_s{steps or 'default'}_e{ensemble}"

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, focal_px: Optional[float] = None) -> DepthPrediction:
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        out = self.pipe(Image.fromarray(rgb), num_inference_steps=self.steps,
                        ensemble_size=self.ensemble, processing_resolution=self.processing_resolution,
                        match_input_resolution=True, generator=generator)
        depth = np.asarray(out.prediction).squeeze().astype(np.float32)
        return DepthPrediction(pred=depth, space=self.space)

    def modules_for_count(self):
        return [self.pipe.unet, self.pipe.vae, self.pipe.text_encoder]
