"""Common interface that every depth model wrapper implements.

All wrappers take an RGB uint8 image (H, W, 3) and return a `DepthPrediction`
at the input resolution, so the evaluation code never needs model-specific logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import torch

# What the raw output means; decides how it is aligned to ground truth.
#   "disparity":    affine-invariant inverse depth (DA V2 relative)
#   "depth":        affine-invariant depth (Marigold)
#   "metric_depth": depth in metres (Depth Pro, DA V2 metric)
OutputSpace = Literal["disparity", "depth", "metric_depth"]


@dataclass
class DepthPrediction:
    pred: np.ndarray                    # (H, W) float32, same size as the input image
    space: OutputSpace
    focal_px: Optional[float] = None    # estimated focal length (Depth Pro only)
    extra: dict = field(default_factory=dict)


class DepthModel:
    name: str = "base"
    space: OutputSpace

    def __init__(self, device: str = "cuda"):
        self.device = device

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, focal_px: Optional[float] = None) -> DepthPrediction:
        """rgb: (H, W, 3) uint8 RGB. focal_px: only used by models that accept intrinsics."""
        raise NotImplementedError

    def modules_for_count(self) -> list[torch.nn.Module]:
        """Modules whose parameters count toward #params."""
        raise NotImplementedError

    def num_params(self) -> int:
        return sum(p.numel() for m in self.modules_for_count() for p in m.parameters())
