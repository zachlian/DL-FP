"""Downscale the input before the model (robustness remedy, docs/deviations.md section 5).

The image the model receives (already corrupted) is shrunk with INTER_AREA, which averages
neighbouring pixels, and then goes through the model's unchanged official pipeline. The same wrapper
is used for every model, so the low-pass step is identical. The prediction is resized back to the
input size; focal lengths are converted between the two pixel grids.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .base import DepthModel, DepthPrediction


class PreScaled(DepthModel):
    def __init__(self, model: DepthModel, scale: float):
        super().__init__(model.device)
        self.model, self.scale = model, scale
        self.space = model.space
        self.name = f"{model.name}_pre{scale:g}"

    def predict(self, rgb: np.ndarray, focal_px: Optional[float] = None) -> DepthPrediction:
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (round(w * self.scale), round(h * self.scale)), interpolation=cv2.INTER_AREA)
        out = self.model.predict(small, focal_px=None if focal_px is None else focal_px * self.scale)
        pred = cv2.resize(out.pred, (w, h), interpolation=cv2.INTER_LINEAR)
        focal = None if out.focal_px is None else out.focal_px / self.scale
        return DepthPrediction(pred=pred, space=out.space, focal_px=focal, extra=out.extra)

    def modules_for_count(self):
        return self.model.modules_for_count()
