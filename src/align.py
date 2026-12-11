"""Alignment of a model prediction to ground-truth depth, following the Marigold evaluation
code (third_party/Marigold/script/depth/eval.py and src/util/alignment.py).

Modes (the name says in which space the scale + shift is fitted):
  ls_depth  least-squares scale + shift in depth space          (Marigold paper protocol)
  ls_disp   least-squares scale + shift in disparity space,
            then inverted to depth, disparity clipped >= 1e-3   (Marigold's "least_square_disparity",
                                                                 the MiDaS / Depth Anything protocol)
  raw       no alignment (metric models only)

The prediction is first converted to the fitting space: a disparity output is inverted for
ls_depth, a depth output is inverted for ls_disp (only pixels with pred > 0 are used).
After alignment the depth is clipped to the dataset range, then to > 1e-6 (as in Marigold).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

ALIGN_MODES = ("ls_depth", "ls_disp", "raw")

# the paper protocol of each output space
NATIVE_MODE = {"disparity": "ls_disp", "depth": "ls_depth", "metric_depth": "raw"}


def modes_for(space: str) -> list[str]:
    """All modes we evaluate for an output space: both LS fits, plus raw for metric models."""
    return ["ls_depth", "ls_disp"] + (["raw"] if space == "metric_depth" else [])


def _invert(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = 1.0 / x[pos]
    return out


def _downsample(arrs, max_resolution: Optional[int]):
    """Nearest-neighbour downsample so the longer side is <= max_resolution (Marigold, ETH3D)."""
    if max_resolution is None:
        return arrs
    s = float(np.min(max_resolution / np.array(arrs[0].shape[-2:])))
    if s >= 1:
        return arrs
    down = torch.nn.Upsample(scale_factor=s, mode="nearest")
    out = []
    for a in arrs:
        t = torch.as_tensor(a.astype(np.float32))[None, None]
        r = down(t)[0, 0].numpy()
        out.append(r.astype(bool) if a.dtype == bool else r)
    return out


def least_squares(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                  max_resolution: Optional[int] = None) -> tuple[float, float]:
    """Scale, shift minimising ||scale * pred + shift - target||^2 on mask."""
    p, t, m = _downsample([pred, target, mask], max_resolution)
    p, t = p[m].astype(np.float64), t[m].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    (scale, shift), *_ = np.linalg.lstsq(A, t, rcond=None)
    return float(scale), float(shift)


def align(pred: np.ndarray, space: str, gt: np.ndarray, mask: np.ndarray, mode: str,
          min_depth: float, max_depth: float, max_resolution: Optional[int] = None
          ) -> tuple[np.ndarray, float, float]:
    """Return (aligned depth in metres, scale, shift). scale/shift are NaN for raw."""
    pred = pred.astype(np.float32)
    if mode == "raw":
        if space != "metric_depth":
            raise ValueError("raw evaluation only makes sense for metric depth")
        depth, scale, shift = pred, float("nan"), float("nan")
    elif mode == "ls_depth":
        x = _invert(pred) if space == "disparity" else pred
        m = mask & (x > 0) if space == "disparity" else mask
        scale, shift = least_squares(x, gt, m, max_resolution)
        depth = x * scale + shift
    elif mode == "ls_disp":
        x = pred if space == "disparity" else _invert(pred)
        gt_disp = _invert(gt)
        m = mask & (gt > 0) & (x > 0)
        scale, shift = least_squares(x, gt_disp, m, max_resolution)
        disp = np.clip(x * scale + shift, 1e-3, None)  # avoid 0 disparity
        depth = 1.0 / disp
    else:
        raise ValueError(f"unknown alignment mode: {mode}")
    depth = np.clip(depth, min_depth, max_depth)
    depth = np.clip(depth, 1e-6, None)
    return depth.astype(np.float32), scale, shift
