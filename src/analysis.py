"""Phase 5 analyses on saved predictions (no inference): A1 error decomposition, A2 Depth Pro focal
length, B2 cross-model metric alignment.

A1 scores one prediction at a ladder of alignment levels; each level removes one error source, so
the drop from one level to the next is the size of that source:

  raw      metric output as is                                   (metric models)
  gtfocal  Depth Pro with the true focal length                   (Depth Pro: depth is linear in the
           focal length, depth = f_px * canonical / W, so this is pred * f_gt / f_pred, checked
           equal to running the model with the true focal length)
  median   one global scale, median(gt / pred)                    (metric models)
  ls       least-squares scale + shift in the model's protocol space (the benchmark protocol)
  mono     best monotone remap of the prediction (isotonic regression on relative squared error):
           what is left cannot be fixed by any global depth-to-depth mapping, i.e. wrong depth
           order / local structure

  focal error  = raw - gtfocal       scale error  = gtfocal - median
  shift error  = median - ls         global non-linear distortion = ls - mono
  local structure error = mono

The ls level is also split by ground-truth depth range (near / mid / far) to see where corruptions hurt.

B2 turns a relative prediction into metric depth without ground truth: the same least-squares fit as
the protocol, but against the Depth Pro prediction of the same image instead of the ground truth,
over the pixels of the evaluation crop (the same region for every image, no GT) where Depth Pro is
inside the dataset depth range. Fitting on the whole image is worse on NYUv2 (white border outside the
Eigen crop, where the models disagree): DA V2-L AbsRel 0.109 vs 0.094 on the first 40 images.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression

from .align import align
from .metrics import compute_metrics

# metrics stored per level (AbsRel, delta1, RMSE are the ones we report)
KEEP = ("abs_rel", "delta1", "rmse")
# ground-truth depth bins (metres) for the near / mid / far split
DEPTH_BINS = {"nyuv2": (2.0, 4.0), "kitti": (10.0, 30.0)}
BIN_NAMES = ("near", "mid", "far")


def _clip(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(np.clip(depth, lo, hi), 1e-6, None).astype(np.float32)


def _score(depth, gt, mask) -> dict:
    m = compute_metrics(depth, gt, mask)
    return {k: m[k] for k in KEEP}


def median_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    m = mask & (pred > 0)
    return float(np.median(gt[m] / pred[m]))


def monotone_fit(pred: np.ndarray, space: str, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Best monotone map pred -> depth on the mask (decreasing for disparity), fitted by isotonic
    regression with weights 1/gt^2, i.e. least squares on relative error (close to what AbsRel
    measures). Pixels outside the mask keep 0 (they are not scored)."""
    x, y = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    order = np.argsort(x, kind="stable")
    fit = isotonic_regression(y[order], weights=1.0 / y[order] ** 2,
                              increasing=space != "disparity").x
    out = np.zeros_like(pred, dtype=np.float32)
    vals = np.empty_like(fit)
    vals[order] = fit
    out[mask] = vals
    return out


def depth_bin_sums(depth, gt, mask, dataset: str) -> dict:
    """Sum of per-pixel AbsRel and pixel count in each GT depth bin (pooled over images later)."""
    a, b = DEPTH_BINS[dataset]
    g = gt[mask]
    err = np.abs(depth[mask] - g) / g
    out = {}
    for name, sel in zip(BIN_NAMES, (g < a, (g >= a) & (g < b), g >= b)):
        out[f"absrel_sum_{name}"] = float(err[sel].sum())
        out[f"n_{name}"] = int(sel.sum())
    return out


def decompose(pred: np.ndarray, space: str, protocol: str, gt: np.ndarray, mask: np.ndarray,
              lo: float, hi: float, dataset: str, focal_gt: float | None = None,
              focal_pred: float | None = None) -> list[dict]:
    """A1 (+ A2 for Depth Pro): one row per alignment level."""
    rows = []
    metric = space == "metric_depth"
    if metric:
        rows.append(dict(level="raw", **_score(_clip(pred, lo, hi), gt, mask)))
        if focal_pred and focal_gt and np.isfinite(focal_pred):
            k = focal_gt / focal_pred
            rows.append(dict(level="gtfocal", **_score(_clip(pred * k, lo, hi), gt, mask),
                             med_scale=median_scale(pred * k, gt, mask)))
        s = median_scale(pred, gt, mask)
        rows.append(dict(level="median", **_score(_clip(pred * s, lo, hi), gt, mask), med_scale=s))
    depth, scale, shift = align(pred, space, gt, mask, protocol, lo, hi)
    rows.append(dict(level="ls", **_score(depth, gt, mask), scale=scale, shift=shift,
                     **depth_bin_sums(depth, gt, mask, dataset)))
    m = mask & (pred > 0) if space == "disparity" else mask
    mono = _clip(monotone_fit(pred, space, gt, m), lo, hi)
    rows.append(dict(level="mono", **_score(mono, gt, m)))
    for r in rows:
        r.update(focal_gt=focal_gt, focal_pred=focal_pred)
    return rows


def cross_align(rel: np.ndarray, space: str, protocol: str, anchor: np.ndarray, region: np.ndarray,
                gt: np.ndarray, mask: np.ndarray, lo: float, hi: float) -> dict:
    """B2: align a relative prediction to a metric anchor inside `region` (no GT), score against GT."""
    valid = region & (anchor >= lo) & (anchor <= hi)
    depth, scale, shift = align(rel, space, anchor, valid, protocol, lo, hi)
    return dict(**_score(depth, gt, mask), scale=scale, shift=shift, n_anchor=int(valid.sum()))
