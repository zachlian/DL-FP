"""Per-image depth metrics, same definitions as the Marigold evaluation code
(third_party/Marigold/src/util/metric.py), rewritten in NumPy.

All functions take pred, gt (H, W) float arrays in metres and a bool mask of scored
pixels; pred must be > 0 on the mask (the caller clips it, as Marigold does).
"""
from __future__ import annotations

import numpy as np

METRICS = ["abs_rel", "sq_rel", "rmse", "rmse_log", "log10",
           "delta1", "delta2", "delta3", "i_rmse", "silog"]

# lower is better for all metrics except the delta accuracies
HIGHER_IS_BETTER = {"delta1", "delta2", "delta3"}


def compute_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    if p.size == 0:
        return {m: float("nan") for m in METRICS}
    diff = p - g
    log_diff = np.log(p) - np.log(g)
    ratio = np.maximum(p / g, g / p)
    n = p.size
    return {
        "abs_rel": float(np.mean(np.abs(diff) / g)),
        "sq_rel": float(np.mean(diff ** 2 / g)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "rmse_log": float(np.sqrt(np.mean(log_diff ** 2))),
        "log10": float(np.mean(np.abs(np.log10(p) - np.log10(g)))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25 ** 2)),
        "delta3": float(np.mean(ratio < 1.25 ** 3)),
        "i_rmse": float(np.sqrt(np.mean((1.0 / p - 1.0 / g) ** 2))),
        # scale-invariant log RMSE x100 (Eigen et al.), as in Marigold
        "silog": float(np.sqrt(np.sum(log_diff ** 2) / n - (np.sum(log_diff) / n) ** 2) * 100),
    }
