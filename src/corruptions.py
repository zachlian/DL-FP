"""Image corruptions for the robustness study (Phase 4), following the RoboDepth definitions.

RoboDepth (Kong et al., NeurIPS 2023, github.com/worldbench/RoboDepth, corruptions/utils.py) calls
the `imagecorruptions` package (ImageNet-C, Hendrycks & Dietterich) for most corruptions and
defines its own low-light corruption ("dark", from 3D Common Corruptions). We use the same
functions and severity parameters, 5 types x 3 severities (1, 3, 5 of RoboDepth's 5 levels):

| proposal | corruption | parameter per severity 1..5 |
|---|---|---|
| blur | defocus_blur | disk radius 3, 4, 6, 8, 10 |
| noise | gaussian_noise | sigma 0.08, 0.12, 0.18, 0.26, 0.38 (of [0, 1]) |
| low light | dark | gamma-2 tone curve to max 0.6 .. 0.2, then Poisson-Gaussian noise |
| JPEG | jpeg_compression | quality 25, 18, 15, 10, 7 |
| fog | fog | plasma-fractal fog, thickness 1.5 .. 3.0 |

Differences from RoboDepth (see docs/deviations.md): images are corrupted at the resolution the
models receive (NYUv2 640x480, KITTI 1216x352), not resized to 640x192 first; and the random
corruptions are seeded per image, so every model sees exactly the same corrupted image and a
resumed run regenerates the same pixels.
"""
from __future__ import annotations

import warnings
import zlib

import numpy as np

with warnings.catch_warnings():  # imagecorruptions imports the deprecated pkg_resources
    warnings.simplefilter("ignore")
    from imagecorruptions import corrupt as _ic_corrupt

CORRUPTIONS = ["defocus_blur", "gaussian_noise", "dark", "jpeg_compression", "fog"]
SEVERITIES = [1, 3, 5]
LABEL = {"defocus_blur": "Defocus blur", "gaussian_noise": "Gaussian noise", "dark": "Low light",
         "jpeg_compression": "JPEG", "fog": "Fog"}


# --- RoboDepth corruptions/utils.py (low_light and its helpers), unchanged apart from returning arrays
def _imadjust(x, a, b, c, d, gamma=1.0):
    return (((x - a) / (b - a)) ** gamma) * (d - c) + c


def _poisson_gaussian_noise(x, severity):  # severity is 0-based here, as in RoboDepth
    c_poisson = 10 * [60, 25, 12, 5, 3][severity]
    x = np.array(x) / 255.
    x = np.clip(np.random.poisson(x * c_poisson) / c_poisson, 0, 1) * 255
    c_gauss = 0.1 * [.08, .12, 0.18, 0.26, 0.38][severity]
    x = np.array(x) / 255.
    x = np.clip(x + np.random.normal(size=x.shape, scale=c_gauss), 0, 1) * 255
    return np.uint8(x)


def _low_light(x, severity):
    c = [0.60, 0.50, 0.40, 0.30, 0.20][severity - 1]
    x = np.array(x) / 255.
    x_scaled = _imadjust(x, x.min(), x.max(), 0, c, gamma=2.) * 255
    return _poisson_gaussian_noise(x_scaled, severity=severity - 1)
# ---


def corruption_seed(name: str, severity: int, sample_id: str) -> int:
    """Stable per-image seed (Python's hash() is randomised between processes)."""
    return zlib.crc32(f"{name}/{severity}/{sample_id}".encode())


def corrupt(rgb: np.ndarray, name: str, severity: int, sample_id: str) -> np.ndarray:
    """Corrupt an (H, W, 3) uint8 RGB image; deterministic for a given (name, severity, sample_id)."""
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {name}")
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1..5, got {severity}")
    state = np.random.get_state()
    np.random.seed(corruption_seed(name, severity, sample_id))
    try:
        if name == "dark":
            out = _low_light(rgb, severity)
        else:
            out = _ic_corrupt(rgb, corruption_name=name, severity=severity)
    finally:
        np.random.set_state(state)  # leave the global RNG as it was
    assert out.shape == rgb.shape and out.dtype == np.uint8
    return out
