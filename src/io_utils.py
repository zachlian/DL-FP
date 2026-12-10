"""Image I/O that works with non-ASCII paths on Windows (cv2.imread / imwrite do not)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as (H, W, 3) uint8 RGB."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_bgr(path: str | Path, img_bgr: np.ndarray) -> None:
    """Write a BGR image (OpenCV convention); format from the file extension."""
    ok, buf = cv2.imencode(Path(path).suffix, img_bgr)
    if not ok:
        raise IOError(f"cannot encode image: {path}")
    buf.tofile(str(path))
