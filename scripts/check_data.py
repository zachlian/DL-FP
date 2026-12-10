"""Phase 1 data check: counts, shapes, depth statistics and a visual grid per dataset.

    python scripts/check_data.py --datasets nyuv2 kitti eth3d
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import build_dataset  # noqa: E402
from src.io_utils import write_bgr  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402


def colorize(depth, mask, vmax):
    v = np.clip(depth / vmax, 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~mask] = 0
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nyuv2", "kitti"])
    ap.add_argument("--n_vis", type=int, default=4)
    args = ap.parse_args()

    out_dir = OUTPUTS / "check_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        ds = build_dataset(name)
        print(f"== {name}: {len(ds)} samples", flush=True)
        shapes, focals, vis = set(), set(), []
        stats = []
        step = max(1, len(ds) // args.n_vis)
        for i, s in enumerate(ds):
            assert s.rgb.shape[:2] == s.depth.shape == s.mask.shape, (s.id, s.rgb.shape, s.depth.shape)
            assert s.rgb.dtype == np.uint8 and s.depth.dtype == np.float32
            shapes.add(s.rgb.shape)
            focals.add(s.focal_px)
            d = s.depth[s.mask]
            stats.append((s.mask.mean(), d.min(), np.median(d), d.max()))
            if i % step == 0 and len(vis) < args.n_vis:
                vmax = np.percentile(d, 98)
                small = lambda x: cv2.resize(x, (x.shape[1] // max(1, x.shape[1] // 1216 + (x.shape[1] > 1216)), x.shape[0] // max(1, x.shape[1] // 1216 + (x.shape[1] > 1216))), interpolation=cv2.INTER_NEAREST)
                pair = np.concatenate([small(cv2.cvtColor(s.rgb, cv2.COLOR_RGB2BGR)), small(colorize(s.depth, s.mask, vmax))], axis=1)
                vis.append(pair)
        ds.close()
        st = np.array(stats)
        row = dict(dataset=name, n=len(ds), shapes=sorted(shapes), focals=sorted(f for f in focals if f) or None,
                   mask_frac_mean=st[:, 0].mean(), depth_min=st[:, 1].min(),
                   depth_median=np.median(st[:, 2]), depth_max=st[:, 3].max(),
                   min_valid_frac=st[:, 0].min())
        rows.append(row)
        print("  ", row, flush=True)
        write_bgr(out_dir / f"{name}_samples.jpg", np.concatenate(vis, axis=0))

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "data_check.csv", index=False)


if __name__ == "__main__":
    main()
