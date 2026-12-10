"""Phase 0 smoke test: does each model run on this GPU, and how fast / how much memory?

Uses the example photos shipped with the Depth-Anything-V2 repo, resized to the two
benchmark resolutions (NYUv2 640x480, KITTI 1216x352) so the timings match the real runs.

    python scripts/smoke_test.py                # all configs, 5 images each
    python scripts/smoke_test.py --only dav2_vitl depthpro_fp16
"""
from __future__ import annotations

import argparse
import gc
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import read_rgb, write_bgr  # noqa: E402
from src.models import build_model  # noqa: E402
from src.paths import RESULTS, THIRD_PARTY, OUTPUTS  # noqa: E402

CONFIGS = {
    "dav2_vits": ("dav2", dict(encoder="vits")),
    "dav2_vitb": ("dav2", dict(encoder="vitb")),
    "dav2_vitl": ("dav2", dict(encoder="vitl")),
    "dav2_metric_indoor_vitl": ("dav2", dict(encoder="vitl", metric="indoor")),
    "dav2_metric_outdoor_vitl": ("dav2", dict(encoder="vitl", metric="outdoor")),
    "depthpro_fp16": ("depthpro", dict(fp16=True)),
    "marigold_v1-1_s1_e1": ("marigold", dict(version="v1-1", steps=1, ensemble=1)),
    "marigold_v1-1_s4_e1": ("marigold", dict(version="v1-1", steps=4, ensemble=1)),
    "marigold_v1-0_s10_e1": ("marigold", dict(version="v1-0", steps=10, ensemble=1)),
    "marigold_v1-0_s50_e10": ("marigold", dict(version="v1-0", steps=50, ensemble=10)),  # paper setting
}
RESOLUTIONS = {"nyu_640x480": (640, 480), "kitti_1216x352": (1216, 352)}


def load_images(n: int) -> list[np.ndarray]:
    paths = sorted((THIRD_PARTY / "Depth-Anything-V2" / "assets" / "examples").glob("*.jpg"))[:n]
    return [read_rgb(p) for p in paths]


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize to cover (w, h) then center-crop, like a camera with that resolution."""
    s = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    images = load_images(args.n)
    rows = []
    vis_dir = OUTPUTS / "smoke_test"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for key, (name, kwargs) in CONFIGS.items():
        if args.only and key not in args.only:
            continue
        # the paper setting of Marigold is ~500 UNet passes per image: time it on 1 image only
        n_imgs = 1 if key.endswith("s50_e10") else len(images)
        print(f"== {key}", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            model = build_model(name, **kwargs)
        except Exception as e:  # keep going so one failure does not hide the others
            print(f"   load failed: {e!r}")
            rows.append(dict(config=key, status=f"load failed: {e!r}"))
            continue
        load_s = time.perf_counter() - t0
        for res_name, (w, h) in RESOLUTIONS.items():
            imgs = [fit(im, w, h) for im in images[:n_imgs]]
            torch.cuda.reset_peak_memory_stats()
            try:
                model.predict(imgs[0])  # warm-up (cuDNN autotune, lazy init)
                times = []
                for im in imgs:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    out = model.predict(im)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t)
                status = "ok"
                assert out.pred.shape == (h, w), f"output shape {out.pred.shape} != {(h, w)}"
                assert np.isfinite(out.pred).all(), "non-finite values in output"
                vis = cv2.applyColorMap(cv2.normalize(out.pred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                                        cv2.COLORMAP_INFERNO)
                write_bgr(vis_dir / f"{key}_{res_name}.png",
                            np.concatenate([cv2.cvtColor(im, cv2.COLOR_RGB2BGR), vis], axis=0))
            except torch.cuda.OutOfMemoryError:
                status, times = "OOM", [float("nan")]
            except Exception as e:
                status, times = f"error: {e!r}", [float("nan")]
            rows.append(dict(
                config=key, resolution=res_name, status=status, n_images=len(times),
                median_s=float(np.median(times)), peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30,
                params_m=model.num_params() / 1e6, load_s=load_s,
                focal_px=getattr(out, "focal_px", None) if status == "ok" else None,
            ))
            print(f"   {res_name}: {status}, median {rows[-1]['median_s']:.3f}s, "
                  f"peak {rows[-1]['peak_vram_gb']:.2f} GB", flush=True)
        del model
        gc.collect()

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out_csv = RESULTS / "smoke_test.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nGPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | {platform.platform()}")
    print(df.to_string(index=False))
    print(f"saved {out_csv}")


if __name__ == "__main__":
    main()
