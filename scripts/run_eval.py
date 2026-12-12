"""Run one model config on one test set and score every image under every alignment mode.

    python scripts/run_eval.py --config dav2_vitl --dataset nyuv2
    python scripts/run_eval.py --config marigold_v1-0_s50_e10 --dataset kitti     # resumable
    python scripts/run_eval.py --config dav2_vitl --dataset nyuv2 --from-pred     # re-score saved preds
    python scripts/run_eval.py --config dav2_vitl --dataset nyuv2 --corruption fog --severity 3   # Phase 4

Outputs
  results/runs/<run>/<dataset>/per_image.csv   one row per (image, alignment mode); appended as
                                               we go, so an interrupted run resumes where it stopped
  results/runs/<run>/<dataset>/summary.csv     mean over images per alignment mode
  results/runs/<run>/<dataset>/meta.json       settings, hardware, latency, peak VRAM
  outputs/preds/<run>/<dataset>/NNNN.npy       raw prediction (float16), for re-scoring / figures

<run> is the config key, plus "_gtfocal" when the true focal length is given to the model, plus
"_<corruption>-s<severity>" for a corrupted test set (src/corruptions.py; the clean run is severity 0).
Corrupted images are generated on the fly with a per-image seed, so all models see the same pixels;
predictions of corrupted runs are saved only for every 100th image (figures).
Latency is measured per image with CUDA sync (model only, not the corruption); the first image is a
warm-up and is excluded from the latency statistics (its metrics are kept).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.align import NATIVE_MODE, align, modes_for  # noqa: E402
from src.configs import CONFIGS, build_from_config, config_kwargs  # noqa: E402
from src.corruptions import CORRUPTIONS, corrupt  # noqa: E402
from src.datasets import DATASETS, build_dataset  # noqa: E402
from src.metrics import METRICS, compute_metrics  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402

# Marigold aligns ETH3D at <= 1024 px (memory); metrics are still computed at full resolution
ALIGN_MAX_RES = {"eth3d": 1024}
# model output space per wrapper, needed when re-scoring saved predictions without loading the model
SPACE = {"dav2": "disparity", "marigold": "depth", "depthpro": "metric_depth"}
# corrupted runs keep the prediction of every N-th image only (qualitative figures)
CORRUPT_SAVE_EVERY = 100


def output_space(config: str) -> str:
    name, kwargs = config_kwargs(config)
    if name == "dav2" and kwargs.get("metric"):
        return "metric_depth"
    return SPACE[name]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("align")[METRICS].mean()
    s.insert(0, "n_images", df.groupby("align").size())
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="first N images only (debugging)")
    ap.add_argument("--gt-focal", action="store_true", help="give the true focal length (Depth Pro)")
    ap.add_argument("--from-pred", action="store_true", help="re-score saved predictions, no inference")
    ap.add_argument("--save-pred", choices=["auto", "yes", "no"], default="auto",
                    help="auto: save for NYUv2 / KITTI, not for ETH3D (6048x4032, ~50 MB per image)")
    ap.add_argument("--depth-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="override the dataset depth range (GT mask and prediction clip), e.g. Depth Pro's "
                         "ETH3D protocol 0.1 200; adds _rangeMIN-MAX to the run name")
    ap.add_argument("--corruption", choices=CORRUPTIONS, default=None,
                    help="corrupt every input image (Phase 4 robustness); needs --severity")
    ap.add_argument("--severity", type=int, choices=range(1, 6), default=None, help="corruption severity 1..5")
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. _limit20")
    args = ap.parse_args()
    if (args.corruption is None) != (args.severity is None):
        ap.error("--corruption and --severity go together")

    run = args.config + ("_gtfocal" if args.gt_focal else "")
    if args.depth_range:
        run += f"_range{args.depth_range[0]:g}-{args.depth_range[1]:g}"
    if args.corruption:
        run += f"_{args.corruption}-s{args.severity}"
    run += args.tag
    out_dir = RESULTS / "runs" / run / args.dataset
    pred_dir = OUTPUTS / "preds" / run / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    save_pred = args.save_pred == "yes" or (args.save_pred == "auto" and args.dataset != "eth3d")
    save_every = CORRUPT_SAVE_EVERY if args.corruption and args.save_pred == "auto" else 1
    if args.from_pred and save_every > 1:
        ap.error(f"corrupted runs store only every {save_every}th prediction; re-run with --save-pred yes")
    if save_pred:
        pred_dir.mkdir(parents=True, exist_ok=True)

    ds = build_dataset(args.dataset, limit=args.limit)
    if args.depth_range:
        ds.min_depth, ds.max_depth = args.depth_range
    space = output_space(args.config)
    modes = modes_for(space)

    csv_path = out_dir / "per_image.csv"
    done = set()
    if csv_path.exists() and not args.from_pred:
        done = set(pd.read_csv(csv_path)["idx"].unique())
        print(f"resuming: {len(done)} / {len(ds)} images already scored", flush=True)
    elif csv_path.exists():
        csv_path.unlink()  # re-scoring rewrites the file

    model = None
    if not args.from_pred and len(done) < len(ds):
        torch.cuda.reset_peak_memory_stats()
        model = build_from_config(args.config, args.dataset)

    first = True
    for i in tqdm(range(len(ds)), desc=f"{run} / {args.dataset}"):
        if i in done:
            continue
        s = ds[i]
        if args.depth_range:  # GT outside the overridden range is not scored
            s.mask &= (s.depth >= ds.min_depth) & (s.depth <= ds.max_depth)
        focal_pred, latency = float("nan"), float("nan")
        if args.from_pred:
            pred = np.load(pred_dir / f"{i:04d}.npy").astype(np.float32)
        else:
            rgb = corrupt(s.rgb, args.corruption, args.severity, s.id) if args.corruption else s.rgb
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.predict(rgb, focal_px=s.focal_px if args.gt_focal else None)
            torch.cuda.synchronize()
            latency = time.perf_counter() - t0
            pred = out.pred
            if out.focal_px is not None:
                focal_pred = out.focal_px
            if save_pred and i % save_every == 0:
                np.save(pred_dir / f"{i:04d}.npy", pred.astype(np.float16))
        if pred.shape != s.depth.shape:
            pred = cv2.resize(pred, (s.depth.shape[1], s.depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        if not np.isfinite(pred).all():
            print(f"warning: non-finite values in prediction {i} ({s.id})", flush=True)
            pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

        rows = []
        for mode in modes:
            depth, scale, shift = align(pred, space, s.depth, s.mask, mode, ds.min_depth, ds.max_depth,
                                        ALIGN_MAX_RES.get(args.dataset))
            rows.append(dict(idx=i, id=s.id, align=mode, native=mode == NATIVE_MODE[space],
                             **compute_metrics(depth, s.depth, s.mask), scale=scale, shift=shift,
                             n_valid=int(s.mask.sum()),
                             latency_s=float("nan") if first else latency,
                             focal_gt=s.focal_px, focal_pred=focal_pred))
        first = False
        pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
    ds.close()

    df = pd.read_csv(csv_path)
    summary = summarize(df)
    summary.to_csv(out_dir / "summary.csv", index=False)

    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(config=args.config, run=run, dataset=args.dataset, space=space,
                native_align=NATIVE_MODE[space], kwargs=config_kwargs(args.config, args.dataset)[1],
                n_images=int(df["idx"].nunique()), n_dataset=len(ds), limit=args.limit,
                gt_focal=args.gt_focal, depth_range=[ds.min_depth, ds.max_depth],
                corruption=args.corruption, severity=args.severity or 0)
    lat = df.drop_duplicates("idx")["latency_s"].dropna()
    if model is not None:
        meta.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, platform=platform.platform(),
                    peak_vram_gb=max(meta.get("peak_vram_gb", 0), torch.cuda.max_memory_allocated() / 2**30),
                    params_m=model.num_params() / 1e6)
    if len(lat):
        meta.update(latency_median_s=float(lat.median()), latency_mean_s=float(lat.mean()))
    meta_path.write_text(json.dumps(meta, indent=2))

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
