"""Phase 5: A1 / A2 / B2 per-image analysis from saved predictions (CPU only, no inference).

    python scripts/run_analysis.py                       # all datasets, every condition with complete preds
    python scripts/run_analysis.py --dataset nyuv2 --limit 20 --out results/analysis_test   # quick test

Conditions: "clean" (Phase 2-3 runs) and "<corruption>-s<N>" (runs of scripts/run_phase5.sh, which
saved every prediction; run name <config>_<corruption>-s<N>_savepred). A condition is analysed only
when all three models have complete predictions for it.

Output: <out>/<dataset>/<condition>.csv, long format, one row per (image, model, level):
  A1/A2 rows: model = config key, level = raw | gtfocal | median | ls | mono (src/analysis.py)
  B2 rows:    model = b2:<relative config>, level = b2 (anchor: Depth Pro as is) |
              b2_gtfocal (anchor: Depth Pro with the true focal length); fitted inside the Eigen crop
An existing complete file is skipped; an incomplete one (interrupted) is redone.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.align import NATIVE_MODE  # noqa: E402
from src.analysis import cross_align, decompose  # noqa: E402
from src.configs import output_space  # noqa: E402
from src.corruptions import CORRUPTIONS  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402

MODELS = ["dav2_vitl", "depthpro_fp16", "marigold_v1-1_s4_e1"]  # the Phase 4 robustness models
ANCHOR = "depthpro_fp16"
RELATIVE = ["dav2_vitl", "marigold_v1-1_s4_e1"]
DATASETS = ["nyuv2", "kitti"]  # ETH3D predictions were not saved (6048x4032); A2 on ETH3D uses run CSVs


def run_name(cfg: str, cond: str) -> str:
    return cfg if cond == "clean" else f"{cfg}_{cond}_savepred"


def protocol(cfg: str) -> str:
    space = output_space(cfg)
    return "ls_depth" if space == "metric_depth" else NATIVE_MODE[space]


def complete(run: str, ds: str) -> bool:
    meta = RESULTS / "runs" / run / ds / "meta.json"
    if not meta.exists():
        return False
    m = json.loads(meta.read_text())
    pred_dir = OUTPUTS / "preds" / run / ds
    return m["n_images"] == m["n_dataset"] and len(list(pred_dir.glob("*.npy"))) == m["n_dataset"]


def focal_table(run: str, ds: str) -> dict[int, float]:
    df = pd.read_csv(RESULTS / "runs" / run / ds / "per_image.csv")
    return df.drop_duplicates("idx").set_index("idx")["focal_pred"].to_dict()


# ---- worker (one dataset handle per process) ----
_W: dict = {}


def _init(ds_name: str, limit, conds: list[str], focal: dict):
    _W.update(ds=build_dataset(ds_name, limit=limit), name=ds_name, conds=conds, focal=focal)


def _load(cfg: str, cond: str, i: int, shape) -> np.ndarray:
    p = np.load(OUTPUTS / "preds" / run_name(cfg, cond) / _W["name"] / f"{i:04d}.npy").astype(np.float32)
    if p.shape != shape:
        p = cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def _process(i: int) -> dict[str, list[dict]]:
    ds, name = _W["ds"], _W["name"]
    s = ds[i]
    lo, hi = ds.min_depth, ds.max_depth
    out = {}
    for cond in _W["conds"]:
        preds = {cfg: _load(cfg, cond, i, s.depth.shape) for cfg in MODELS}
        rows = []
        for cfg in MODELS:
            fp = _W["focal"][cond].get(i) if cfg == ANCHOR else None
            for r in decompose(preds[cfg], output_space(cfg), protocol(cfg), s.depth, s.mask, lo, hi,
                               name, focal_gt=s.focal_px if cfg == ANCHOR else None, focal_pred=fp):
                rows.append(dict(model=cfg, **r))
        region = ds.eval_region(s.depth.shape)
        anchors = {"b2": preds[ANCHOR]}
        fp = _W["focal"][cond].get(i)
        if s.focal_px and fp and np.isfinite(fp):
            anchors["b2_gtfocal"] = preds[ANCHOR] * (s.focal_px / fp)
        for rel in RELATIVE:
            for level, anchor in anchors.items():
                rows.append(dict(model=f"b2:{rel}", level=level,
                                 **cross_align(preds[rel], output_space(rel), protocol(rel), anchor,
                                               region, s.depth, s.mask, lo, hi)))
        for r in rows:
            r.update(idx=i, cond=cond)
        out[cond] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    ap.add_argument("--limit", type=int, default=None, help="first N images only (testing)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=RESULTS / "analysis")
    args = ap.parse_args()

    for ds_name in args.dataset:
        out_dir = args.out / ds_name
        out_dir.mkdir(parents=True, exist_ok=True)
        n = len(build_dataset(ds_name, limit=args.limit))
        conds = ["clean"] + [f"{c}-s{s}" for s in sorted(args.severities, reverse=True) for c in CORRUPTIONS]
        todo, focal = [], {}
        for cond in conds:
            if not all(complete(run_name(cfg, cond), ds_name) for cfg in MODELS):
                print(f"{ds_name} {cond}: predictions not complete, skipped")
                continue
            f = out_dir / f"{cond}.csv"
            if f.exists() and pd.read_csv(f, usecols=["idx"])["idx"].nunique() == n:
                continue
            todo.append(cond)
            focal[cond] = focal_table(run_name(ANCHOR, cond), ds_name)
        if not todo:
            print(f"{ds_name}: nothing to do")
            continue
        print(f"{ds_name}: {len(todo)} conditions x {n} images: {todo}", flush=True)
        buf: dict[str, list[dict]] = {c: [] for c in todo}
        with Pool(args.workers, initializer=_init, initargs=(ds_name, args.limit, todo, focal)) as pool:
            for res in tqdm(pool.imap_unordered(_process, range(n), chunksize=4), total=n, desc=ds_name):
                for cond, rows in res.items():
                    buf[cond].extend(rows)
        for cond, rows in buf.items():
            df = pd.DataFrame(rows).sort_values(["idx", "model", "level"])
            df.insert(0, "dataset", ds_name)
            df.to_csv(out_dir / f"{cond}.csv", index=False)
        print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
