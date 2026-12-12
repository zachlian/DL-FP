"""Qualitative figures for the slides: side-by-side depth maps with error maps, corruption examples,
failure cases. Uses the saved predictions (no inference), except the ETH3D failure case, which runs
Depth Pro on two ETH3D images (GPU, ~1 min; cached in outputs/qual_cache/).

    python scripts/make_qualitative.py              # all figures
    python scripts/make_qualitative.py --no-eth3d   # skip the ETH3D figure (GPU busy)

Figures (outputs/figures/, .png + .pdf)
  qual_clean_<ds>         2 test images: RGB, GT, the three models (LS-aligned depth) + per-pixel AbsRel
  qual_corruptions_<ds>   one image: clean + 5 corruptions at severity 5, input and the three models
  qual_worst_<ds>         each model's worst clean test image (highest AbsRel)
  qual_failure_eth3d      Depth Pro metric scale on ETH3D: indoor image vs outdoor facade (scale ~4x off)

Image choice is automatic and fixed: the "typical" image has the median mean-AbsRel over the three
models, the "hard" one the 90th percentile. Depth is drawn as inverse depth (near = bright), with one
colour range per image taken from the GT (2-98 %), so all panels of a row are comparable.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.align import NATIVE_MODE, align  # noqa: E402
from src.configs import build_from_config, output_space  # noqa: E402
from src.corruptions import CORRUPTIONS, LABEL, corrupt  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402

MODELS = {"dav2_vitl": "DA V2-L", "depthpro_fp16": "Depth Pro", "marigold_v1-1_s4_e1": "Marigold 4-step"}
DS_NAME = {"nyuv2": "NYUv2", "kitti": "KITTI", "eth3d": "ETH3D"}
DEPTH_CMAP, ERR_CMAP, ERR_MAX = "magma", "Reds", 0.3
INK, INK2, BG = "#191919", "#666666", "#efefef"
FIG = OUTPUTS / "figures"
ETH3D_EXAMPLES = {22: "indoor (office)", 97: "outdoor (facade)"}  # median LS scale of their scene


def protocol(cfg: str) -> str:
    space = output_space(cfg)
    return "ls_depth" if space == "metric_depth" else NATIVE_MODE[space]


def per_image_absrel(ds: str) -> pd.DataFrame:
    cols = {}
    for cfg in MODELS:
        d = pd.read_csv(RESULTS / "runs" / cfg / ds / "per_image.csv")
        cols[cfg] = d[d["align"] == protocol(cfg)].set_index("idx")["abs_rel"]
    return pd.DataFrame(cols)


def pick(ds: str, q: float) -> int:
    m = per_image_absrel(ds).mean(axis=1)
    return int((m - m.quantile(q)).abs().idxmin())


def load_pred(run: str, ds: str, i: int, shape) -> np.ndarray:
    p = np.load(OUTPUTS / "preds" / run / ds / f"{i:04d}.npy").astype(np.float32)
    if p.shape != shape:
        p = cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def aligned(cfg: str, pred, s, ds_obj, max_res=None):
    depth, _, _ = align(pred, output_space(cfg), s.depth, s.mask, protocol(cfg), ds_obj.min_depth,
                        ds_obj.max_depth, max_res)
    return depth, compute_metrics(depth, s.depth, s.mask)


class Painter:
    """Draws depth / GT / error panels with one colour range per image."""

    def __init__(self, s, sparse: bool):
        self.s, self.sparse = s, sparse
        inv = 1.0 / s.depth[s.mask]
        self.vmin, self.vmax = np.percentile(inv, [2, 98])

    def _spread(self, img, valid):
        """Sparse LiDAR: dilate the points so they are visible; NaN where no data."""
        out = np.where(valid, img, np.nan).astype(np.float32)
        if not self.sparse:
            return out
        k = np.ones((5, 5), np.uint8)
        filled = cv2.dilate(np.nan_to_num(out, nan=-1e9), k)
        has = cv2.dilate(valid.astype(np.uint8), k).astype(bool)
        return np.where(has, filled, np.nan)

    def rgb(self, ax, img, title=""):
        ax.imshow(img)
        self._finish(ax, title)

    def depth(self, ax, depth, title=""):
        ax.imshow(1.0 / np.clip(depth, 1e-3, None), cmap=DEPTH_CMAP, vmin=self.vmin, vmax=self.vmax)
        self._finish(ax, title)

    def gt(self, ax, title="GT"):
        inv = np.zeros_like(self.s.depth)
        inv[self.s.mask] = 1.0 / self.s.depth[self.s.mask]
        ax.set_facecolor(BG)
        ax.imshow(self._spread(inv, self.s.mask), cmap=DEPTH_CMAP, vmin=self.vmin, vmax=self.vmax)
        self._finish(ax, title)

    def error(self, ax, depth, title=""):
        err = np.zeros_like(self.s.depth)
        m = self.s.mask
        err[m] = np.abs(depth[m] - self.s.depth[m]) / self.s.depth[m]
        ax.set_facecolor(BG)
        ax.imshow(self._spread(err, m), cmap=ERR_CMAP, vmin=0, vmax=ERR_MAX)
        self._finish(ax, title)

    @staticmethod
    def _finish(ax, title):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if title:
            ax.set_title(title, fontsize=8.5, color=INK, pad=3)


def blank(ax):
    ax.axis("off")


def colorbars(fig, err=True):
    """Two small legends at the bottom: depth (near-far) and per-pixel AbsRel."""
    cax = fig.add_axes([0.13, 0.035, 0.3, 0.012])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=DEPTH_CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1], labels=["far", "near"])
    cb.ax.tick_params(labelsize=7.5, colors=INK2, length=0)
    cb.outline.set_visible(False)
    if err:
        cax = fig.add_axes([0.57, 0.035, 0.3, 0.012])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=ERR_CMAP, norm=plt.Normalize(0, ERR_MAX)),
                          cax=cax, orientation="horizontal")
        cb.set_ticks([0, 0.1, 0.2, 0.3], labels=["0", "0.1", "0.2", "≥ 0.3"])
        cb.ax.tick_params(labelsize=7.5, colors=INK2, length=0)
        cb.outline.set_visible(False)
        cb.set_label("per-pixel AbsRel", fontsize=7.5, color=INK2)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG / name}.png")


# ------------------------------------------------------------------ clean side by side
def fig_clean(ds: str):
    d = build_dataset(ds)
    picks = [("typical", pick(ds, 0.5)), ("hard", pick(ds, 0.9))]
    sparse = ds == "kitti"
    if ds == "nyuv2":  # per image: depth row (RGB, GT, 3 models) + error row
        fig, axes = plt.subplots(4, 5, figsize=(12, 7.6), gridspec_kw=dict(hspace=0.22, wspace=0.04))
        for r, (tag, i) in enumerate(picks):
            s = d[i]
            p = Painter(s, sparse)
            p.rgb(axes[2 * r, 0], s.rgb, f"RGB ({tag}, #{i})")
            p.gt(axes[2 * r, 1])
            blank(axes[2 * r + 1, 0])
            blank(axes[2 * r + 1, 1])
            for k, (cfg, name) in enumerate(MODELS.items()):
                depth, m = aligned(cfg, load_pred(cfg, ds, i, s.depth.shape), s, d)
                p.depth(axes[2 * r, k + 2], depth, name)
                p.error(axes[2 * r + 1, k + 2], depth, f"AbsRel {m['abs_rel']:.3f}")
    else:  # KITTI is wide: per image 4 rows x 2 columns [RGB | GT], [depth | error] per model
        fig, axes = plt.subplots(4, 4, figsize=(14, 4.6), gridspec_kw=dict(hspace=0.3, wspace=0.03))
        for c, (tag, i) in enumerate(picks):
            s = d[i]
            p = Painter(s, sparse)
            p.rgb(axes[0, 2 * c], s.rgb, f"RGB ({tag}, #{i})")
            p.gt(axes[0, 2 * c + 1], "GT (LiDAR, dilated)")
            for k, (cfg, name) in enumerate(MODELS.items()):
                depth, m = aligned(cfg, load_pred(cfg, ds, i, s.depth.shape), s, d)
                p.depth(axes[k + 1, 2 * c], depth, name)
                p.error(axes[k + 1, 2 * c + 1], depth, f"{name}: AbsRel {m['abs_rel']:.3f}")
    d.close()
    fig.suptitle(f"{DS_NAME[ds]}: predictions after the benchmark alignment and per-pixel error",
                 fontsize=12, color=INK, x=0.125, ha="left", y=0.97)
    colorbars(fig)
    save(fig, f"qual_clean_{ds}")


# ------------------------------------------------------------------ corruptions
def fig_corruptions(ds: str, sev: int = 5):
    d = build_dataset(ds)
    i = pick(ds, 0.5)
    s = d[i]
    p = Painter(s, ds == "kitti")
    conds = ["clean"] + CORRUPTIONS
    rows = ["input"] + list(MODELS)
    if ds == "nyuv2":
        fig, axes = plt.subplots(len(rows), len(conds), figsize=(12, 6.9),
                                 gridspec_kw=dict(hspace=0.25, wspace=0.04))
        ax_at = lambda r, c: axes[r, c]  # noqa: E731
    else:
        fig, axes = plt.subplots(len(conds), len(rows), figsize=(14, 5.6),
                                 gridspec_kw=dict(hspace=0.3, wspace=0.03))
        ax_at = lambda r, c: axes[c, r]  # noqa: E731
    for c, cond in enumerate(conds):
        rgb = s.rgb if cond == "clean" else corrupt(s.rgb, cond, sev, s.id)
        label = "clean" if cond == "clean" else f"{LABEL[cond]} s{sev}"
        p.rgb(ax_at(0, c), rgb, label)
        for r, (cfg, name) in enumerate(MODELS.items(), start=1):
            run = cfg if cond == "clean" else f"{cfg}_{cond}-s{sev}_savepred"
            depth, m = aligned(cfg, load_pred(run, ds, i, s.depth.shape), s, d)
            p.depth(ax_at(r, c), depth, f"{name}  {m['abs_rel']:.3f}")
    d.close()
    fig.suptitle(f"{DS_NAME[ds]} image #{i} under each corruption (severity {sev}); panel title = model, AbsRel",
                 fontsize=12, color=INK, x=0.125, ha="left", y=0.98)
    colorbars(fig, err=False)
    save(fig, f"qual_corruptions_{ds}")


# ------------------------------------------------------------------ worst cases
def fig_worst(ds: str):
    d = build_dataset(ds)
    a = per_image_absrel(ds)
    nyu = ds == "nyuv2"
    fig, axes = plt.subplots(len(MODELS), 4, figsize=(10, 6.4) if nyu else (14, 3.6),
                             gridspec_kw=dict(hspace=0.25, wspace=0.04 if nyu else 0.03))
    for r, (cfg, name) in enumerate(MODELS.items()):
        i = int(a[cfg].idxmax())
        s = d[i]
        p = Painter(s, not nyu)
        depth, m = aligned(cfg, load_pred(cfg, ds, i, s.depth.shape), s, d)
        p.rgb(axes[r, 0], s.rgb, f"{name}: worst image #{i}")
        p.gt(axes[r, 1])
        p.depth(axes[r, 2], depth, f"{name} (aligned)")
        p.error(axes[r, 3], depth, f"AbsRel {m['abs_rel']:.3f} (mean {a[cfg].mean():.3f})")
    d.close()
    fig.suptitle(f"{DS_NAME[ds]}: each model's worst clean test image", fontsize=12, color=INK,
                 x=0.125, ha="left", y=0.98)
    colorbars(fig)
    save(fig, f"qual_worst_{ds}")


# ------------------------------------------------------------------ ETH3D scale failure
def fig_eth3d():
    cache = OUTPUTS / "qual_cache"
    cache.mkdir(parents=True, exist_ok=True)
    d = build_dataset("eth3d")
    model = None
    fig, axes = plt.subplots(len(ETH3D_EXAMPLES), 4, figsize=(12, 4.6), gridspec_kw=dict(hspace=0.2, wspace=0.04))
    for r, (i, tag) in enumerate(ETH3D_EXAMPLES.items()):
        s = d[i]
        f = cache / f"eth3d_depthpro_{i:04d}.npy"
        if not f.exists():
            model = model or build_from_config("depthpro_fp16", "eth3d")
            np.save(f, model.predict(s.rgb).pred.astype(np.float16))
        pred = np.load(f).astype(np.float32)
        raw = np.clip(pred, d.min_depth, None)
        m_raw = compute_metrics(raw, s.depth, s.mask)
        ls, m_ls = aligned("depthpro_fp16", pred, s, d, max_res=1024)
        scale = np.median(s.depth[s.mask] / raw[s.mask])
        small = lambda x, interp=cv2.INTER_AREA: cv2.resize(x, (756, 504), interpolation=interp)  # noqa: E731
        s_small = type(s)(s.id, small(s.rgb), small(s.depth, cv2.INTER_NEAREST),
                          small(s.mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool), None)
        p = Painter(s_small, sparse=False)
        p.rgb(axes[r, 0], s_small.rgb, f"{tag}, #{i}")
        p.gt(axes[r, 1], "GT (laser scan)")
        p.depth(axes[r, 2], small(raw), f"Depth Pro metric: δ1 {m_raw['delta1']:.2f}, GT/pred ×{scale:.2f}")
        p.depth(axes[r, 3], small(ls), f"Depth Pro LS-aligned: δ1 {m_ls['delta1']:.2f}")
    d.close()
    fig.suptitle("ETH3D: Depth Pro's metric scale fails outdoors, its relative structure does not",
                 fontsize=12, color=INK, x=0.125, ha="left", y=0.99)
    colorbars(fig, err=False)
    save(fig, "qual_failure_eth3d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eth3d", action="store_true", help="skip the ETH3D figure (needs the GPU once)")
    args = ap.parse_args()
    for ds in ("nyuv2", "kitti"):
        fig_clean(ds)
        fig_corruptions(ds)
        fig_worst(ds)
    if not args.no_eth3d:
        fig_eth3d()


if __name__ == "__main__":
    main()
