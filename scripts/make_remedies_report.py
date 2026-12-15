"""Tables and figure for the two robustness remedies (runs: bash scripts/run_remedies.sh).

    python scripts/make_remedies_report.py

Outputs
  results/downscale_remedy.md            0.5x input vs original input, DA V2-L and Depth Pro
  results/ac_vs_dav2s.md                 DepthAnything-AC-S vs DA V2-S
  outputs/figures/downscale_remedy.png / .pdf

Every comparison is paired (same images, same corrupted pixels). The 95 % interval is a percentile
bootstrap that resamples whole scenes (NYUv2 scene folder, KITTI drive), because frames of one scene
are correlated. Unfinished runs are skipped, so this can be run while the sweep runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corruptions import CORRUPTIONS, LABEL, SEVERITIES  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402

BOOT, SEED = 10000, 0
DATASETS = {"nyuv2": "NYUv2", "kitti": "KITTI"}
CLEAN = (None, 0)
HALF_MODELS = {"dav2_vitl": ("DA V2-L", "#257de0"), "depthpro_fp16": ("Depth Pro", "#f47230")}
HALF_CONDS = [CLEAN] + [(c, s) for c in ("gaussian_noise", "jpeg_compression", "defocus_blur", "fog") for s in (3, 5)]
AC_CONDS = [CLEAN] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]


def cond_name(cond) -> str:
    return "Clean" if cond[0] is None else f"{LABEL[cond[0]]} s{cond[1]}"


def load(config: str, ds: str, cond, align: str | None = None) -> pd.DataFrame | None:
    """Per-image rows of a finished run (protocol alignment by default), indexed by image id."""
    run = config if cond[0] is None else f"{config}_{cond[0]}-s{cond[1]}"
    d = RESULTS / "runs" / run / ds
    if not (d / "meta.json").exists():
        return None
    meta = json.loads((d / "meta.json").read_text())
    if meta["n_images"] != meta["n_dataset"] or meta.get("limit"):
        return None
    if align is None:
        align = "ls_depth" if meta["space"] == "metric_depth" else meta["native_align"]
    df = pd.read_csv(d / "per_image.csv")
    return df[df["align"] == align].set_index("id").sort_index()


def scene_sums(ids: pd.Index, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes, uniq = pd.factorize(ids.str.split("/").str[1])  # scene folder / drive
    sums = np.zeros((len(uniq), x.shape[1]))
    np.add.at(sums, codes, x)
    return sums, np.bincount(codes)


def boot_means(ids: pd.Index, x: np.ndarray) -> np.ndarray:
    """Scene bootstrap of the image means of every column of x -> (BOOT, columns)."""
    sums, n = scene_sums(ids, x)
    draw = np.random.default_rng(SEED).integers(0, len(n), size=(BOOT, len(n)))
    return sums[draw].sum(1) / n[draw].sum(1)[:, None]


def interval(samples: np.ndarray) -> tuple[float, float]:
    return tuple(np.percentile(samples, [2.5, 97.5]))


def verdict(ci, better: str, worse: str, lower_is_better: bool = True) -> str:
    if ci[0] <= 0 <= ci[1]:
        return "n.s."
    return better if (ci[1] < 0) == lower_is_better else worse


def compare(new: pd.DataFrame, old: pd.DataFrame, metric: str = "abs_rel") -> dict:
    if not new.index.equals(old.index):
        raise ValueError("runs do not cover the same images")
    d = (new[metric] - old[metric]).to_numpy()
    return dict(new=new[metric].mean(), old=old[metric].mean(), diff=d.mean(),
                ci=interval(boot_means(new.index, d[:, None])[:, 0]))


def ci_str(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


# ---------------------------------------------------------------- 0.5x input
def half_tables() -> tuple[list[str], list[dict]]:
    md, points = [], []
    for ds, ds_name in DATASETS.items():
        for cfg, (name, _) in HALF_MODELS.items():
            clean_old = load(cfg, ds, CLEAN)
            lines = []
            for cond in HALF_CONDS:
                old, new = load(cfg, ds, cond), load(f"{cfg}_half", ds, cond)
                if old is None or new is None:
                    continue
                r, d1 = compare(new, old), compare(new, old, "delta1")
                rise = r["old"] - clean_old["abs_rel"].mean()
                rec = "–" if cond == CLEAN else f"{-100 * r['diff'] / rise:+.0f}%"
                lines.append(f"| {cond_name(cond)} | {r['old']:.3f} | {r['new']:.3f} | {r['diff']:+.3f} | {ci_str(r['ci'])} "
                             f"| {verdict(r['ci'], '**better**', '**worse**')} | {rec} | {d1['old']:.3f} → {d1['new']:.3f} |")
                points.append(dict(ds=ds, cfg=cfg, cond=cond, **r))
            if lines:
                md += [f"### {ds_name}, {name}", "",
                       "| Condition | AbsRel original | AbsRel 0.5x | Difference | 95 % CI (scenes) | 0.5x is | Loss recovered | δ1 |",
                       "|---|---|---|---|---|---|---|---|", *lines, ""]
    return md, points


def half_metric_table() -> list[str]:
    lines = []
    for ds, ds_name in DATASETS.items():
        for cond in HALF_CONDS:
            old, new = load("depthpro_fp16", ds, cond, "raw"), load("depthpro_fp16_half", ds, cond, "raw")
            if old is None or new is None:
                continue
            r = compare(new, old)
            f = [(x["focal_pred"] / x["focal_gt"]).median() for x in (old, new)]
            lines.append(f"| {ds_name} | {cond_name(cond)} | {r['old']:.3f} | {r['new']:.3f} | {r['diff']:+.3f} | {ci_str(r['ci'])} "
                         f"| {verdict(r['ci'], '**better**', '**worse**')} | {f[0]:.2f} → {f[1]:.2f} |")
    return ["| Dataset | Condition | Raw AbsRel original | Raw AbsRel 0.5x | Difference | 95 % CI (scenes) | 0.5x is | Median f_pred / f_gt |",
            "|---|---|---|---|---|---|---|---|", *lines, ""]


def plot_half(points: list[dict], out: Path):
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    fig, axes = plt.subplots(len(DATASETS), len(HALF_MODELS), figsize=(10, 7), sharey=True, sharex="row")
    y = {c: len(HALF_CONDS) - 1 - i for i, c in enumerate(HALF_CONDS)}
    for i, (ds, ds_name) in enumerate(DATASETS.items()):
        for j, (cfg, (name, color)) in enumerate(HALF_MODELS.items()):
            ax = axes[i, j]
            for p in (p for p in points if p["ds"] == ds and p["cfg"] == cfg):
                yy, sig = y[p["cond"]], not p["ci"][0] <= 0 <= p["ci"][1]
                ax.plot([p["old"], p["new"]], [yy, yy], color=color, lw=2, alpha=0.45, zorder=2)
                ax.plot(p["old"], yy, "o", ms=8, mfc="white", mec=color, mew=1.8, zorder=3)
                ax.plot(p["new"], yy, "o", ms=8, mfc=color, mec="white", mew=1.2, zorder=4)
                ax.annotate(f"{p['diff']:+.3f}" + ("" if sig else " n.s."), (max(p["old"], p["new"]), yy),
                            xytext=(9, 0), textcoords="offset points", va="center", fontsize=8, color=muted)
            ax.set_title(f"{ds_name}, {name}", fontsize=10.5, color=ink, loc="left")
            ax.set_yticks(list(y.values()), [cond_name(c) for c in y])
            ax.margins(x=0.16)
            ax.grid(True, axis="x", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            ax.tick_params(colors=muted, labelsize=8.5, length=0, labelbottom=True)
            if i == len(DATASETS) - 1:
                ax.set_xlabel("AbsRel (lower is better)", fontsize=9, color=muted)
    keys = [plt.Line2D([], [], ls="", marker="o", ms=8, mfc=f, mec=muted, mew=1.6) for f in ("white", muted)]
    fig.legend(keys, ["original input", "input shrunk to 0.5x"], frameon=False, fontsize=9, ncol=2,
               loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Shrinking the corrupted input before the model", fontsize=12, color=ink, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Protocol alignment (DA V2 LS in disparity, Depth Pro LS in depth). Labels: change in AbsRel; "
             "n.s. = 95 % scene-bootstrap interval contains 0.", fontsize=7.5, color=muted)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(out.with_suffix(ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- AC-S vs DA V2-S
def mrr(m: np.ndarray) -> np.ndarray:
    """RoboDepth mRR from means ordered (abs_rel, delta1) x AC_CONDS in the last axis."""
    dee = (m[..., 0::2] - m[..., 1::2] + 1) / 2
    per_c = dee[..., 1:].reshape(*dee.shape[:-1], len(CORRUPTIONS), len(SEVERITIES)).mean(-1)
    return ((1 - per_c) / (1 - dee[..., :1])).mean(-1)


def ac_tables() -> tuple[list[str], list[str]]:
    overview, detail = [], []
    for ds, ds_name in DATASETS.items():
        lines, stacks = [], {"dav2_vits": [], "dav2_ac_vits": []}
        for cond in AC_CONDS:
            old, new = load("dav2_vits", ds, cond), load("dav2_ac_vits", ds, cond)
            if old is None or new is None:
                continue
            r, d1 = compare(new, old), compare(new, old, "delta1")
            lines.append(f"| {cond_name(cond)} | {r['old']:.3f} | {r['new']:.3f} | {r['diff']:+.3f} | {ci_str(r['ci'])} "
                         f"| {verdict(r['ci'], '**better**', '**worse**')} | {d1['old']:.3f} → {d1['new']:.3f} |")
            for k, df in (("dav2_vits", old), ("dav2_ac_vits", new)):
                stacks[k] += [df["abs_rel"].to_numpy(), df["delta1"].to_numpy()]
                ids = df.index
        if lines:
            detail += [f"### {ds_name}", "",
                       "| Condition | DA V2-S AbsRel | AC-S AbsRel | AC-S − V2-S | 95 % CI (scenes) | AC-S is | δ1 V2-S → AC-S |",
                       "|---|---|---|---|---|---|---|", *lines, ""]
        if len(lines) == len(AC_CONDS):
            x = np.stack(stacks["dav2_vits"] + stacks["dav2_ac_vits"], axis=1)
            k = 2 * len(AC_CONDS)
            m, b = x.mean(0), boot_means(ids, x)
            ci = interval(mrr(b[:, k:]) - mrr(b[:, :k]))
            for name, s in (("DA V2-S", m[:k]), ("DepthAnything-AC-S", m[k:])):
                last = "– | –" if name == "DA V2-S" else (f"{mrr(m[k:]) - mrr(m[:k]):+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                                                         f"{verdict(ci, '**better**', '**worse**', lower_is_better=False)}")
                overview.append(f"| {ds_name} | {name} | {s[0]:.3f} | {s[2::2].mean():.3f} | {s[1]:.3f} | {s[3::2].mean():.3f} "
                                f"| {mrr(s):.3f} | {last} |")
    if overview:
        overview = ["| Dataset | Model | Clean AbsRel | Corrupted AbsRel | Clean δ1 | Corrupted δ1 | mRR ↑ | mRR difference (95 % CI) | AC-S is |",
                    "|---|---|---|---|---|---|---|---|---|", *overview, ""]
    return overview, detail


def conclusion(path: Path) -> list[str]:
    """Keep a hand-written '## Conclusion' section when the tables are regenerated."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if "## Conclusion" in text:
            return ["## Conclusion" + text.split("## Conclusion", 1)[1].rstrip(), ""]
    return []


def main():
    sys.stdout.reconfigure(errors="replace")
    stats = (f"95 % CI: paired bootstrap over whole scenes ({BOOT} resamples, seed {SEED}); n.s. = the interval contains 0. "
             "Intervals are not corrected for multiple comparisons.")
    tables, points = half_tables()
    if points:
        out = RESULTS / "downscale_remedy.md"
        n = len(points)
        md = ["# Downscaling as a robustness remedy", "",
              "Generated by `python scripts/make_remedies_report.py` (runs: `bash scripts/run_remedies.sh`). "
              f"Finished comparisons: {n} / {len(HALF_CONDS) * len(HALF_MODELS) * len(DATASETS)}.", "",
              "The corrupted image is shrunk to 0.5x (INTER_AREA) and then given to the unchanged model "
              "(`src/models/prescale.py`). Hypothesis from the resolution check: averaging pixels removes high-frequency "
              "corruption (noise, JPEG). Fog is the low-frequency control.", "",
              "Loss recovered = AbsRel reduction / (corrupted − clean AbsRel of the original input); negative = extra loss. " + stats, "",
              "## 1. Relative depth (protocol alignment)", "", *tables,
              "## 2. Depth Pro metric depth (no alignment)", "", *half_metric_table(), *conclusion(out)]
        out.write_text("\n".join(md), encoding="utf-8")
        plot_half(points, OUTPUTS / "figures" / "downscale_remedy")
        print(f"saved {out} ({n} comparisons)")
    overview, detail = ac_tables()
    if detail:
        out = RESULTS / "ac_vs_dav2s.md"
        md = ["# DepthAnything-AC-S vs Depth Anything V2-S", "",
              "Generated by `python scripts/make_remedies_report.py` (runs: `bash scripts/run_remedies.sh`).", "",
              "DepthAnything-AC (arXiv 2507.01634) fine-tunes DA V2-S for robustness. The architecture is the same and the "
              "released encoder weights are identical to DA V2-S; only the depth head differs. Its training perturbations "
              "(official code) are low light with sensor noise, contrast, fog / frost / snow and motion / zoom blur. So low "
              "light and fog are seen corruption types for AC-S, while plain Gaussian noise, JPEG and defocus blur are not.", "",
              "Protocol alignment (LS in disparity) for both models. " + stats, "",
              *(["## 1. Overview", "", "Corrupted = mean over 15 conditions; mRR as in `results/robustness.md`.", "", *overview]
                if overview else []),
              "## 2. Per condition", "", *detail, *conclusion(out)]
        out.write_text("\n".join(md), encoding="utf-8")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
