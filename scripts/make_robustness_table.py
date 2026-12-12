"""Phase 4: robustness tables and corruption curves from the runs of scripts/run_robustness.sh.

    python scripts/make_robustness_table.py

Outputs
  results/robustness_long.csv          one row per (model, dataset, corruption, severity, alignment)
  results/robustness.md                tables below, ready for the slides
  outputs/figures/robustness_abs_rel.png / .pdf, robustness_delta1.png / .pdf

Severity 0 is the clean run of Phases 2-3 (results/runs/<config>/<dataset>), shared by all corruptions.
Accuracy uses the protocol alignment of the main table: relative models in their native space
(DA V2 disparity, Marigold depth), Depth Pro LS-aligned in depth space; Depth Pro raw metric
accuracy is a separate table. Unfinished runs are skipped, so this can be run while the sweep runs.

RoboDepth metrics (Kong et al., NeurIPS 2023, Sec. 3.3; delta1 as a fraction, as in their code):
  DEE  = (AbsRel - delta1 + 1) / 2
  RR_c = (1 - mean_s DEE_c,s) / (1 - DEE_clean),     mRR = mean_c RR_c
  CE_c = sum_s DEE_c,s / sum_s DEE_c,s(baseline),    mCE = mean_c CE_c   (baseline here: DA V2-L)
RoboDepth averages severities 1-5; we average 1, 3, 5.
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

DATASETS = ["nyuv2", "kitti"]
DS_NAME = {"nyuv2": "NYUv2", "kitti": "KITTI"}
# config -> (display name, colour, marker); colours = model families in the Phase 3 figure
MODELS = {
    "dav2_vitl": ("DA V2-L", "#257de0", "o"),
    "depthpro_fp16": ("Depth Pro", "#f47230", "s"),
    "marigold_v1-1_s4_e1": ("Marigold v1-1, 4 steps", "#00b894", "^"),
}
BASELINE = "dav2_vitl"  # mCE normaliser
LEVELS = [0] + SEVERITIES
N_COND = len(CORRUPTIONS) * len(SEVERITIES)


def run_dir(config: str, dataset: str, corruption: str | None, severity: int) -> Path:
    run = config if severity == 0 else f"{config}_{corruption}-s{severity}"
    return RESULTS / "runs" / run / dataset


def protocol_align(meta: dict) -> str:
    return "ls_depth" if meta["space"] == "metric_depth" else meta["native_align"]


def collect() -> pd.DataFrame:
    rows, missing = [], []
    for cfg, (name, _, _) in MODELS.items():
        for ds in DATASETS:
            for c in [None] + CORRUPTIONS:
                for sev in ([0] if c is None else SEVERITIES):
                    d = run_dir(cfg, ds, c, sev)
                    if not (d / "summary.csv").exists():
                        missing.append(f"{cfg}/{ds}/{c}-s{sev}")
                        continue
                    meta = json.loads((d / "meta.json").read_text())
                    if meta["n_images"] != meta["n_dataset"] or meta.get("limit"):
                        missing.append(f"{cfg}/{ds}/{c}-s{sev} ({meta['n_images']}/{meta['n_dataset']})")
                        continue
                    for r in pd.read_csv(d / "summary.csv").to_dict("records"):
                        rows.append(dict(config=cfg, model=name, dataset=ds, corruption=c or "clean",
                                         severity=sev, space=meta["space"],
                                         protocol=r["align"] == protocol_align(meta), **r))
    if missing:
        print(f"{len(missing)} runs missing or unfinished, e.g. {missing[:3]}")
    df = pd.DataFrame(rows)
    df["dee"] = (df["abs_rel"] - df["delta1"] + 1) / 2
    return df


def expand_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rows indexed by (config, dataset, corruption, severity) with the clean run copied to every corruption."""
    clean = df[df["severity"] == 0]
    parts = [df[df["severity"] > 0]] + [clean.assign(corruption=c) for c in CORRUPTIONS]
    return pd.concat(parts, ignore_index=True)


def fmt_pct(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:+.0f}%"


def fmt_pts(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:+.1f}"


def overview_md(p: pd.DataFrame) -> str:
    """Per dataset and model: clean, mean over all corrupted conditions, mRR, mCE."""
    lines = ["| Dataset | Model | Clean AbsRel | Corrupted AbsRel | Clean δ1 | Corrupted δ1 | mRR ↑ | mCE ↓ (DA V2-L = 1) | conditions |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        base = p[(p["config"] == BASELINE) & (p["dataset"] == ds) & (p["severity"] > 0)]
        for cfg, (name, _, _) in MODELS.items():
            q = p[(p["config"] == cfg) & (p["dataset"] == ds)]
            clean, corr = q[q["severity"] == 0], q[q["severity"] > 0]
            if clean.empty:
                continue
            c0 = clean.iloc[0]
            n = len(corr)
            mrr = mce = float("nan")
            if n == N_COND:
                dee_c = corr.groupby("corruption")["dee"].mean()
                mrr = float(((1 - dee_c) / (1 - c0["dee"])).mean())
                if len(base) == N_COND:
                    mce = float((corr.groupby("corruption")["dee"].sum()
                                 / base.groupby("corruption")["dee"].sum()).mean())
            lines.append(f"| {DS_NAME[ds]} | {name} | {c0['abs_rel']:.3f} | "
                         f"{corr['abs_rel'].mean():.3f} | {c0['delta1']:.3f} | {corr['delta1'].mean():.3f} | "
                         f"{mrr:.3f} | {mce:.2f} | {n}/{N_COND} |".replace("nan", "–"))
    return "\n".join(lines)


def per_corruption_md(p: pd.DataFrame, value: str) -> str:
    """value: 'abs_rel' -> relative increase in %, 'delta1' -> drop in points, 'rr' -> resilience rate.
    Cell = mean over severities 1/3/5 (severity 5 in brackets) for abs_rel and delta1."""
    head = "| Dataset | Model | " + " | ".join(LABEL[c] for c in CORRUPTIONS) + " |"
    lines = [head, "|---|---|" + "---|" * len(CORRUPTIONS)]
    for ds in DATASETS:
        for cfg, (name, _, _) in MODELS.items():
            q = p[(p["config"] == cfg) & (p["dataset"] == ds)]
            clean = q[q["severity"] == 0]
            if clean.empty:
                continue
            c0 = clean.iloc[0]
            cells = []
            for c in CORRUPTIONS:
                r = q[(q["corruption"] == c) & (q["severity"] > 0)].set_index("severity")
                if value == "abs_rel":
                    d = 100 * (r["abs_rel"] / c0["abs_rel"] - 1)
                    f = fmt_pct
                elif value == "delta1":
                    d = 100 * (r["delta1"] - c0["delta1"])
                    f = fmt_pts
                else:  # resilience rate needs all severities
                    rr = (1 - r["dee"].mean()) / (1 - c0["dee"]) if len(r) == len(SEVERITIES) else float("nan")
                    cells.append("–" if not np.isfinite(rr) else f"{rr:.3f}")
                    continue
                avg = d.mean() if len(r) == len(SEVERITIES) else float("nan")
                s5 = d.get(SEVERITIES[-1], float("nan"))
                cells.append(f"{f(avg)} ({f(s5)})" if len(r) else "–")
            lines.append(f"| {DS_NAME[ds]} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def depthpro_focal_md() -> str:
    """Depth Pro: median predicted / true focal length per condition (per-image CSV, one row per image).
    Depth Pro's metric depth is proportional to its focal estimate, so this ratio is the scale error."""
    head = "| Dataset | Clean | " + " | ".join(f"{LABEL[c]} s{s}" for c in CORRUPTIONS for s in SEVERITIES) + " |"
    lines = [head, "|---|---|" + "---|" * N_COND]
    for ds in DATASETS:
        cells = []
        for c, s in [(None, 0)] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]:
            f = run_dir("depthpro_fp16", ds, c, s) / "per_image.csv"
            if not f.exists():
                cells.append("–")
                continue
            d = pd.read_csv(f).drop_duplicates("idx")
            cells.append(f"{(d['focal_pred'] / d['focal_gt']).median():.2f}")
        lines.append(f"| {DS_NAME[ds]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def depthpro_scale_md(df: pd.DataFrame) -> str:
    """Depth Pro: AbsRel raw (metric) vs LS-aligned, clean and severity 5 per corruption."""
    q = df[df["config"] == "depthpro_fp16"]
    head = "| Dataset | AbsRel | Clean | " + " | ".join(f"{LABEL[c]} s{SEVERITIES[-1]}" for c in CORRUPTIONS) + " |"
    lines = [head, "|---|---|---|" + "---|" * len(CORRUPTIONS)]
    for ds in DATASETS:
        for align, label in (("raw", "raw metric"), ("ls_depth", "LS-aligned")):
            r = q[(q["dataset"] == ds) & (q["align"] == align)]
            if r.empty:
                continue
            clean = r[r["severity"] == 0]["abs_rel"]
            cells = [f"{clean.iloc[0]:.3f}" if len(clean) else "–"]
            for c in CORRUPTIONS:
                v = r[(r["corruption"] == c) & (r["severity"] == SEVERITIES[-1])]["abs_rel"]
                cells.append(f"{v.iloc[0]:.3f}" if len(v) else "–")
            lines.append(f"| {DS_NAME[ds]} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(p: pd.DataFrame, metric: str, out: Path):
    ylabel = {"abs_rel": "AbsRel (lower is better)", "delta1": "δ1 (higher is better)"}[metric]
    fig, axes = plt.subplots(len(DATASETS), len(CORRUPTIONS), figsize=(13, 5.6), sharex=True, sharey="row")
    for i, ds in enumerate(DATASETS):
        for j, c in enumerate(CORRUPTIONS):
            ax = axes[i, j]
            for cfg, (name, color, marker) in MODELS.items():
                r = p[(p["config"] == cfg) & (p["dataset"] == ds) & (p["corruption"] == c)].sort_values("severity")
                if r.empty:
                    continue
                ax.plot(r["severity"], r[metric], color=color, marker=marker, linewidth=2, markersize=5,
                        markeredgecolor="white", markeredgewidth=0.8, label=name, clip_on=False, zorder=3)
            if i == 0:
                ax.set_title(LABEL[c], fontsize=10.5, color="#191919")
            if j == 0:
                ax.set_ylabel(f"{DS_NAME[ds]}\n{ylabel}", fontsize=9, color="#666666")
            if i == len(DATASETS) - 1:
                ax.set_xlabel("severity", fontsize=9, color="#666666")
            ax.set_xticks(LEVELS, ["clean"] + [str(s) for s in SEVERITIES])
            ax.margins(y=0.08)
            ax.grid(True, color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#bbbbbb")
            ax.tick_params(colors="#666666", labelsize=8)
    handles, labels = [], []
    for ax in axes.flat:  # legend from any panel that has all models
        h, l_ = ax.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, l_
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(MODELS), loc="upper right",
               bbox_to_anchor=(0.99, 1.0))
    what = {"abs_rel": "AbsRel", "delta1": "δ1"}[metric]
    fig.suptitle(f"{what} vs corruption severity, NYUv2 (654) and KITTI (652)", fontsize=12, color="#191919",
                 x=0.01, ha="left")
    fig.text(0.01, -0.04, "RoboDepth corruption definitions (severities 1, 3, 5 of 5), applied at the model input "
             "resolution (NYUv2 640x480, KITTI 1216x352) with a fixed per-image seed. Protocol alignment: DA V2 LS in "
             "disparity, Marigold and Depth Pro LS in depth.", fontsize=7.5, color="#666666")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out.with_suffix('.png')}")


def main():
    sys.stdout.reconfigure(errors="replace")  # Windows console (cp950) cannot print every character
    df = collect()
    df.to_csv(RESULTS / "robustness_long.csv", index=False)
    p = expand_clean(df[df["protocol"]])
    n_done = df[df["severity"] > 0].groupby(["config", "dataset", "corruption", "severity"]).ngroups
    md = ["# Robustness (Phase 4)", "",
          "Generated by `python scripts/make_robustness_table.py` from `bash scripts/run_robustness.sh`. "
          f"Finished corrupted runs: {n_done} / {N_COND * len(MODELS) * len(DATASETS)}.", "",
          "Corruptions: RoboDepth definitions (`src/corruptions.py`): defocus blur, Gaussian noise, low light "
          "(RoboDepth \"dark\"), JPEG, fog; severities 1, 3, 5 of RoboDepth's 5 levels; applied at the model input "
          "resolution (NYUv2 640x480, KITTI 1216x352), seeded per image so every model sees the same pixels. "
          "Accuracy uses the protocol alignment of the main table (DA V2 LS in disparity, Marigold and Depth Pro "
          "LS in depth). Severity 0 = clean run of Phases 2-3.", "",
          "## 1. Overview", "",
          "Corrupted = mean over 5 corruptions x 3 severities. RoboDepth metrics with DEE = (AbsRel - δ1 + 1) / 2: "
          "mRR = mean over corruptions of (1 - mean DEE over severities) / (1 - clean DEE) (1 = no loss); "
          "mCE = mean over corruptions of sum DEE / sum DEE of DA V2-L. RoboDepth averages severities 1–5, uses "
          "median scaling and other models, so the values are not directly comparable with their tables.", "",
          overview_md(p), "",
          "## 2. AbsRel increase over clean, per corruption", "",
          "Mean over severities 1/3/5, severity 5 in brackets.", "",
          per_corruption_md(p, "abs_rel"), "",
          "## 3. δ1 change over clean (points), per corruption", "",
          "Mean over severities 1/3/5, severity 5 in brackets.", "",
          per_corruption_md(p, "delta1"), "",
          "## 4. Resilience rate per corruption (RoboDepth RR, 1 = no loss)", "",
          per_corruption_md(p, "rr"), "",
          "## 5. Depth Pro: metric scale vs relative geometry under corruption", "",
          "AbsRel without alignment (metric depth from the model's own focal estimate) and after LS alignment. "
          "A gap that grows with corruption means the corruption hurts the scale (focal) estimate more than the "
          "relative depth.", "",
          depthpro_scale_md(df), "",
          "Median predicted / true focal length (1.00 = exact). Depth Pro's metric depth scales with its focal "
          "estimate, so a ratio of 1.3 makes the raw depth ~30% too far.", "",
          depthpro_focal_md(), ""]
    (RESULTS / "robustness.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    for metric in ("abs_rel", "delta1"):
        plot(p, metric, OUTPUTS / "figures" / f"robustness_{metric}")


if __name__ == "__main__":
    main()
