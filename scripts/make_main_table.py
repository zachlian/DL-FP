"""Phase 3: main accuracy table, same-space table, metric table, efficiency table and the
speed-accuracy figure, built from every finished run in results/runs/.

    python scripts/make_main_table.py

Outputs
  results/benchmark_long.csv       one row per (run, dataset, alignment) with metrics + efficiency
  results/benchmark.md             the tables below, ready for the slides
  outputs/figures/speed_accuracy.png / .pdf

Accuracy columns use the "protocol" alignment: each relative model in its native output space
(DA V2: disparity, Marigold: depth, as in their papers); metric models after LS alignment in
depth space, so all models are compared on relative geometry. Raw metric accuracy is a separate table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import OUTPUTS, RESULTS  # noqa: E402

DATASETS = ["nyuv2", "kitti", "eth3d"]
DS_NAME = {"nyuv2": "NYUv2", "kitti": "KITTI", "eth3d": "ETH3D"}

# run key -> (display name, family). Order = row order in the tables.
RUNS = {
    "dav2_vits": ("DA V2-S", "Depth Anything V2"),
    "dav2_vitb": ("DA V2-B", "Depth Anything V2"),
    "dav2_vitl": ("DA V2-L", "Depth Anything V2"),
    "dav2_metric_indoor_vitl": ("DA V2-L metric indoor", "Depth Anything V2"),
    "dav2_metric_outdoor_vitl": ("DA V2-L metric outdoor", "Depth Anything V2"),
    "depthpro_fp16": ("Depth Pro", "Depth Pro"),
    "marigold_v1-1_s1_e1": ("Marigold v1-1, 1 step", "Marigold"),
    "marigold_v1-1_s4_e1": ("Marigold v1-1, 4 steps", "Marigold"),
    "marigold_v1-0_s10_e1": ("Marigold v1-0, 10 steps", "Marigold"),
    "marigold_v1-0_s50_e1": ("Marigold v1-0, 50 steps", "Marigold"),
    "marigold_v1-0_s50_e10": ("Marigold v1-0, 50 steps x10 (paper)", "Marigold"),
}
FAMILY_COLOR = {"Depth Anything V2": "#257de0", "Depth Pro": "#f47230", "Marigold": "#00b894"}


def protocol_align(meta: dict) -> str:
    return "ls_depth" if meta["space"] == "metric_depth" else meta["native_align"]


def collect() -> pd.DataFrame:
    rows = []
    for run, (name, family) in RUNS.items():
        for ds in DATASETS:
            d = RESULTS / "runs" / run / ds
            if not (d / "summary.csv").exists():
                continue
            meta = json.loads((d / "meta.json").read_text())
            if meta["n_images"] != meta["n_dataset"]:
                print(f"skip unfinished {run}/{ds}: {meta['n_images']}/{meta['n_dataset']}")
                continue
            for r in pd.read_csv(d / "summary.csv").to_dict("records"):
                rows.append(dict(run=run, model=name, family=family, dataset=ds, space=meta["space"],
                                 protocol=r["align"] == protocol_align(meta), **r,
                                 latency_s=meta.get("latency_median_s"), peak_vram_gb=meta.get("peak_vram_gb"),
                                 params_m=meta.get("params_m")))
    return pd.DataFrame(rows)


def pivot(df: pd.DataFrame, metrics=("abs_rel", "delta1")) -> pd.DataFrame:
    """rows = model (in RUNS order), columns = (dataset, metric)."""
    p = df.pivot_table(index="model", columns="dataset", values=list(metrics))
    p = p.swaplevel(axis=1)
    cols = [(ds, m) for ds in DATASETS for m in metrics if (ds, m) in p.columns]
    order = [n for n, _ in RUNS.values() if n in p.index]
    return p.loc[order, cols]


def to_md(p: pd.DataFrame, bold_best=True) -> str:
    """Markdown table; best value per column in bold (AbsRel/RMSE lowest, delta highest)."""
    head = "| Model | " + " | ".join(f"{DS_NAME[ds]} {'AbsRel ↓' if m == 'abs_rel' else 'δ1 ↑' if m == 'delta1' else m}"
                                     for ds, m in p.columns) + " |"
    lines = [head, "|---|" + "---|" * len(p.columns)]
    bold_best = bold_best and len(p) > 1
    best = {c: (p[c].max() if c[1].startswith("delta") else p[c].min()) for c in p.columns}
    for model, r in p.iterrows():
        cells = []
        for c in p.columns:
            v = r[c]
            s = "–" if pd.isna(v) else f"{v:.3f}"
            if bold_best and not pd.isna(v) and v == best[c]:
                s = f"**{s}**"
            cells.append(s)
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def efficiency_md(df: pd.DataFrame) -> str:
    e = df[df["protocol"]].drop_duplicates(["model", "dataset"])
    lines = ["| Model | #params (M) | " + " | ".join(f"{DS_NAME[d]} latency (s)" for d in DATASETS) + " | "
             + " | ".join(f"{DS_NAME[d]} peak VRAM (GB)" for d in DATASETS) + " |",
             "|---|---|" + "---|" * (2 * len(DATASETS))]
    for name, _ in RUNS.values():
        sub = e[e["model"] == name].set_index("dataset")
        if sub.empty:
            continue
        lat = [f"{sub.loc[d, 'latency_s']:.2f}" if d in sub.index else "–" for d in DATASETS]
        mem = [f"{sub.loc[d, 'peak_vram_gb']:.1f}" if d in sub.index else "–" for d in DATASETS]
        lines.append(f"| {name} | {sub['params_m'].iloc[0]:.0f} | " + " | ".join(lat) + " | " + " | ".join(mem) + " |")
    return "\n".join(lines)


LABEL_OFFSETS = {  # (dataset, model) -> label offset in points
    ("nyuv2", "Marigold v1-1, 1 step"): (-6, -11),
    ("nyuv2", "Marigold v1-1, 4 steps"): (6, -11),
}


def plot(df: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = df[df["protocol"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        sub = p[p["dataset"] == ds]
        for fam, color in FAMILY_COLOR.items():
            f = sub[sub["family"] == fam]
            ax.scatter(f["latency_s"], f["abs_rel"], s=46, color=color, edgecolor="white", linewidth=1.5,
                       zorder=3, label=fam)
        ax.set_xscale("log")
        ax.margins(x=0.08, y=0.12)
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, ds in zip(axes, DATASETS):
        # greedy label placement: try a few offsets, keep the first that overlaps no earlier label or point
        sub = p[p["dataset"] == ds].sort_values("latency_s")
        pts = ax.transData.transform(sub[["latency_s", "abs_rel"]].to_numpy())
        placed = []
        for r in sub.itertuples():
            label = (r.model.replace("Marigold ", "").replace("DA V2-", "").replace(" (paper)", "*")
                     .replace(" steps", "st").replace(" step", "st").replace(", ", " "))
            slow = r.latency_s > 5  # labels of the slowest points go to the left
            cands = [(6, 3), (6, -11), (-6, 3), (-6, -11), (6, 10), (6, -18)]
            if slow:
                cands = [(-x, y) for x, y in cands]
            if (ds, r.model) in LABEL_OFFSETS:  # hand-placed where the greedy choice is ambiguous
                cands = [LABEL_OFFSETS[(ds, r.model)]] + cands
            best = None
            for dx, dy in cands:
                t = ax.annotate(label, (r.latency_s, r.abs_rel), xytext=(dx, dy), textcoords="offset points",
                                ha="left" if dx > 0 else "right", fontsize=7.5, color="#444444")
                bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
                hit = any(bb.overlaps(o) for o in placed) or any(
                    bb.contains(x, y) for x, y in pts)
                if not hit:
                    best = t
                    break
                t.remove()
            if best is None:  # fall back to the default spot
                dx, dy = cands[0]
                best = ax.annotate(label, (r.latency_s, r.abs_rel), xytext=(dx, dy), textcoords="offset points",
                                   ha="left" if dx > 0 else "right", fontsize=7.5, color="#444444")
            placed.append(best.get_window_extent(renderer))
    for ax, ds in zip(axes, DATASETS):
        ax.set_title(DS_NAME[ds], fontsize=11, color="#191919")
        ax.set_xlabel("latency per image (s, log scale)", fontsize=9, color="#666666")
        ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("AbsRel (lower is better)", fontsize=9, color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Accuracy vs latency, RTX 3060 Ti (8 GB)", fontsize=12, color="#191919", x=0.01, ha="left")
    fig.text(0.01, -0.06, "Relative models aligned in native space (DA V2: disparity, Marigold: depth); metric models "
             "LS-aligned in depth. Latency = median per image incl. resize to GT resolution. * = Marigold paper setting.\n"
             "Marigold 1/4/10-step runs use the diffusers default 768 px; 50-step runs use native resolution "
             "(ETH3D 760 px), so step count and resolution change together.",
             fontsize=7.5, color="#666666")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"saved {out.with_suffix('.png')}")


def main():
    df = collect()
    df.to_csv(RESULTS / "benchmark_long.csv", index=False)

    proto = df[df["protocol"]]
    md = ["# Benchmark (Phase 3)", "",
          "Generated by `python scripts/make_main_table.py`. Best per column in bold. "
          "NYUv2 654, KITTI 652, ETH3D 454 images; Marigold evaluation protocol for all models.", "",
          "## 1. Accuracy (protocol alignment)", "",
          "Relative models: least squares scale + shift in their native space (DA V2 disparity, Marigold depth). "
          "Metric models: LS-aligned in depth space. "
          "Marigold 1/4/10-step runs use the diffusers default processing resolution (768 px, the checkpoint "
          "default), the 50-step runs use the paper setting (native resolution, ETH3D 760 px), so "
          "step count and resolution change together. DA V2 keeps the aspect ratio with short side 518 "
          "(KITTI input 1792x518), as in the official `infer_image`.", "",
          to_md(pivot(proto)), "",
          "## 2. Same alignment for every model", "",
          "### 2a. LS scale + shift in depth space", "", to_md(pivot(df[df["align"] == "ls_depth"])), "",
          "### 2b. LS scale + shift in disparity space", "", to_md(pivot(df[df["align"] == "ls_disp"])), "",
          "## 3. Metric accuracy without alignment (metric models only)", "",
          to_md(pivot(df[df["align"] == "raw"], metrics=("abs_rel", "delta1", "rmse"))), "",
          "## 4. Efficiency", "",
          "Median latency per image after one warm-up image (CUDA synchronised, includes resizing the output to the "
          "GT resolution), peak allocated VRAM over the whole run, batch 1. DA V2 fp32; Depth Pro and Marigold fp16.", "",
          efficiency_md(df), ""]
    (RESULTS / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    plot(df, OUTPUTS / "figures" / "speed_accuracy")


if __name__ == "__main__":
    main()
