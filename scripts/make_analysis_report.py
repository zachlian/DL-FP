"""Phase 5 report: A1 error decomposition, A2 Depth Pro focal length, B2 cross-model metric alignment.

    python scripts/make_analysis_report.py

Reads results/analysis/<dataset>/<condition>.csv (scripts/run_analysis.py) and, for ETH3D and the
determinism check, results/runs/. Writes
  results/analysis.md                    tables below, ready for the slides
  results/analysis_long.csv              mean metrics per (dataset, condition, model, level)
  outputs/figures/a1_decomposition.png / .pdf, a2_focal_scale.png / .pdf, b2_metric.png / .pdf
Missing conditions (sweep still running) are skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import BIN_NAMES, DEPTH_BINS  # noqa: E402
from src.corruptions import CORRUPTIONS, LABEL  # noqa: E402
from src.paths import OUTPUTS, RESULTS  # noqa: E402

DATASETS = ["nyuv2", "kitti"]
DS_NAME = {"nyuv2": "NYUv2", "kitti": "KITTI", "eth3d": "ETH3D"}
MODELS = {"dav2_vitl": "DA V2-L", "depthpro_fp16": "Depth Pro", "marigold_v1-1_s4_e1": "Marigold v1-1 4-step"}
SHORT = {"defocus_blur": "blur", "gaussian_noise": "noise", "dark": "dark", "jpeg_compression": "JPEG", "fog": "fog"}
DP = "depthpro_fp16"
METRIC_BASELINE = {"nyuv2": "dav2_metric_indoor_vitl", "kitti": "dav2_metric_outdoor_vitl"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e5e5e5", "#bbbbbb"
# error components, global -> local; one blue ramp (ordered parts of one total)
COMPONENTS = [("local", "local structure (mono)", "#0f4a96"),
              ("nonlinear", "global non-linear (LS - mono)", "#338ced"),
              ("scale", "metric scale / shift (raw - LS)", "#9dc8f7")]


def cond_label(c: str) -> str:
    if c == "clean":
        return "clean"
    name, s = c.rsplit("-s", 1)
    return f"{SHORT[name]} s{s}"


def conditions(present) -> list[str]:
    order = ["clean"] + [f"{c}-s{s}" for s in (1, 3, 5) for c in CORRUPTIONS]
    return [c for c in order if c in present]


def load() -> pd.DataFrame:
    frames = [pd.read_csv(f) for ds in DATASETS for f in sorted((RESULTS / "analysis" / ds).glob("*.csv"))]
    return pd.concat(frames, ignore_index=True)


def fmt(df: pd.DataFrame, digits=3) -> str:
    """Markdown table (index columns first); NaN shown as –."""
    d = df.reset_index()
    if "index" in d.columns and df.index.name is None:
        d = d.drop(columns="index")

    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if not np.isfinite(v) else f"{v:.{digits}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, name: str):
    out = OUTPUTS / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- A1
def a1_table(m: pd.DataFrame, ds: str, conds: list[str]) -> pd.DataFrame:
    rows = []
    for cfg, name in MODELS.items():
        for c in conds:
            g = m.loc[(ds, c, cfg)] if (ds, c, cfg) in m.index else None
            if g is None:
                continue
            ls, mono = g.loc["ls", "abs_rel"], g.loc["mono", "abs_rel"]
            raw = g.loc["raw", "abs_rel"] if "raw" in g.index else np.nan
            rows.append({"model": name, "condition": cond_label(c), "raw": raw, "LS": ls, "mono": mono,
                         "scale/shift (raw-LS)": raw - ls, "non-linear (LS-mono)": ls - mono,
                         "local (mono)": mono, "local share of LS": mono / ls})
    return pd.DataFrame(rows).set_index(["model", "condition"])


def a1_delta(t: pd.DataFrame) -> pd.DataFrame:
    """Increase of each component from clean to each corrupted condition."""
    comp = ["scale/shift (raw-LS)", "non-linear (LS-mono)", "local (mono)"]
    out = []
    for model in t.index.get_level_values(0).unique():
        q = t.loc[model]
        base = q.loc["clean", comp]
        for c in q.index:
            if c == "clean":
                continue
            d = q.loc[c, comp] - base
            total = d.sum(skipna=True)
            out.append({"model": model, "condition": c, **{f"Δ {k}": v for k, v in d.items()},
                        "Δ total": total, "local share of Δ": d["local (mono)"] / total if total else np.nan})
    return pd.DataFrame(out).set_index(["model", "condition"]) if out else pd.DataFrame()


def a1_bins(df: pd.DataFrame, ds: str, conds: list[str]) -> pd.DataFrame:
    q = df[(df["dataset"] == ds) & (df["level"] == "ls") & df["model"].isin(MODELS)]
    sums = q.groupby(["model", "cond"])[[f"absrel_sum_{b}" for b in BIN_NAMES] + [f"n_{b}" for b in BIN_NAMES]].sum()
    rows = []
    for cfg, name in MODELS.items():
        if (cfg, "clean") not in sums.index:
            continue
        clean = {b: sums.loc[(cfg, "clean"), f"absrel_sum_{b}"] / sums.loc[(cfg, "clean"), f"n_{b}"] for b in BIN_NAMES}
        for c in conds:
            if (cfg, c) not in sums.index:
                continue
            r = {"model": name, "condition": cond_label(c)}
            for b in BIN_NAMES:
                v = sums.loc[(cfg, c), f"absrel_sum_{b}"] / sums.loc[(cfg, c), f"n_{b}"]
                r[f"{b} AbsRel"] = v
                r[f"{b} ×clean"] = v / clean[b]
            rows.append(r)
    return pd.DataFrame(rows).set_index(["model", "condition"])


def plot_a1(tables: dict[str, pd.DataFrame], sev: int):
    fig, axes = plt.subplots(len(tables), len(MODELS), figsize=(12, 3.0 * len(tables)), sharey="row")
    axes = np.atleast_2d(axes)
    for r, (ds, t) in enumerate(tables.items()):
        for k, name in enumerate(MODELS.values()):
            ax = axes[r, k]
            if name not in t.index.get_level_values(0):
                ax.set_visible(False)
                continue
            q = t.loc[name]
            q = q[[c == "clean" or c.endswith(f"s{sev}") for c in q.index]]
            x = np.arange(len(q))
            bottom = np.zeros(len(q))
            for key, label, color in COMPONENTS:
                col = {"local": "local (mono)", "nonlinear": "non-linear (LS-mono)",
                       "scale": "scale/shift (raw-LS)"}[key]
                v = q[col].fillna(0).clip(lower=0).to_numpy()
                ax.bar(x, v, bottom=bottom, width=0.62, color=color, edgecolor="white", linewidth=1.2,
                       label=label, zorder=3)
                bottom += v
            ax.set_xticks(x, [c.replace(f" s{sev}", "") for c in q.index], fontsize=8)
            style(ax)
            if r == 0:
                ax.set_title(name, fontsize=10.5, color=INK)
            if k == 0:
                ax.set_ylabel(f"{DS_NAME[ds]}\nAbsRel", fontsize=9, color=INK2)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8.5, ncol=3, loc="upper right",
               bbox_to_anchor=(1.0, 1.02))
    fig.suptitle(f"AbsRel split into error sources, clean vs corruption severity {sev}", fontsize=12,
                 color=INK, x=0.01, ha="left", y=1.02)
    fig.text(0.01, -0.03, "Stack height = raw AbsRel for Depth Pro (metric), LS-aligned AbsRel for the relative models. "
             "mono = AbsRel after the best monotone remap of the prediction (isotonic regression).",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "a1_decomposition")


# ---------------------------------------------------------------- A2
def a2_table(df: pd.DataFrame, ds: str, conds: list[str]) -> pd.DataFrame:
    q = df[(df["dataset"] == ds) & (df["model"] == DP)]
    rows = []
    for c in conds:
        p = q[q["cond"] == c].pivot_table(index="idx", columns="level", values=["abs_rel", "delta1", "med_scale"])
        if p.empty:
            continue
        foc = q[(q["cond"] == c) & (q["level"] == "raw")].set_index("idx")
        ratio = foc["focal_pred"] / foc["focal_gt"]
        s_raw = p[("med_scale", "median")]       # oracle scale needed by the raw prediction
        s_foc = p[("med_scale", "gtfocal")]      # ... after the true focal length is used
        a = p["abs_rel"].mean()
        rows.append({"condition": cond_label(c), "f_pred/f_gt (median)": ratio.median(),
                     "|log f ratio| (median)": np.log(ratio).abs().median(),
                     "|log scale| raw": np.log(s_raw).abs().median(),
                     "|log scale| GT focal": np.log(s_foc).abs().median(),
                     "corr(log f_gt/f_pred, log scale)": np.corrcoef(np.log(1 / ratio), np.log(s_raw))[0, 1],
                     "AbsRel raw": a["raw"], "AbsRel GT focal": a["gtfocal"], "AbsRel oracle scale": a["median"],
                     "AbsRel LS": a["ls"], "δ1 raw": p["delta1"]["raw"].mean(),
                     "δ1 GT focal": p["delta1"]["gtfocal"].mean()})
    return pd.DataFrame(rows).set_index("condition")


def a2_eth3d() -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "runs" / DP / "eth3d" / "per_image.csv")
    ls, raw = (d[d["align"] == a].set_index("idx") for a in ("ls_depth", "raw"))
    t = pd.DataFrame({"scene": ls["id"].str.split("/").str[1], "f_pred": ls["focal_pred"], "LS scale": ls["scale"],
                      "δ1 raw": raw["delta1"], "δ1 LS": ls["delta1"], "AbsRel raw": raw["abs_rel"]})
    g = t.groupby("scene").agg(n=("f_pred", "size"), **{"f_pred median": ("f_pred", "median"),
                               "f_pred CV": ("f_pred", lambda x: x.std() / x.mean()),
                               "LS scale median": ("LS scale", "median"), "AbsRel raw": ("AbsRel raw", "mean"),
                               "δ1 raw": ("δ1 raw", "mean"), "δ1 LS": ("δ1 LS", "mean")})
    w = t.assign(lf=np.log(t["f_pred"]), ls=np.log(t["LS scale"].clip(lower=1e-3)))
    w[["lf", "ls"]] -= w.groupby("scene")[["lf", "ls"]].transform("mean")
    g.attrs["within_corr"] = float(np.corrcoef(w["lf"], w["ls"])[0, 1])
    return g.sort_values("LS scale median")


def plot_a2(df: pd.DataFrame):
    # drawn in this order: clean last, on top of the wider corrupted clouds
    conds = [("gaussian_noise-s5", "noise s5", "#f2a600"), ("dark-s5", "dark s5", "#6a4ce2"),
             ("clean", "clean", "#191919")]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(9.5, 3.8))
    for ax, ds in zip(axes, DATASETS):
        q = df[(df["dataset"] == ds) & (df["model"] == DP) & (df["level"] == "median")]
        for c, label, color in conds:
            r = q[q["cond"] == c]
            if r.empty:
                continue
            ax.scatter(r["focal_pred"] / r["focal_gt"], r["med_scale"], s=9, color=color, alpha=0.55,
                       linewidths=0, label=label, zorder=3)
        x = np.geomspace(0.6, 2.4, 50)
        ax.plot(x, 1 / x, color=INK2, linewidth=1.2, linestyle="--", zorder=2,
                label="scale error = focal error")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.55, 2.4)
        ax.set_ylim(0.42, 2.0)
        ax.axhline(1, color=AXIS, linewidth=0.8)
        ax.axvline(1, color=AXIS, linewidth=0.8)
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            a.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([0.6, 0.8, 1.0, 1.25, 1.6, 2.0])
        ax.set_yticks([0.5, 0.7, 1.0, 1.4])
        style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_title(DS_NAME[ds], fontsize=10.5, color=INK)
        ax.set_xlabel("predicted / true focal length", fontsize=9, color=INK2)
    axes[0].set_ylabel("scale correction needed\nmedian(GT / Depth Pro depth)", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 0, 1, 3]  # clean, noise, dark, line
    fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=8.5,
               ncol=4, loc="upper right", bbox_to_anchor=(1.0, 0.98), markerscale=1.8)
    fig.suptitle("Depth Pro per image: focal-length error vs metric-scale error", fontsize=12, color=INK,
                 x=0.01, ha="left", y=1.06)
    fig.text(0.01, -0.04, "Points on the dashed line: the scale error is fully explained by the focal-length error. "
             "One dot per test image.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "a2_focal_scale")


# ---------------------------------------------------------------- B2
def b2_table(m: pd.DataFrame, ds: str, conds: list[str], metric: str) -> pd.DataFrame:
    cols = {("depthpro_fp16", "raw"): "Depth Pro raw", ("depthpro_fp16", "gtfocal"): "Depth Pro GT focal",
            ("b2:dav2_vitl", "b2"): "B2 DA V2-L", ("b2:dav2_vitl", "b2_gtfocal"): "B2 DA V2-L (GT focal)",
            ("b2:marigold_v1-1_s4_e1", "b2"): "B2 Marigold",
            ("b2:marigold_v1-1_s4_e1", "b2_gtfocal"): "B2 Marigold (GT focal)",
            ("dav2_vitl", "ls"): "DA V2-L LS to GT (oracle)"}
    rows = []
    for c in conds:
        r = {"condition": cond_label(c)}
        for (cfg, level), name in cols.items():
            key = (ds, c, cfg)
            r[name] = m.loc[key].loc[level, metric] if key in m.index and level in m.loc[key].index else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("condition")
    base = RESULTS / "runs" / METRIC_BASELINE[ds] / ds / "summary.csv"
    if base.exists():
        s = pd.read_csv(base).set_index("align")
        t["DA V2-L metric raw (clean only)"] = np.nan
        t.loc["clean", "DA V2-L metric raw (clean only)"] = s.loc["raw", metric]
    return t


def plot_b2(tables: dict[str, pd.DataFrame], sev: int):
    series = [("Depth Pro raw", "#f47230"), ("B2 DA V2-L", "#257de0"), ("DA V2-L LS to GT (oracle)", "#9dc8f7")]
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 3.4), sharey=False)
    for ax, (ds, t) in zip(np.atleast_1d(axes), tables.items()):
        q = t[[c == "clean" or c.endswith(f"s{sev}") for c in t.index]]
        x = np.arange(len(q))
        w = 0.26
        for j, (col, color) in enumerate(series):
            ax.bar(x + (j - 1) * (w + 0.02), q[col], width=w, color=color, label=col, zorder=3)
        ax.set_xticks(x, [c.replace(f" s{sev}", "") for c in q.index], fontsize=8)
        style(ax)
        ax.set_title(DS_NAME[ds], fontsize=10.5, color=INK)
        ax.set_ylabel("AbsRel", fontsize=9, color=INK2)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.97))
    fig.suptitle(f"Metric depth without ground truth: DA V2-L aligned to Depth Pro (B2), clean vs severity {sev}",
                 fontsize=12, color=INK, x=0.01, ha="left", y=1.06)
    fig.text(0.01, -0.04, "B2: least-squares scale + shift of DA V2-L disparity fitted to Depth Pro's prediction "
             "inside the Eigen crop, no GT. Oracle: same fit to the GT (benchmark protocol).",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "b2_metric")


# ---------------------------------------------------------------- checks
def determinism(conds_by_ds: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for ds, conds in conds_by_ds.items():
        for c in conds:
            if c == "clean":
                continue
            for cfg in MODELS:
                a = RESULTS / "runs" / f"{cfg}_{c}" / ds / "per_image.csv"
                b = RESULTS / "runs" / f"{cfg}_{c}_savepred" / ds / "per_image.csv"
                if a.exists() and b.exists():
                    x = pd.read_csv(a).set_index(["idx", "align"])["abs_rel"]
                    y = pd.read_csv(b).set_index(["idx", "align"])["abs_rel"]
                    rows.append({"dataset": ds, "condition": c, "model": cfg,
                                 "max |ΔAbsRel| per image": float((x - y.reindex(x.index)).abs().max())})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(errors="replace")
    df = load()
    long = df.groupby(["dataset", "cond", "model", "level"])[["abs_rel", "delta1", "rmse"]].mean()
    long.to_csv(RESULTS / "analysis_long.csv")
    m = long.sort_index()  # m.loc[(dataset, cond, model)] -> frame indexed by level

    conds_by_ds = {ds: conditions(df.loc[df["dataset"] == ds, "cond"].unique()) for ds in DATASETS}
    sev = max((int(c[-1]) for cs in conds_by_ds.values() for c in cs if c != "clean"), default=0)
    out = ["# Phase 5: extended analysis (A1 error decomposition, A2 focal length, B2 cross-model metric depth)", "",
           "Generated by `python scripts/make_analysis_report.py` from `results/analysis/` "
           "(`python scripts/run_analysis.py`, saved predictions of `bash scripts/run_phase5.sh`).",
           "Models: the three Phase 4 robustness configs. Means over all test images (NYUv2 654, KITTI 652).", "",
           "Conditions analysed: " + "; ".join(f"{DS_NAME[d]}: {len(c)}" for d, c in conds_by_ds.items()), ""]

    out += ["## A1. Error decomposition", "",
            "Each level removes one error source (definitions in `src/analysis.py`): **raw** (metric output) → "
            "**LS** (scale + shift fitted to GT, benchmark protocol) → **mono** (best monotone remap of the "
            "prediction, isotonic regression). raw − LS = metric scale / shift error, LS − mono = global "
            "non-linear depth distortion, mono = local structure error (wrong depth order, edges, shapes) that "
            "no global depth mapping can fix. AbsRel.", ""]
    a1 = {}
    for ds in DATASETS:
        t = a1_table(m, ds, conds_by_ds[ds])
        if t.empty:
            continue
        a1[ds] = t
        out += [f"### {DS_NAME[ds]}", "", fmt(t), ""]
        d = a1_delta(t)
        if not d.empty:
            out += [f"Increase from clean ({DS_NAME[ds]}):", "", fmt(d), ""]
    out += ["### Where in depth the error grows (LS level, AbsRel pooled over pixels)", "",
            "Bins of GT depth: " + "; ".join(f"{DS_NAME[d]} near < {a:g} m ≤ mid < {b:g} m ≤ far"
                                              for d, (a, b) in DEPTH_BINS.items()), ""]
    for ds in DATASETS:
        t = a1_bins(df, ds, conds_by_ds[ds])
        if not t.empty:
            out += [f"#### {DS_NAME[ds]}", "", fmt(t), ""]
    if a1 and sev:
        plot_a1(a1, sev)

    out += ["## A2. Depth Pro focal length", "",
            "Depth Pro's metric depth is linear in its focal length (depth = f_px · canonical inverse depth⁻¹ / W), "
            "so the true focal length gives pred · f_gt / f_pred; checked equal to running the model with the true "
            "focal length (≤ 0.1 % per pixel on 5 images, fp16 storage; full clean runs below). "
            "*scale* = median(GT / prediction), the global scale correction an oracle would apply.", ""]
    for ds in DATASETS:
        t = a2_table(df, ds, conds_by_ds[ds])
        if not t.empty:
            out += [f"### {DS_NAME[ds]}", "", fmt(t), ""]
    chk = []
    for ds in DATASETS:
        f = RESULTS / "runs" / f"{DP}_gtfocal" / ds / "summary.csv"
        if f.exists() and (ds, "clean", DP) in m.index:
            s = pd.read_csv(f).set_index("align")
            chk.append({"dataset": DS_NAME[ds], "AbsRel model run with GT focal": s.loc["raw", "abs_rel"],
                        "AbsRel rescaled prediction": m.loc[(ds, "clean", DP)].loc["gtfocal", "abs_rel"]})
    if chk:
        out += ["Check, clean sets: running Depth Pro with the true focal length vs rescaling its prediction:", "",
                fmt(pd.DataFrame(chk).set_index("dataset"), 4), ""]
    eth = a2_eth3d()
    out += ["### ETH3D (clean, from the Phase 2 run)", "",
            "The ETH3D loader has no intrinsics, so the GT-focal test is not possible. Instead: if the focal estimate "
            "caused the scale error, the LS scale would follow 1 / f_pred inside a scene (one camera). "
            f"Within-scene correlation of log f_pred and log LS scale: {eth.attrs['within_corr']:.2f}.", "",
            fmt(eth), ""]
    plot_a2(df)

    out += ["## B2. Metric depth without ground truth: relative model aligned to Depth Pro", "",
            "A relative prediction gets the benchmark's LS scale + shift, fitted to Depth Pro's prediction of the "
            "same (corrupted) image instead of the GT, inside the Eigen crop. *GT focal*: Depth Pro anchor rescaled "
            "with the true focal length (known intrinsics). Oracle: the same relative model fitted to the GT.", ""]
    b2 = {}
    for ds in DATASETS:
        for metric, name in (("abs_rel", "AbsRel"), ("delta1", "δ1")):
            t = b2_table(m, ds, conds_by_ds[ds], metric)
            if metric == "abs_rel":
                b2[ds] = t
            out += [f"### {DS_NAME[ds]} — {name}", "", fmt(t), ""]
    if sev:
        plot_b2(b2, sev)

    det = determinism(conds_by_ds)
    if not det.empty:
        out += ["## Check: re-run with saved predictions equals the Phase 4 run", "",
                f"{len(det)} runs compared, max per-image |ΔAbsRel| = {det['max |ΔAbsRel| per image'].max():.2e}.", ""]
    (RESULTS / "analysis.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
