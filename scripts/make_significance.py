"""Paired bootstrap confidence intervals for the main comparisons (CPU only, uses the per-image CSVs in git).

Two resampling schemes, both paired (the same images for both models):
  image   - resample images i.i.d. (ignores that frames of one scene are correlated)
  cluster - resample whole scenes (NYUv2 scene folder, KITTI drive, ETH3D scene); this is the one we report as
            the verdict, because consecutive KITTI frames / images of one room are not independent.

Outputs results/significance.md; its hand-written "## 重點" section is kept when the tables are regenerated.
Usage: python scripts/make_significance.py [--boot 10000]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
ANALYSIS = ROOT / "results" / "analysis"

CORRUPTIONS = ["defocus_blur", "gaussian_noise", "dark", "jpeg_compression", "fog"]
CORR_LABEL = {"defocus_blur": "Defocus blur", "gaussian_noise": "Gaussian noise", "dark": "Low light",
              "jpeg_compression": "JPEG", "fog": "Fog"}
DS_LABEL = {"nyuv2": "NYUv2", "kitti": "KITTI", "eth3d": "ETH3D"}

# protocol alignment of the main table: DA V2 LS in disparity, Marigold / Depth Pro LS in depth
MODELS = {
    "dav2_vitl": ("DA V2-L", "ls_disp"),
    "dav2_vitb": ("DA V2-B", "ls_disp"),
    "dav2_vits": ("DA V2-S", "ls_disp"),
    "depthpro_fp16": ("Depth Pro", "ls_depth"),
    "depthpro_fp16@raw": ("Depth Pro (raw)", "raw"),
    "marigold_v1-0_s50_e10": ("Marigold (paper)", "ls_depth"),
    "marigold_v1-1_s4_e1": ("Marigold 4-step", "ls_depth"),
    "dav2_metric_indoor_vitl@raw": ("DA V2-L metric indoor (raw)", "raw"),
    "dav2_metric_outdoor_vitl@raw": ("DA V2-L metric outdoor (raw)", "raw"),
}


def scene_of(dataset: str, image_id: str) -> str:
    parts = image_id.replace("\\", "/").split("/")
    if dataset == "nyuv2":      # test/kitchen_0004/rgb_0001.png
        return parts[1]
    if dataset == "kitti":      # 2011_09_26/2011_09_26_drive_0002_sync/...
        return parts[1]
    if dataset == "eth3d":      # rgb/office/images/...
        return parts[1]
    raise ValueError(dataset)


def load_run(key: str, dataset: str, corruption: str | None = None, severity: int | None = None):
    """Return {image_id: (abs_rel, delta1)} for the protocol alignment of `key`, or None if missing."""
    config = key.split("@")[0]
    align = MODELS[key][1]
    run = config if corruption is None else f"{config}_{corruption}-s{severity}"
    path = RUNS / run / dataset / "per_image.csv"
    if not path.exists():
        return None
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["align"] == align:
                out[r["id"]] = (float(r["abs_rel"]), float(r["delta1"]))
    return out


def load_analysis(dataset: str, cond: str, model: str, level: str):
    path = ANALYSIS / dataset / f"{cond}.csv"
    if not path.exists():
        return None
    ids = {}
    # analysis rows carry idx, not id; map idx -> id through the clean DA V2-L run (same image order everywhere)
    order = _image_order(dataset)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["level"] == level:
                ids[order[int(r["idx"])]] = (float(r["abs_rel"]), float(r["delta1"]))
    return ids or None


_ORDER: dict[str, list[str]] = {}


def _image_order(dataset: str) -> list[str]:
    if dataset not in _ORDER:
        rows = {}
        with open(RUNS / "dav2_vitl" / dataset / "per_image.csv", newline="") as f:
            for r in csv.DictReader(f):
                rows[int(r["idx"])] = r["id"]
        _ORDER[dataset] = [rows[i] for i in range(len(rows))]
    return _ORDER[dataset]


class Resampler:
    """Pre-drawn bootstrap weights over images: image-level and scene-cluster-level."""

    def __init__(self, dataset: str, ids: list[str], boot: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        n = len(ids)
        scenes = [scene_of(dataset, i) for i in ids]
        uniq = sorted(set(scenes))
        sidx = np.array([uniq.index(s) for s in scenes])
        self.n_images, self.n_scenes = n, len(uniq)
        draws = rng.integers(0, n, size=(boot, n))
        self.w_img = np.zeros((boot, n))
        np.add.at(self.w_img, (np.repeat(np.arange(boot), n), draws.ravel()), 1)
        cdraws = rng.integers(0, len(uniq), size=(boot, len(uniq)))
        ccount = np.zeros((boot, len(uniq)))
        np.add.at(ccount, (np.repeat(np.arange(boot), len(uniq)), cdraws.ravel()), 1)
        self.w_clu = ccount[:, sidx]

    @staticmethod
    def means(w: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Weighted means of columns of x (n_images x k) for every resample -> (boot x k)."""
        return (w @ x) / w.sum(axis=1, keepdims=True)


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def paired(a: dict, b: dict, dataset: str, rs_cache: dict, boot: int, metric: int = 0):
    ids = sorted(set(a) & set(b))
    key = (dataset, tuple(ids))
    if key not in rs_cache:
        rs_cache[key] = Resampler(dataset, ids, boot)
    rs = rs_cache[key]
    xa = np.array([a[i][metric] for i in ids])
    xb = np.array([b[i][metric] for i in ids])
    d = (xa - xb)[:, None]
    di = Resampler.means(rs.w_img, d)[:, 0]
    dc = Resampler.means(rs.w_clu, d)[:, 0]
    better = (xa < xb).mean() if metric == 0 else (xa > xb).mean()
    return dict(n=len(ids), scenes=rs.n_scenes, ma=xa.mean(), mb=xb.mean(), diff=float(d.mean()),
                ci_img=ci(di), ci_clu=ci(dc), win=float(better))


def verdict(r) -> str:
    excl = lambda c: c[0] > 0 or c[1] < 0
    if excl(r["ci_clu"]):
        return "顯著"
    if excl(r["ci_img"]):
        return "僅逐張顯著"
    return "不顯著"


def fmt_ci(c, nd=3):
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def row(label_a, label_b, r, nd=3):
    return (f"| {label_a} vs {label_b} | {r['ma']:.{nd}f} | {r['mb']:.{nd}f} | {r['diff']:+.{nd}f} | "
            f"{fmt_ci(r['ci_img'], nd)} | {fmt_ci(r['ci_clu'], nd)} | {r['win']*100:.0f}% | **{verdict(r)}** |")


HEADER = ("| 比較（A vs B） | A | B | A − B | 95% CI（逐張） | 95% CI（場景） | A 較好的影像比例 | 判定 |\n"
          "|---|---|---|---|---|---|---|---|")


def mrr_boot(dataset: str, keys: list[str], boot: int):
    """Cluster bootstrap of RoboDepth mRR (dataset-level DEE, as in make_robustness_table.py)."""
    sevs = [1, 3, 5]
    data = {}
    for k in keys:
        cols = [load_run(k, dataset)]
        for c in CORRUPTIONS:
            for s in sevs:
                cols.append(load_run(k, dataset, c, s))
        if any(x is None for x in cols):
            return None
        data[k] = cols
    ids = sorted(set.intersection(*[set(col) for k in keys for col in data[k]]))
    rs = Resampler(dataset, ids, boot, seed=1)
    out = {}
    for k in keys:
        X = np.array([[col[i][m] for col in data[k] for m in (0, 1)] for i in ids])  # n x (16*2)

        def mrr_of(means):
            ab, d1 = means[..., 0::2], means[..., 1::2]
            dee = (ab - d1 + 1) / 2
            clean = dee[..., 0]
            per_c = dee[..., 1:].reshape(*dee.shape[:-1], len(CORRUPTIONS), len(sevs)).mean(-1)
            return ((1 - per_c) / (1 - clean)[..., None]).mean(-1)

        point = mrr_of(X.mean(0))
        samp = mrr_of(Resampler.means(rs.w_clu, X))
        out[k] = (float(point), samp)
    return out, rs.n_scenes, len(ids)


def handwritten(path: Path) -> list[str]:
    """Keep the hand-written '## 重點' section (up to the first generated section) of an existing report."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if "## 重點" in text:
            rest = text.split("## 重點", 1)[1]
            if "\n## 1. " not in rest:
                raise ValueError(f"cannot find the end of the '## 重點' section in {path}")
            return ["## 重點" + rest.split("\n## 1. ", 1)[0].rstrip(), ""]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    B = args.boot
    cache: dict = {}
    out_path = ROOT / "results" / "significance.md"
    L = []
    L += ["# 統計顯著性（paired bootstrap）", "",
          f"由 `python scripts/make_significance.py` 產生（{B} 次重抽樣，seed 0）。只用 git 裡的逐張 CSV，不需要 GPU。", "",
          "**方法**：兩個模型在同一組影像上配對，算平均 AbsRel（或 δ1）的差 A − B 與 95% 百分位信賴區間。",
          "兩種重抽樣：逐張（影像獨立同分布）與場景（整個場景一起抽：NYUv2 的場景資料夾、KITTI 的 drive、ETH3D 的場景）。",
          "同一場景的影像高度相關，逐張 CI 會偏窄，所以**判定以場景 CI 為準**：",
          "「顯著」= 場景 CI 不含 0；「僅逐張顯著」= 只有逐張 CI 不含 0，結論要保守說；「不顯著」= 兩者都含 0。",
          "AbsRel 的差為負代表 A 較好；δ1 的差為正代表 A 較好。對齊方式與主表相同（DA V2 在 disparity、Marigold 與 Depth Pro 在 depth 做 LS 對齊）。",
          ""]

    L += handwritten(out_path)

    # 1. clean benchmark
    L += ["## 1. 主表（乾淨影像）", ""]
    pairs = [("dav2_vitl", "depthpro_fp16"), ("dav2_vitl", "marigold_v1-0_s50_e10"),
             ("depthpro_fp16", "marigold_v1-0_s50_e10"), ("marigold_v1-1_s4_e1", "marigold_v1-0_s50_e10"),
             ("dav2_vitl", "dav2_vitb"), ("dav2_vitb", "dav2_vits")]
    for metric, mname in ((0, "AbsRel ↓"), (1, "δ1 ↑")):
        L += [f"### 1{'ab'[metric]}. {mname}", ""]
        for ds in ("nyuv2", "kitti", "eth3d"):
            rows = []
            for a, b in pairs:
                ra, rb = load_run(a, ds), load_run(b, ds)
                if ra and rb:
                    r = paired(ra, rb, ds, cache, B, metric)
                    rows.append(row(MODELS[a][0], MODELS[b][0], r))
                    n, sc = r["n"], r["scenes"]
            if rows:
                L += [f"**{DS_LABEL[ds]}**（{n} 張，{sc} 個場景）", "", HEADER, *rows, ""]

    # 1c. raw metric depth
    L += ["### 1c. 直接輸出 metric（不對齊）", ""]
    for ds, other in (("nyuv2", "dav2_metric_indoor_vitl@raw"), ("kitti", "dav2_metric_outdoor_vitl@raw")):
        ra, rb = load_run("depthpro_fp16@raw", ds), load_run(other, ds)
        if ra and rb:
            rows = [row(MODELS["depthpro_fp16@raw"][0], MODELS[other][0], paired(ra, rb, ds, cache, B, m), 3)
                    .replace("| Depth Pro", f"| ({'AbsRel' if m == 0 else 'δ1'}) Depth Pro") for m in (0, 1)]
            L += [f"**{DS_LABEL[ds]}**", "", HEADER, *rows, ""]

    # 2. robustness
    L += ["## 2. Robustness：每個劣化條件下的兩兩比較（AbsRel）", "",
          "格子內為 A − B 與場景 CI；`*` = 顯著（場景 CI 不含 0），`†` = 僅逐張顯著，無符號 = 不顯著。負值代表前者較好。", ""]
    rob = ["dav2_vitl", "depthpro_fp16", "marigold_v1-1_s4_e1"]
    rpairs = [(0, 1), (0, 2), (1, 2)]
    for ds in ("nyuv2", "kitti"):
        L += [f"### {DS_LABEL[ds]}", "",
              "| 條件 | DA V2-L − Depth Pro | DA V2-L − Marigold 4-step | Depth Pro − Marigold 4-step |",
              "|---|---|---|---|"]
        conds = [(None, None)] + [(c, s) for c in CORRUPTIONS for s in (1, 3, 5)]
        for c, s in conds:
            runs = [load_run(k, ds, c, s) for k in rob]
            if any(x is None for x in runs):
                continue
            cells = []
            for i, j in rpairs:
                r = paired(runs[i], runs[j], ds, cache, B, 0)
                mark = {"顯著": "*", "僅逐張顯著": "†", "不顯著": ""}[verdict(r)]
                cells.append(f"{r['diff']:+.3f}{mark} {fmt_ci(r['ci_clu'])}")
            name = "Clean" if c is None else f"{CORR_LABEL[c]} s{s}"
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")

    # 2b. mRR
    L += ["### mRR 的信賴區間（場景 bootstrap）", "",
          "mRR 依 RoboDepth 定義，用資料集平均的 AbsRel 與 δ1 計算（與 `results/robustness.md` 相同）。", "",
          "| 資料集 | 模型 | mRR | 95% CI | 與 DA V2-L 的差 | 差的 95% CI | 判定 |", "|---|---|---|---|---|---|---|"]
    for ds in ("nyuv2", "kitti"):
        res = mrr_boot(ds, rob, B)
        if res is None:
            continue
        out, nsc, nimg = res
        base_p, base_s = out["dav2_vitl"]
        for k in rob:
            p, s = out[k]
            if k == "dav2_vitl":
                L.append(f"| {DS_LABEL[ds]} | {MODELS[k][0]} | {p:.3f} | {fmt_ci(ci(s))[1:-1].replace('+', '')} | — | — | — |")
            else:
                d = s - base_s
                c = ci(d)
                v = "顯著" if (c[0] > 0 or c[1] < 0) else "不顯著"
                L.append(f"| {DS_LABEL[ds]} | {MODELS[k][0]} | {p:.3f} | {fmt_ci(ci(s))[1:-1].replace('+', '')} | "
                         f"{p - base_p:+.3f} | {fmt_ci(c)} | **{v}** |")
    L.append("")

    # 3. analysis claims
    L += ["## 3. 延伸分析的關鍵結論", ""]
    L += ["### A2：給 Depth Pro 真實焦距（raw AbsRel，A = 真實焦距，B = 自估焦距）", "", HEADER]
    for ds in ("nyuv2", "kitti"):
        for cond in ["clean"] + [f"{c}-s5" for c in CORRUPTIONS]:
            a = load_analysis(ds, cond, "depthpro_fp16", "gtfocal")
            b = load_analysis(ds, cond, "depthpro_fp16", "raw")
            if a and b:
                L.append(row(f"{DS_LABEL[ds]} {cond}", "", paired(a, b, ds, cache, B, 0)).replace(" vs  |", " |"))
    L.append("")
    L += ["### B2：DA V2-L 對齊到 Depth Pro（A）vs Depth Pro raw（B），AbsRel", "", HEADER]
    for ds in ("nyuv2", "kitti"):
        for cond in ["clean"] + [f"{c}-s5" for c in CORRUPTIONS]:
            a = load_analysis(ds, cond, "b2:dav2_vitl", "b2")
            b = load_analysis(ds, cond, "depthpro_fp16", "raw")
            if a and b:
                L.append(row(f"{DS_LABEL[ds]} {cond}", "", paired(a, b, ds, cache, B, 0)).replace(" vs  |", " |"))
    L.append("")

    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out_path}".encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
