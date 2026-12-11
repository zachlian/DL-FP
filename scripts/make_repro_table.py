"""Reported-vs-reproduced table: joins results/reported.csv with our run summaries.

    python scripts/make_repro_table.py

Writes results/reproduction.csv and results/reproduction.md. Rows without a finished run
show "pending". Gap = reproduced - reported (AbsRel: + is worse; delta1: - is worse).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import RESULTS  # noqa: E402


def main():
    rep = pd.read_csv(RESULTS / "reported.csv")
    rows = []
    for r in rep.itertuples():
        run_dir = RESULTS / "runs" / r.config / r.dataset
        out = dict(model=r.model, dataset=r.dataset, align=r.align,
                   abs_rel_reported=r.abs_rel, delta1_reported=r.delta1,
                   abs_rel_ours=float("nan"), delta1_ours=float("nan"), n_images=0, status="pending")
        if (run_dir / "summary.csv").exists():
            s = pd.read_csv(run_dir / "summary.csv").set_index("align")
            meta = json.loads((run_dir / "meta.json").read_text())
            if r.align in s.index:
                out.update(abs_rel_ours=s.loc[r.align, "abs_rel"], delta1_ours=s.loc[r.align, "delta1"],
                           n_images=int(s.loc[r.align, "n_images"]),
                           status="done" if meta["n_images"] == meta["n_dataset"] and not meta.get("limit")
                           else f"partial {meta['n_images']}/{meta['n_dataset']}")
        out["abs_rel_gap"] = out["abs_rel_ours"] - r.abs_rel
        out["delta1_gap"] = out["delta1_ours"] - r.delta1
        out["source"] = r.source
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "reproduction.csv", index=False)

    fmt = lambda x: "–" if pd.isna(x) else f"{x:.3f}"  # noqa: E731
    gap = lambda x: "" if pd.isna(x) else f"{x:+.3f}"  # noqa: E731
    lines = ["| Model | Dataset | Align | AbsRel paper | AbsRel ours | Δ | δ1 paper | δ1 ours | Δ | Status |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.model} | {r.dataset} | {r.align} | {fmt(r.abs_rel_reported)} | {fmt(r.abs_rel_ours)} | "
                     f"{gap(r.abs_rel_gap)} | {fmt(r.delta1_reported)} | {fmt(r.delta1_ours)} | {gap(r.delta1_gap)} | "
                     f"{r.status} |")
    (RESULTS / "reproduction.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
