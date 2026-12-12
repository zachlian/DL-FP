"""Phase 4 check: corrupted images look right, are deterministic, and how long they take (CPU).

    python scripts/check_corruptions.py                      # NYUv2 #0 and KITTI #0
    python scripts/check_corruptions.py --idx 100 --n-time 10

Writes outputs/check_data/corruptions_<dataset>_<idx>.jpg (rows = corruption, columns = clean + severities)
and prints the mean corruption time per image.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corruptions import CORRUPTIONS, LABEL, SEVERITIES, corrupt  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.paths import OUTPUTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nyuv2", "kitti"])
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--n-time", type=int, default=5, help="images used for the timing")
    args = ap.parse_args()

    out_dir = OUTPUTS / "check_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        ds = build_dataset(name)
        s = ds[args.idx]
        h, w = s.rgb.shape[:2]
        col_w = 3.2 if h / w > 0.5 else 4.8  # wider panels for KITTI so the row labels fit
        fig, axes = plt.subplots(len(CORRUPTIONS), 1 + len(SEVERITIES),
                                 figsize=(col_w * (1 + len(SEVERITIES)), (col_w * h / w + 0.15) * len(CORRUPTIONS) + 0.5))
        for r, c in enumerate(CORRUPTIONS):
            axes[r, 0].imshow(s.rgb)
            axes[r, 0].set_ylabel(LABEL[c], fontsize=10)
            for k, sev in enumerate(SEVERITIES):
                img = corrupt(s.rgb, c, sev, s.id)
                again = corrupt(s.rgb, c, sev, s.id)
                assert np.array_equal(img, again), f"{c} s{sev} is not deterministic"
                axes[r, k + 1].imshow(img)
                if r == 0:
                    axes[r, k + 1].set_title(f"severity {sev}")
            if r == 0:
                axes[r, 0].set_title("clean")
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{name} #{args.idx} ({w}x{h})", fontsize=12)
        fig.tight_layout()
        path = out_dir / f"corruptions_{name}_{args.idx}.jpg"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"saved {path}")

        samples = [ds[i] for i in range(args.n_time)]
        for c in CORRUPTIONS:
            times = []
            for sev in SEVERITIES:
                t0 = time.perf_counter()
                for x in samples:
                    corrupt(x.rgb, c, sev, x.id)
                times.append((time.perf_counter() - t0) / len(samples))
            print(f"{name:6s} {c:17s} " + "  ".join(f"s{sev} {t:.3f}s" for sev, t in zip(SEVERITIES, times)))
        ds.close()


if __name__ == "__main__":
    main()
