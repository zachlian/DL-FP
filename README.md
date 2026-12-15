# Benchmarking Monocular Depth Foundation Models: Accuracy, Efficiency, and Robustness

DL 2026 Final Project — Topic 3 (implement and benchmark multiple papers).

We evaluate three monocular depth foundation models zero-shot under one evaluation protocol:

| Model | Venue | Official code | Output |
|---|---|---|---|
| Depth Anything V2 | NeurIPS 2024 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | relative disparity / metric depth |
| Marigold | CVPR 2024 | [prs-eth/Marigold](https://github.com/prs-eth/Marigold) (via `diffusers`) | relative depth |
| Depth Pro | ICLR 2025 | [apple/ml-depth-pro](https://github.com/apple/ml-depth-pro) | metric depth + focal length |

## Environment

Tested on Windows 11, RTX 3060 Ti 8 GB, CUDA 12.4, Python 3.10.

```bash
git clone --recursive https://github.com/zachlian/DL-FP.git
cd DL-FP
conda create -n monodepth python=3.10 -y
conda activate monodepth
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e third_party/ml-depth-pro
```

Pretrained weights are downloaded automatically from Hugging Face on first use into `weights/`
(Marigold goes to the Hugging Face cache).

## Run

All long runs are resumable: run the same command again after an interruption.
Times are for one RTX 3060 Ti (8 GB).

```bash
# Phase 0: check every model runs; writes results/smoke_test.csv
python scripts/smoke_test.py

# Phase 1: data check (RGB-GT overlays in outputs/check_data/, stats in results/data_check.csv)
python scripts/check_data.py

# Phase 2: reproduction gate (~18 h, Marigold paper setting dominates) -> docs/reproduction.md
bash scripts/run_reproduction.sh
python scripts/make_repro_table.py

# Phase 3: benchmark, accuracy + efficiency (~5 h) -> results/benchmark.md, outputs/figures/speed_accuracy.png
bash scripts/run_benchmark.sh
python scripts/make_main_table.py

# Phase 4: robustness, 5 corruptions x severities 1/3/5 (~11 h) -> results/robustness.md
python scripts/check_corruptions.py          # visual check of the corruptions
bash scripts/run_robustness.sh
python scripts/make_robustness_table.py

# Phase 5: extended analysis A1 / A2 / B2 (~8 h GPU + ~1 h CPU) -> results/analysis.md
bash scripts/run_phase5.sh                   # Depth Pro with true focal; corrupted runs with saved predictions
python scripts/run_analysis.py               # per-image decomposition from saved predictions (CPU)
python scripts/make_analysis_report.py
bash scripts/run_resolution_check.sh         # Marigold on KITTI at 1216 px (~2 h) -> results/resolution_check.md
python scripts/make_resolution_check.py
python scripts/make_qualitative.py           # depth / error / corruption / failure figures (ETH3D part: GPU ~1 min)

# Robustness remedies: 0.5x input, DepthAnything-AC-S vs DA V2-S (~8 h) -> results/downscale_remedy.md, results/ac_vs_dav2s.md
bash scripts/run_remedies.sh
python scripts/make_remedies_report.py

# Significance of the main comparisons (paired bootstrap, CPU, ~10 s) -> results/significance.md
python scripts/make_significance.py

# one run by hand, e.g.
python scripts/run_eval.py --config dav2_vitl --dataset nyuv2 [--corruption fog --severity 3] [--gt-focal]
```

## Repository layout

```
src/models/      one wrapper per model, common predict() interface
scripts/         entry points (smoke test, benchmark, robustness, analysis, figures)
results/         per-image metrics and summary tables (CSV)
docs/            deviations from official code, AI usage declaration
third_party/     official repositories as git submodules
data/, weights/  datasets and checkpoints (not in git, not in the submission zip)
```

## Declarations

- External code and pretrained models: see the table above; deviations are listed in `docs/deviations.md`.
- AI usage: see `docs/ai_usage.md`.
