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

```bash
# Phase 0: check every model runs; writes results/smoke_test.csv
python scripts/smoke_test.py
```

More commands are added as the phases are completed (see `PLAN.md`).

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
