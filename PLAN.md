# Project Plan — Benchmarking Monocular Depth Foundation Models

Topic 3 (implement and benchmark multiple papers): Depth Anything V2 (NeurIPS'24), Marigold (CVPR'24), Depth Pro (ICLR'25).
Zero-shot inference with official weights on NYUv2 (654) and KITTI Eigen (652), plus robustness and error analysis.

**Final deadline: 2026/12/28 (Mon.) 23:59** — submit `FP_groupXX.pptx`, `FP_groupXX.zip`, `FP_groupXX.txt` (group number: TBD).

## Schedule

| Dates | Phase | Done when |
|---|---|---|
| 12/10–12/12 | 0 Environment & smoke test | All 3 models run on the 8 GB GPU; measured time / VRAM table |
| 12/10–12/12 | 1 Data | NYUv2 654 + KITTI 652 load with GT, mask, intrinsics; visual check passes |
| 12/13–12/15 | 2 Unified inference + **reproduction gate** | Reported vs reproduced table; gaps explained |
| 12/16–12/19 | 3 Benchmark (accuracy + efficiency) and 4 Robustness | Main table, speed–accuracy plot, corruption curves |
| 12/20–12/22 | 5 Extended analysis (A1, A2, B2; B1 optional) | Error-decomposition figure, B2 table |
| 12/23–12/26 | 6 Slides + video | pptx done, video recorded (≤ 10 min) |
| 12/27–12/28 | Buffer + submission | File names checked, zip without datasets, video public |

Must-do: phases 0–4, A1, A2, B2. Optional: B1, Marigold paper setting on corrupted images. ETH3D (clean only) is in scope now that it is downloaded.

## Start here (handoff for the next session)

- Env: `C:/Users/45685/anaconda3/envs/monodepth/python.exe` (Python 3.10, torch 2.5.1+cu124). Data in `data/`, weights in `weights/` + HF cache.
- ETH3D download may still be running; if `data/eth3d/eth3d.tar.part*` exist, resume with
  `python scripts/download_parallel.py https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/eth3d/eth3d.tar data/eth3d/eth3d.tar --conn 4`
  (same `--conn 4`!), then `python scripts/check_data.py --datasets eth3d`.
- Next: Phase 2. Write `src/align.py` + `src/metrics.py` (port Marigold `script/depth/eval.py` logic: LS scale+shift,
  disparity-space option, clip to dataset range, AbsRel / δ1 / RMSE), then `scripts/run_eval.py` saving per-image metrics CSV.
  Reproduce the papers' NYU/KITTI numbers: DA V2-L (disparity alignment), Marigold v1-0 50 steps × ens 10 at processing_res 0
  (~12.5 h, run overnight), Depth Pro. Look up the reported numbers in each paper and build the reported-vs-reproduced table.
- Log AI usage in `docs/ai_usage.md` and every deviation in `docs/deviations.md` as you go.

## Progress log

- [x] 12/10 Read TA rules (proposal deck + final-project PDF); repo initialised
- [x] 12/10 Phase 0 environment + smoke test (`results/smoke_test.csv`): all configs run on 8 GB, peak ≤ 4.1 GB
  - Per image (NYU / KITTI res): DA V2-L 0.30 / 1.07 s, Depth Pro fp16 0.67 / 0.68 s, Marigold v1-1 4-step 0.60 / 0.28 s,
    Marigold v1-0 paper setting (50 steps × ens 10) 44 / 23 s
  - #params: DA V2 S/B/L 25 / 97 / 335 M, Depth Pro 952 M (proposal said ~500 M — fix in slides), Marigold 1290 M (UNet+VAE+text enc.)
  - Robustness estimate (16 conditions × NYU 654 + KITTI 697): DA V2-L ~4.2 h, Depth Pro ~4.1 h, Marigold 4-step ~2.6 h ≈ 11 h
  - Marigold paper setting on full NYU+KITTI ≈ 12.5 h (one overnight run) for the reproduction table
  - Note: cv2.imread/imwrite fail on non-ASCII paths (桌面) → always use `src/io_utils.py`
- [x] 12/10 Phase 1 data (NYUv2, KITTI): `src/datasets.py` reads the Marigold eval tars directly; 654 / 652 samples,
  RGB–GT alignment checked visually (`outputs/check_data/`), stats in `results/data_check.csv`
  - ETH3D: download slow (server ~1 MB/s, ETA ~10 h, `scripts/download_parallel.py`); check it when done
- [ ] Phase 2 reproduction gate
- [ ] Phase 3 benchmark
- [ ] Phase 4 robustness
- [ ] Phase 5 extended analysis
- [ ] Phase 6 slides + video + submission

## Coverage checklist (what the TA grades)

Common requirements
- [ ] A Motivation — why this topic, limits of existing evaluations
- [ ] B Originality — table of reused / modified / newly added parts; declare external code and pretrained models
- [ ] C Setup & reproducibility — datasets & splits, hyperparameters, hardware, run time, seeds; README reproduces results
- [ ] D Results — metrics + visualizations; **changes from the proposal and why** (e.g. 8 GB GPU instead of 12 GB)
- [ ] E Analysis — failure cases, limitations, future work
- [ ] F AI usage declaration — see `docs/ai_usage.md`

Topic 3 requirements
- [ ] Why these 3 papers; unified loading, preprocessing and evaluation
- [ ] Deviations from the official implementations — see `docs/deviations.md`
- [ ] Reported vs reproduced results, gaps explained
- [ ] Accuracy, speed, memory, #params, robustness (training time / data efficiency: N/A for zero-shot, say so)
- [ ] Equal tuning budget per method (we tune nothing: official default settings for all, say so)
- [ ] At least one evaluation not in the original papers (robustness under corruptions, error decomposition)
- [ ] Which method to use in which situation
- [ ] More than side-by-side tables (A1/A2/B2 analysis)

Submission
- [ ] `FP_groupXX.pptx`, `FP_groupXX.zip` (code + README, no datasets), `FP_groupXX.txt` (public YouTube link)
- [ ] Video ≤ 10 min
- [ ] Peer review done (missing / careless = −5)

## Evaluation protocol (fixed for all models)

Data, masks and alignment follow the Marigold evaluation code (`third_party/Marigold/src/dataset`, `script/depth/eval.py`); implemented in `src/datasets.py`.

| | images | depth range | mask | input to models |
|---|---|---|---|---|
| NYUv2 test | 654 | 1e-3–10 m | Eigen crop [45:471, 41:601] | 640×480 |
| KITTI Eigen test | 652 (697 listed, 45 without GT) | 1e-5–80 m | Eigen crop (relative coords) | benchmark crop 1216×352 |
| ETH3D | 454 | > 1e-5 m | all valid laser points | 6048×4032 (models resize internally) |

- Each model runs at its own native processing resolution; prediction resized to GT resolution (bilinear).
  Marigold paper setting: `processing_res 0` (= input resolution) for NYU/KITTI, 756 for ETH3D — not 768.
- Alignment: least squares scale + shift on valid pixels; after alignment clip to the dataset depth range, then to > 1e-6.
  ETH3D alignment at max 1024 px resolution (as in Marigold).
- Relative models are aligned in their native output space (DA V2: disparity, Marigold: depth), as in their papers. A second table aligns all models in the same space as a check.
- Metric models (Depth Pro, DA V2 metric) are reported both raw and aligned.
- Metrics: AbsRel, δ1, RMSE; latency (median, after warm-up, CUDA sync), peak VRAM, #params.
- Corruptions follow RoboDepth definitions, fixed seeds, generated on the fly (not stored).
- Store per-image metrics for every run; store full depth maps only for the clean sets and a small visualization subset.
