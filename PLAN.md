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
- All data downloaded and checked (NYUv2, KITTI, ETH3D).
- Phase 2 done (`docs/reproduction.md`). Clean-set predictions for NYU/KITTI are in `outputs/preds/` (not in git).
- Phase 3 done: `results/benchmark.md` (`python scripts/make_main_table.py`), figure `outputs/figures/speed_accuracy.png`.
- Next: Phase 4 robustness. Planned scope (proposal): RoboDepth-style corruptions, 5 types × 3 severities (+ clean =
  16 conditions) on NYU 654 + KITTI 652, models DA V2-L, Depth Pro fp16, Marigold v1-1 4 steps (configs already in
  `src/configs.py`). Estimated GPU time ~11 h (Phase 0 numbers) → one overnight background run.
  To do: corruption module (seeded, deterministic), a `--corruption TYPE --severity N` option in `scripts/run_eval.py`
  (run name suffix, clean runs from Phases 2–3 re-used as severity 0), a runner script, then corruption curves
  (AbsRel / δ1 vs severity, per model) and a relative-drop table. Check a few corrupted images visually first.
- Schedule: Phases 0–3 finished 12/11, ahead of the plan (Phase 3–4 slot is 12/16–12/19).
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
- [x] 12/11 Phase 2 reproduction gate — passed, see `docs/reproduction.md`
  - [x] 12/10 `src/align.py`, `src/metrics.py` (equal to Marigold's code on test arrays), `src/configs.py`, `scripts/run_eval.py`
    (per-image CSV for all alignment modes, resumable, fp16 preds in `outputs/preds/`), `results/reported.csv`, `scripts/make_repro_table.py`
  - [x] 12/10 20-image check: DA V2-L NYU AbsRel 0.042 (ls_disp), Depth Pro NYU raw δ1 0.87 — sane
  - [x] 12/11 Full NYU/KITTI runs (`bash scripts/run_reproduction.sh`, ~12 h; Marigold 32 s/img NYU, 42 s/img KITTI at native res)
    - Marigold v1-0: NYU 0.055 / 0.964, KITTI 0.099 / 0.915 — paper 0.055 / 0.964, 0.099 / 0.916 (exact)
    - DA V2-L (ls_disp): NYU 0.043 / 0.979, KITTI 0.080 / 0.944 — paper 0.045 / 0.979, 0.074 / 0.946 (KITTI AbsRel +0.006: explain)
    - Depth Pro: NYU raw δ1 0.935, aligned 0.979; KITTI raw 0.826, aligned 0.963 (no paper numbers)
  - [x] 12/11 ETH3D downloaded (49.4 GB) and checked: 454 samples, RGB-GT aligned (`outputs/check_data/eth3d_samples.jpg`)
  - [x] 12/11 ETH3D runs (~6 h). PC rebooted once on 12/11 06:20 after the NYU/KITTI runs had finished — results intact
    - Marigold ETH3D 0.061 / 0.961 (paper 0.065 / 0.960); DA V2-L 0.052 / 0.983 (paper 0.131 / 0.865, different ETH3D protocol)
    - Depth Pro ETH3D raw δ1 0.334 (paper 0.415): not fp16 (fp32 identical on 50 images); per-image δ1 is bimodal (scale/focal) → A2
  - [x] DA V2-S/B on NYU/KITTI; KITTI gap +0.006..0.009 for all sizes = crop protocol (Garg crop gives 0.069 for V2-L)
- [x] 12/11 Phase 3 benchmark (`bash scripts/run_benchmark.sh`, ~5 h; tables `results/benchmark.md`, figure
  `outputs/figures/speed_accuracy.png`)
  - Added: DA V2-S/B ETH3D, DA V2-L metric indoor (NYU, ETH3D) / outdoor (KITTI, ETH3D), Marigold v1-1 1 / 4 steps,
    v1-0 10 steps (diffusers defaults, 768 px), v1-0 50 steps no ensemble (paper row, matches within 0.006)
  - Accuracy (protocol alignment, AbsRel): best NYU DA V2-L 0.043, KITTI Depth Pro 0.074, ETH3D DA V2-L 0.052
  - Speed: DA V2-S 0.05 s … Marigold paper setting 32–42 s per image; Marigold 1-step is close to its paper setting on
    NYU/ETH3D (0.058 vs 0.055, 0.066 vs 0.061) but not on KITTI (0.131 vs 0.099)
  - Same alignment for all: relative models only make sense in their own output space (DA V2 in depth LS 0.17–0.24,
    Marigold in disparity LS 0.18–0.27) — say this in the slides
  - Raw metric: Depth Pro best on NYU (δ1 0.935); DA V2 metric outdoor best on KITTI (0.849); all metric models
    fail on ETH3D without alignment (δ1 ≤ 0.36) → A2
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
