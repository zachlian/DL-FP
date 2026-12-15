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
- Phase 4 done: `results/robustness.md` (`python scripts/make_robustness_table.py`), figures
  `outputs/figures/robustness_abs_rel.png`, `robustness_delta1.png`. Findings in the progress log below.
- Phase 5 done (A1, A2, B2): `results/analysis.md` (`python scripts/run_analysis.py` then
  `python scripts/make_analysis_report.py`), figures `outputs/figures/a1_decomposition.png`, `a2_focal_scale.png`,
  `b2_metric.png`. Method: `src/analysis.py`; design choices: `docs/deviations.md` section 4. Findings below.
  Saved corrupted predictions (s3, s5): `outputs/preds/*_savepred/` (~27 GB, not in git; delete after the slides if
  disk is needed — `scripts/run_phase5.sh` regenerates them in ~7.5 h).
- Qualitative figures: `python scripts/make_qualitative.py` → `outputs/figures/qual_*.png` (depth maps + error maps,
  corruption examples, worst cases, ETH3D scale failure). Resolution check: `bash scripts/run_resolution_check.sh`,
  `python scripts/make_resolution_check.py` → `results/resolution_check.md`.
- **Phase 6 (slides, video, submission) is handed over to the teammate: start with `docs/HANDOFF.md`** (file map,
  slide outline, key results, pitfalls, originality table draft, to-do list). Figures and data-check images are in git
  (`outputs/figures/`, `outputs/check_data/`); nothing needs a GPU or the datasets.
- Schedule: Phases 0–5 finished 12/12, well ahead of the plan (Phase 5 slot was 12/20–12/22).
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
- [x] 12/12 Phase 4 robustness (`bash scripts/run_robustness.sh`, 90 runs, 12/11 20:20 → 12/12 07:27, no failures)
  - [x] 12/11 `src/corruptions.py`: RoboDepth definitions (imagecorruptions + RoboDepth's own low-light "dark"),
    defocus blur, Gaussian noise, dark, JPEG, fog × severities 1/3/5; corrupted at model input resolution, seeded per
    image (deterministic, checked). Corruption costs ≤ 0.14 s/img on CPU. Visual check: `outputs/check_data/corruptions_*.jpg`
    (`python scripts/check_corruptions.py`)
  - [x] 12/11 `scripts/run_eval.py --corruption TYPE --severity N` (run `<config>_<type>-s<N>`, preds kept for every
    100th image only), `scripts/run_robustness.sh`, `scripts/make_robustness_table.py` (overview with RoboDepth mRR /
    mCE, per-corruption AbsRel / δ1 / RR tables, Depth Pro raw vs aligned, curves). Tested on 3 images per model
  - [x] RoboDepth metrics (paper Sec. 3.3 + code): DEE = (AbsRel − δ1 + 1)/2, RR = (1 − mean DEE)/(1 − clean DEE),
    mCE vs a baseline model (we use DA V2-L). Protocol differences → `docs/deviations.md` section 3
  - [x] 12/12 Results (protocol alignment; `results/robustness.md`):
    - Overall DA V2-L is the most robust: mRR NYU 0.989 / KITTI 0.972, mean corrupted AbsRel 0.053 / 0.097.
      Depth Pro next (mRR 0.976 / 0.956, mCE 1.37 / 1.13 vs DA V2-L), Marigold v1-1 4 steps last (0.957 / 0.946, mCE 2.14 / 1.90)
    - Rankings change under corruption: clean KITTI Depth Pro beats DA V2-L (0.074 vs 0.080), but with defocus blur
      or JPEG DA V2-L wins; with Gaussian noise Depth Pro stays ahead (s5 0.134 vs 0.152)
    - Each model has its own weak spot: DA V2-L Gaussian noise (s5 NYU +117 %, KITTI +91 % AbsRel); Depth Pro defocus
      blur (s5 +155 % / +119 %, δ1 −9.8 / −18.8 pts); Marigold low light (s5 +137 % / +74 %, δ1 −14 / −20 pts)
    - Degradation is broad, not a few failures: median per-image AbsRel ratio at s5 is close to the mean ratio. Heavy
      tail only for Depth Pro on NYU defocus / fog s5 (mean 0.112 vs median 0.074)
    - Resolution matters: Marigold processes at 768 px, i.e. downsamples KITTI (1216 → 768) but upsamples NYU
      (640 → 768). Its noise / JPEG / blur loss is much smaller on KITTI (+22 / +11 / +25 % mean) than on NYU
      (+58 / +57 / +55 %). DA V2 and Depth Pro upsample both datasets and lose about the same on both
      (e.g. Depth Pro noise +46 / +43 %, JPEG +32 / +32 %). Explanation (hypothesis): downsampling averages out
      high-frequency corruptions. Tested in Phase 5 (resolution check): confirmed
    - Depth Pro metric scale is hurt more than relative depth: KITTI raw AbsRel 0.145 → 0.250–0.285 at s5 for noise /
      dark / JPEG / fog, aligned only 0.074 → 0.087–0.134. Cause: the focal estimate. Median f_pred / f_gt on KITTI
      clean 1.10 → noise s5 1.46, dark s5 1.33, JPEG s5 1.25; on NYU clean 1.00 (median error 0.5 %, suspiciously exact →
      check in A2 whether NYU-like data was in Depth Pro's training set) → JPEG s5 1.16, noise s5 1.13. Fog barely
      moves the focal estimate. → A2
- [x] 12/12 Phase 5 extended analysis (A1, A2, B2)
  - [x] 12/12 Design (from proposal slide 7) + code: `src/analysis.py`, `scripts/run_analysis.py`,
    `scripts/make_analysis_report.py`, `scripts/run_phase5.sh`. Checked: analysis LS level = benchmark per-image
    numbers (≤ 3e-5, fp16 preds); Depth Pro with true focal = prediction × f_gt / f_pred (≤ 0.1 %)
  - [x] Fix: official Depth Pro `infer()` crashes with a float `f_px` → wrapper passes a tensor
  - [x] Sweep `bash scripts/run_phase5.sh` 12/12 11:00 → 18:45, no failures; re-runs equal the Phase 4 runs
    exactly (60 runs, max per-image |ΔAbsRel| = 0). Analysis (CPU) ~25 min for 20 conditions
  - Results under corruption (s3 / s5, `results/analysis.md`):
    - A1, relative models: corruptions add mostly LOCAL STRUCTURE error — DA V2-L 74–100 % of the AbsRel increase;
      Marigold NYU 58–88 %, but on KITTI only 43–68 %: Marigold also bends the global depth curve there
      (dark s5: Δ non-linear 0.043 ≈ Δ local 0.045)
    - A1, Depth Pro: the increase is mostly METRIC SCALE (e.g. NYU noise s5 78 %, KITTI fog s5 88 % of the increase);
      its LS-aligned structure stays good. Exception: defocus blur hits structure (KITTI blur s5: Δ non-linear
      +0.055, Δ local +0.033, scale error even drops) → matches Phase 4 (blur = Depth Pro's weak spot)
    - A1 depth bins: errors grow in all depth ranges, usually most at near range; fog does NOT hurt far depths
      more after LS alignment (NYU DA V2-L fog s5 near ×1.26, far ×1.16). Caveat: per-image LS absorbs global effects
    - A2: the focal head is corruption-sensitive: f_pred/f_gt KITTI 1.10 clean → 1.46 noise s5, 1.33 dark s5;
      NYU 1.00 → 1.13 noise s5, 1.16 JPEG s5; fog (and dark on NYU) barely move it. Per image the scale error
      follows the focal error (corr 0.43–0.61 for noise / dark s5; scatter `a2_focal_scale.png`)
    - A2: the true focal removes much of the metric degradation: KITTI dark s3 0.260 → 0.129, JPEG s5 0.285 → 0.156,
      fog s5 0.249 → 0.134 (δ1 0.588 → 0.841); NYU noise s5 0.275 → 0.173, JPEG s5 0.218 → 0.139
    - A2: but not always: NYU dark / fog / blur keep a correct focal and still double the metric error (the
      focal-free depth scale shifts); KITTI blur s5 and noise s5: true focal does not help or hurts (0.198 → 0.226),
      the focal error cancels an opposite depth-scale shift (also why KITTI blur s5 raw < blur s3 raw)
    - B2 tracks its anchor in every condition (within ~0.02 AbsRel, with either anchor) and never gets near the
      oracle: the metric error is a global scale problem that better relative structure cannot fix. Small gains only
      where Depth Pro's structure suffers (KITTI JPEG s5 0.265 vs 0.285). → For metric depth: known intrinsics +
      Depth Pro is the cheapest fix; B2 adds nothing over Depth Pro raw (negative result, report it)
  - Clean sets, full (A1/A2/B2 done for "clean"; `results/analysis.md`):
    - A1 (AbsRel raw → LS → mono): Depth Pro NYU 0.092 → 0.044 → 0.031, KITTI 0.145 → 0.074 → 0.050;
      DA V2-L LS → mono NYU 0.043 → 0.032, KITTI 0.080 → 0.067; Marigold 4-step 0.059 → 0.042, 0.119 → 0.085.
      Depth Pro's raw error is half metric scale; for all models 67–84 % of the LS error is local structure (mono / LS)
    - A2 NYU: focal almost exact (median f_pred/f_gt 1.000, 90 % within ±1.8 %), true focal changes nothing
      (0.092 → 0.093), but an oracle global scale gives 0.045 → NYU scale error is NOT from the focal estimate
    - A2 KITTI: focal 10 % too large; true focal helps (0.145 → 0.116, δ1 0.826 → 0.861) but an oracle scale gives
      0.062, so focal explains ~35 % of the scale error; per-image corr(focal error, scale error) only 0.27.
      (First 40 images alone showed the opposite — one sequence; don't quote subsets)
    - B2 (relative model fitted to Depth Pro, no GT) is slightly worse than Depth Pro raw: DA V2-L NYU 0.095 vs
      0.092, KITTI 0.155 vs 0.145 (with true focal 0.135 vs 0.116). The anchor's scale error carries over, better
      structure does not compensate. Corrupted conditions may differ (Depth Pro's blur weakness)
    - ETH3D (all 454): scale error is per scene (LS scale 0.86 indoor kicker … 4.1 facade, outdoor scenes worst),
      within-scene correlation with log f_pred only −0.06 → ETH3D failure is a depth-scale failure, not focal
    - Depth Pro training data, confirmed verbatim in the paper (arXiv v2 HTML, Table 15 "usage"): NYUv2, KITTI,
      ETH3D = Testing; ScanNet, ARKitScenes, DIML (indoor) = Train → explains the near-exact NYU focal without NYU
      itself being seen. The paper does not name the FOV-head training sets. Paper Table 1: ETH3D δ1 41.5
  - [x] 12/12 Resolution check (`results/resolution_check.md`): Marigold 4-step on KITTI at the input resolution
    (1216 px) instead of 768 px. Mean AbsRel increase noise +22 → +48 %, JPEG +11 → +30 %, blur +25 → +42 %
    (NYU at 768 px: +58 / +57 / +55 %); fog control +20 → +16 %; low light +38 → +48 % (RoboDepth low light adds
    noise). → Phase 4 hypothesis confirmed: downsampling averages out high-frequency corruption. Clean KITTI is
    better at native resolution (0.101 vs 0.119), so native = more accurate but less robust
  - [x] 12/12 Qualitative figures `outputs/figures/qual_*.png` (`scripts/make_qualitative.py`)
- [x] 12/15 Two remedy experiments (`bash scripts/run_remedies.sh`, 7.6 h; `python scripts/make_remedies_report.py`)
  - Input shrunk to 0.5x (`results/downscale_remedy.md`, `outputs/figures/downscale_remedy.png`): recovers 44 % (NYU) /
    37 % (KITTI) of DA V2-L's noise s5 loss; no JPEG gain; Depth Pro gains little on NYU noise and nothing on KITTI;
    clean KITTI gets worse (+0.003 / +0.005 AbsRel)
  - DepthAnything-AC-S vs DA V2-S (`results/ac_vs_dav2s.md`): gain very small, mRR +0.0012 NYU (significant),
    +0.0017 KITTI (n.s.); clean slightly worse; a larger encoder (V2-L) helps far more
- [x] 12/15 Significance tests by the teammate added (`results/significance.md`, `scripts/make_significance.py`); wording of
  ETH3D δ1, A2 and B2 corrected, HANDOFF section 4 reworded (NYUv2: DA V2-L and Depth Pro tie; KITTI: Depth Pro slightly
  better, not stable across drives). Where older entries above differ, `significance.md` is the current wording
- [ ] Phase 6 slides + video + submission (handed to the teammate, `docs/HANDOFF.md`)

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
