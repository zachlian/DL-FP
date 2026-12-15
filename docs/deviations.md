# Deviations

Both lists go into the final slides: the TA asks to list deviations from the official
implementations (Topic 3) and to explain changes from the proposal (common requirement D).

## 1. Changes from the proposal

| Proposal | Now | Reason |
|---|---|---|
| One 12 GB GPU (8 GB with fp16) | RTX 3060 Ti 8 GB; Depth Pro and Marigold in fp16, batch 1 | Hardware we actually have |
| Marigold LCM for the fast setting | Marigold v1-0 (paper checkpoint) for reproduction + Marigold v1-1 with 1–4 steps for the fast setting | v1-1 is the authors' recommended few-step release; v1-0 matches the paper's numbers |
| Datasets downloaded from cs.nyu.edu / cvlibs.net | Same test images, from the preprocessed evaluation sets released by the Marigold authors | One identical copy of each test set for all models; avoids downloading full KITTI raw |
| ETH3D optional | ETH3D included (454 images, clean accuracy / cross-dataset) | Disk space allowed it |
| Compute estimate 10–20 GPU hours | Updated after the smoke test (`results/smoke_test.csv`) | Measured on our GPU |
| Robustness: blur, noise, low light, JPEG, fog × 3 severities | Same five types: defocus blur, Gaussian noise, RoboDepth "dark", JPEG, fog; severities 1, 3, 5 of RoboDepth's 5 | As planned; 1/3/5 span the RoboDepth range with 3 levels |
| Robustness for "Marigold" | Marigold v1-1, 4 steps (diffusers default) on corrupted images; the paper setting only on clean images | Paper setting is 32–42 s per image → ~200 GPU hours for 15 conditions × 1306 images |

## 2. Deviations from the official implementations

| Model | Official setting | Our setting | Reason |
|---|---|---|---|
| Marigold | Official repo scripts | `diffusers` `MarigoldDepthPipeline` (maintained by the Marigold authors), same checkpoints | One shared Python environment for all models |
| Marigold | fp32 | fp16 | 8 GB GPU |
| Depth Pro | fp32 by default in examples | fp16 | 8 GB GPU |
| Marigold | Official `infer.py` ensembling | diffusers ensembling (same median-based method), seed 1234, 50 steps, ensemble 10, `processing_res 0` | Same paper setting through the shared pipeline |
| Marigold | ETH3D at `processing_res 756` | 760 | diffusers requires a multiple of 8; 0.5 % larger |
| Depth Anything V2 | Evaluation code not released; paper does not state the alignment | LS scale + shift in disparity space (MiDaS / DA V1 protocol), Marigold crops / caps | Closest documented protocol |
| Depth Pro | Paper reports no NYUv2 / KITTI zero-shot numbers | We report raw metric and LS-aligned numbers; reproduction checked on ETH3D δ1 only | Only overlap with the paper |
| All | Each paper's own evaluation code | One shared evaluation code (same crops, masks, depth caps, metrics) | TA rule: identical evaluation protocol |
| Marigold (fast configs) | Paper reports 50 steps × ensemble 10 at native resolution | 1 / 4 / 10 steps at the diffusers default 768 px, no ensemble | Speed–accuracy trade-off; resolution and steps change together (stated in table + figure) |
| Depth Anything V2 | Short side 518, aspect ratio kept (official `infer_image`) | Same | Not a deviation, but KITTI input becomes 1792×518, so KITTI latency is ~3.5× NYU |

## 3. Robustness protocol vs RoboDepth (Phase 4)

We reuse the RoboDepth corruption code path (`imagecorruptions` + RoboDepth's own low-light function,
`src/corruptions.py`) and its robustness metrics, but not its evaluation setup:

| RoboDepth | Ours | Reason |
|---|---|---|
| KITTI-C images resized to 640×192 before corrupting | Corrupted at the resolution the models receive (NYUv2 640×480, KITTI 1216×352) | Same input pipeline as the clean benchmark; foundation models run at high resolution. Pixel-sized corruptions (defocus radius, fog fractal) are therefore relatively milder on KITTI than in KITTI-C |
| Images generated once, global seed 42 | Generated on the fly, seed per image from (corruption, severity, image id) | Every model sees identical pixels; resumed runs regenerate the same images; nothing stored |
| Severities 1–5 (NYU-C: 4 levels) | 1, 3, 5 | GPU budget (~11 h for 3 models × 15 conditions × 1306 images) |
| NYU-C excludes fog | Fog on both NYUv2 and KITTI | Same five corruptions on both datasets |
| Median scaling (self-supervised models), mCE vs MonoDepth2 / AdaBins | Our protocol alignment (LS scale + shift); mCE relative to DA V2-L; mRR as defined by RoboDepth | Same alignment as the clean benchmark; RoboDepth's baselines were not run on our protocol. Numbers are not directly comparable with RoboDepth's tables |

## 4. Extended analysis (Phase 5) vs the proposal

| Proposal | Now | Reason |
|---|---|---|
| A1: raw vs aligned AbsRel = scale error, aligned residual = structure error | Same, plus one more level: the best monotone remap of the prediction (isotonic regression). LS − mono = global non-linear distortion, mono = local structure. Also split by GT depth range (near / mid / far) | Separates "wrong depth curve" (fixable by any global mapping) from "wrong shapes / order"; applies to the relative models too, which have no raw level |
| A2: feed the true focal length to Depth Pro | Depth Pro's depth is exactly linear in the focal length (`infer()`: inverse depth × W / f_px), so the true focal length = prediction × f_gt / f_pred. Checked equal to running the model with the true focal length (clean NYUv2 / KITTI runs `depthpro_fp16_gtfocal`) and applied offline to the corrupted predictions | No extra inference per corrupted condition |
| A2 on ETH3D | Not possible: the ETH3D evaluation set we use (Marigold's) has no intrinsics. Replaced by a per-scene check of whether the LS scale follows 1 / f_pred (one camera per scene) | Missing data |
| B2: align DA V2 to Depth Pro instead of GT | Same LS fit as the protocol, against Depth Pro's prediction, on the Eigen-crop pixels where Depth Pro is inside the dataset depth range; also for Marigold, and with Depth Pro rescaled by the true focal length | The crop is the same for every image (no GT). Fitting on the whole image was worse on NYUv2 because of the white border outside the crop (DA V2-L AbsRel 0.109 vs 0.094 on the first 40 images); this choice was made after that 40-image check |
| Analysis on all severities | Severities 5 and 3 (corrupted runs repeated with every prediction saved, ~0.9 GB per model and condition); severity 1 optional | GPU time; s1 changes little (Phase 4) |
| B1 restoration preprocessing (optional) | Not done | Optional in the proposal; time went to A1–A2 depth and the resolution check |
| — (not in the proposal) | Resolution check: Marigold v1-1 4-step at the input resolution on KITTI (1216 px instead of 768 px), clean + 15 corruption conditions (`results/resolution_check.md`) | Tests the Phase 4 explanation of Marigold's smaller corruption losses on KITTI |
| Qualitative figures: depth maps side by side, error heat maps | `outputs/figures/qual_*.png`; images picked automatically (median / 90th percentile of the mean AbsRel, each model's worst image) | Fixed rule, no hand-picking |

## 5. Robustness remedies (not in the proposal)

| What | Setting | Reason |
|---|---|---|
| Downscaling remedy (`dav2_vitl_half`, `depthpro_fp16_half`) | The corrupted image is shrunk to 0.5x with INTER_AREA before the unchanged model (`src/models/prescale.py`); clean + noise, JPEG, blur, fog at severities 3 and 5 | Follow-up of the resolution check, replaces B1. We do not lower DA V2's `input_size` instead: 266 would be 0.55x on NYUv2 but 0.76x on KITTI, and its cubic resize has no anti-aliasing. Fog, not low light, is the control because RoboDepth's low light adds noise |
| DepthAnything-AC-S vs DA V2-S (`dav2_ac_vits`, `dav2_vits`) | AC weights in the official DA V2 code; all 15 corruption conditions | Same architecture; checked identical to the AC repository's network on the same input tensor. Its `geo_prior_gen.weight` is only used in training. The AC inference script rounds the input width up to a multiple of 14 (NYUv2 700 px), we use DA V2's rounding (686 px) for both models |

Code fix: the official Depth Pro `infer()` fails when `f_px` is a Python float (it calls `f_px.squeeze()`);
our wrapper passes a tensor (`src/models/depthpro.py`). No effect on runs without the true focal length.
