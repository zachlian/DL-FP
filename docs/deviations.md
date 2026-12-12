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
