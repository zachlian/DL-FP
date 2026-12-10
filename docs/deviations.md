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

## 2. Deviations from the official implementations

| Model | Official setting | Our setting | Reason |
|---|---|---|---|
| Marigold | Official repo scripts | `diffusers` `MarigoldDepthPipeline` (maintained by the Marigold authors), same checkpoints | One shared Python environment for all models |
| Marigold | fp32 | fp16 | 8 GB GPU |
| Depth Pro | fp32 by default in examples | fp16 | 8 GB GPU |
| All | Each paper's own evaluation code | One shared evaluation code (same crops, masks, depth caps, metrics) | TA rule: identical evaluation protocol |
