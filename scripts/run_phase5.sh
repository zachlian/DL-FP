#!/usr/bin/env bash
# Phase 5 inference runs (analysis A1, A2, B2). Resumable: re-run the same command after an interruption.
#   1. Depth Pro with the true focal length on the clean sets (A2), ~0.5 h
#   2. Corrupted runs again, now saving every prediction (Phase 4 kept every 100th only), so the
#      analysis script can re-align them offline. Run name gets "_savepred"; its metrics must equal the
#      Phase 4 run (corruptions are seeded per image) -> also a determinism check.
#      Severity 5 first, then 3. ~3.7 h per severity, ~0.9 GB of fp16 predictions per (model, condition).
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs/phase5
MODELS="dav2_vitl depthpro_fp16 marigold_v1-1_s4_e1"
CORRUPTIONS=${CORRUPTIONS:-"defocus_blur gaussian_noise dark jpeg_compression fog"}
SEVERITIES=${SEVERITIES:-"5 3"}
log_tail() { grep -A4 "^ *align" "$1" | tail -4; }

for ds in nyuv2 kitti; do  # ETH3D: no intrinsics in the evaluation set
  log="outputs/logs/phase5/depthpro_fp16_gtfocal_$ds.log"
  echo "=== depthpro_fp16 --gt-focal / $ds  $(date)"
  $PY scripts/run_eval.py --config depthpro_fp16 --dataset "$ds" --gt-focal > "$log" 2>&1 \
    || { echo "FAILED, see $log"; exit 1; }
  log_tail "$log"
done

for s in $SEVERITIES; do
  for c in $CORRUPTIONS; do
    for cfg in $MODELS; do
      for ds in nyuv2 kitti; do
        log="outputs/logs/phase5/${cfg}_$c-s${s}_savepred_$ds.log"
        echo "=== $cfg / $ds / $c s$s (save preds)  $(date)"
        $PY scripts/run_eval.py --config "$cfg" --dataset "$ds" --corruption "$c" --severity "$s" \
          --save-pred yes --tag _savepred > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
        log_tail "$log"
      done
    done
  done
done
echo "=== all done $(date)"
