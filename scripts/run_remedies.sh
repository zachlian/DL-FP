#!/usr/bin/env bash
# Two robustness remedies, on the Phase 4 corruptions (NYUv2 + KITTI). Resumable.
#   half: shrink the corrupted input to 0.5x before DA V2-L / Depth Pro; clean + noise / JPEG / blur
#         (high frequency) + fog (low-frequency control) at severities 3 and 5
#   ac:   DepthAnything-AC-S vs DA V2-S, clean + 5 corruptions x severities 1/3/5
# Tables: python scripts/make_remedies_report.py
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs/remedies
PARTS=${PARTS:-"half ac"}
run() {  # run <config> <dataset> [<corruption> <severity>]
  local name="$1${3:+_$3-s$4}_$2"; local log="outputs/logs/remedies/$name.log"
  echo "=== $name  $(date)"
  $PY scripts/run_eval.py --config "$1" --dataset "$2" ${3:+--corruption "$3" --severity "$4"} > "$log" 2>&1 \
    || { echo "FAILED, see $log"; exit 1; }
  grep -A4 "^ *align" "$log" | tail -4
}
for part in $PARTS; do
  if [ "$part" = half ]; then
    CFGS="dav2_vitl_half depthpro_fp16_half"; CORR="gaussian_noise jpeg_compression defocus_blur fog"; SEVS="5 3"
  else
    CFGS="dav2_vits dav2_ac_vits"; CORR="gaussian_noise dark defocus_blur jpeg_compression fog"; SEVS="5 3 1"
  fi
  for cfg in $CFGS; do for ds in nyuv2 kitti; do run $cfg $ds; done; done
  for s in $SEVS; do for c in $CORR; do for cfg in $CFGS; do
    for ds in nyuv2 kitti; do run $cfg $ds $c $s; done
  done; done; done
done
echo "=== all done $(date)"
