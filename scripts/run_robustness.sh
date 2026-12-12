#!/usr/bin/env bash
# Phase 4 robustness runs: 5 corruptions x 3 severities x 3 models x NYUv2 + KITTI = 90 runs.
# The clean runs of Phases 2-3 are severity 0. Resumable: re-run the same command after an
# interruption; finished runs are skipped without loading the model.
# Time on RTX 3060 Ti: ~42 min per (corruption, severity) for the three models -> ~11 h in total.
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs/robustness
MODELS="dav2_vitl depthpro_fp16 marigold_v1-1_s4_e1"
CORRUPTIONS=${CORRUPTIONS:-"defocus_blur gaussian_noise dark jpeg_compression fog"}
SEVERITIES=${SEVERITIES:-"1 3 5"}
run() {  # run <config> <dataset> <corruption> <severity>
  local log="outputs/logs/robustness/$1_$3-s$4_$2.log"
  echo "=== $1 / $2 / $3 s$4  $(date)"
  $PY scripts/run_eval.py --config "$1" --dataset "$2" --corruption "$3" --severity "$4" > "$log" 2>&1 \
    || { echo "FAILED, see $log"; exit 1; }
  grep -A4 "^ *align" "$log" | tail -4
}
# corruption-major order: an interrupted run still has complete curves for the first corruptions
for c in $CORRUPTIONS; do
  for s in $SEVERITIES; do
    for cfg in $MODELS; do
      for ds in nyuv2 kitti; do run $cfg $ds $c $s; done
    done
  done
done
echo "=== all done $(date)"
