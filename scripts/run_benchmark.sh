#!/usr/bin/env bash
# Phase 3 benchmark runs (on top of the Phase 2 runs). Resumable: finished runs are skipped.
# Time on RTX 3060 Ti: ~3.5 h (Marigold v1-0 50 steps w/o ensemble ~1.8 h, the rest < 2 h).
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
run() {  # run <config> <dataset>
  local log="outputs/logs/$1_$2.log"
  echo "=== $1 / $2  $(date)"
  $PY scripts/run_eval.py --config "$1" --dataset "$2" > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
  grep -A4 "^ *align" "$log" | tail -5
}
for ds in eth3d; do run dav2_vits $ds; run dav2_vitb $ds; done
# metric DA V2: indoor model on indoor / mixed sets, outdoor model on outdoor / mixed sets
for ds in nyuv2 eth3d; do run dav2_metric_indoor_vitl $ds; done
for ds in kitti eth3d; do run dav2_metric_outdoor_vitl $ds; done
# Marigold fast settings (official diffusers defaults + 1-step v1-1)
for cfg in marigold_v1-1_s1_e1 marigold_v1-1_s4_e1 marigold_v1-0_s10_e1 marigold_v1-0_s50_e1; do
  for ds in nyuv2 kitti eth3d; do run $cfg $ds; done
done
echo "=== all done $(date)"
