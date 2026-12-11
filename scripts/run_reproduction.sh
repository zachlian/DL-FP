#!/usr/bin/env bash
# Phase 2 reproduction runs on NYUv2, KITTI and ETH3D. Resumable: re-run the same command after an
# interruption; finished runs are skipped without loading the model.
# Time on RTX 3060 Ti: NYU+KITTI ~12 h (Marigold paper setting 32-42 s/img), ETH3D ~5 h.
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
run() {  # run <config> <dataset> [extra args...]
  local log="outputs/logs/$1_$2${3:+_extra}.log"
  echo "=== $*  $(date)"
  $PY scripts/run_eval.py --config "$@" > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
  grep -A4 "^ *align" "$log" | tail -5
}
for cfg in dav2_vitl depthpro_fp16; do
  for ds in nyuv2 kitti eth3d; do
    run $cfg --dataset $ds
  done
done
# Depth Pro paper protocol on ETH3D: metric depth, scored on 0.1-200 m (Depth Pro Table 18)
run depthpro_fp16 --dataset eth3d --depth-range 0.1 200
# Marigold paper setting last: it takes most of the time
for ds in nyuv2 kitti eth3d; do
  run marigold_v1-0_s50_e10 --dataset $ds
done
echo "=== all done $(date)"
