#!/usr/bin/env bash
# Resolution check for the Phase 4 hypothesis "Marigold loses less under high-frequency corruptions on
# KITTI because its 768 px processing downsamples KITTI (1216 -> 768) and averages the corruption out".
# Same Marigold v1-1 4-step config, processed at the input resolution (KITTI 1216x352, no downsampling),
# clean + 5 corruptions x severities 1/3/5. Dark and fog (low-frequency) are the control.
# ~1.7 h on RTX 3060 Ti. Resumable. Table: python scripts/make_resolution_check.py
set -e
PY=${PY:-C:/Users/45685/anaconda3/envs/monodepth/python.exe}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs/resolution
CFG=marigold_v1-1_s4_e1_native
run() {  # run <log name> <run_eval args...>
  local log="outputs/logs/resolution/$1.log"; shift
  echo "=== $*  $(date)"
  $PY scripts/run_eval.py --config $CFG --dataset kitti "$@" > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
  grep -A4 "^ *align" "$log" | tail -4
}
run "${CFG}_kitti"
for c in gaussian_noise jpeg_compression defocus_blur dark fog; do
  for s in 1 3 5; do run "${CFG}_$c-s${s}_kitti" --corruption $c --severity $s; done
done
echo "=== all done $(date)"
