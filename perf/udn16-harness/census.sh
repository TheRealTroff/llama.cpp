#!/bin/bash
# the per-kernel layer of the ud width-16 round with the 16-column generic tile (kernel-census.sh over the profiled pinned depth-15 run)
set -u
export B=${B:?set B=<tree>}
LOG=${LOG:-/Users/troff/play/kvquant-experiments/results/udn16-nov13-prof-n16-ud-d15-metalprof.server.log}
source $B/perf/pick.sh; pick_env ud turbo4
export CENSUS_KV=turbo4 CENSUS_DECODE_WMAX=16
ENVS="${PICK_ENV[*]} GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=1" TOP=${TOP:-14} PHASE=decode bash $B/perf/kernel-census.sh "$LOG" ${TAG:-census-nov13-udn16-w16-dec} 2>&1 | tail -60
echo CENSUS-DONE
