#!/bin/bash
# perf/run-skinny-direct-ingraph.sh - is an isolated per-call saving present INSIDE the graph? control / direct / control /
# direct on the q4 line at fixed depth 7 (every verify at width 8), each arm = the unprofiled anchor (wall GPU wait per round)
# + the GGML_METAL_PROFILE=1 arm (one encoder per op: per-shape us/call with nothing overlapped). Then
# perf/metalprof-ab.py <ctl metalprof.log> <dir metalprof.log>, and ctl-vs-ctl for the noise floor. bash on purpose.
#   B=/Users/troff/play/llama.cpp-skinnydm perf/run-skinny-direct-ingraph.sh
set -u
export B=${B:?export B=<tree>}
export PORT=${PORT:-8097} LINES=q4 DEPTHS=7 STEPS="anchor metalprof" NPRED=${NPRED:-300}
PFX=${1:-sdmprof}
for r in 1 2; do
  echo "##### control r$r  $(date '+%H:%M:%S')";  TAG=$PFX-ctl-r$r "$B/perf/run-w8-decomp.sh"
  echo "##### direct r$r   $(date '+%H:%M:%S')";  TAG=$PFX-dir11-r$r EXTRA_ENV="GGML_MM_SKINNY_DIRECT=11" "$B/perf/run-w8-decomp.sh"
done
echo "##### ALL DONE $(date '+%H:%M:%S')"
