#!/bin/bash
# the pinned verify width in the graph: benchprompt 8K, Turbo4, the line's pick, pinned depth D (width D+1), control vs the
# 16-column generic tile, alternating; then one profiled pair (GGML_METAL_PROFILE=1) (perf/ud-skinny-n16.md)
#   B=<tree> [LINE=ud] [D=15] [PFX=udn16-nov13] [ARMS="ctl1 n16a ctl2 n16b"] [PROF=1] [CTL_ENV=..] [N16_ENV=..] bash ingraph.sh
set -u
export B=${B:?set B=<tree>}
LINE=${LINE:-ud}; D=${D:-15}; PFX=${PFX:-udn16-nov13}; ARMS=${ARMS:-ctl1 n16a ctl2 n16b}; PROF=${PROF:-1}
CTL_ENV=${CTL_ENV:-GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=0}
N16_ENV=${N16_ENV:-GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=1}
export PORT=${PORT:-8097} CENSUS_DECODE_WMAX=16
for arm in $ARMS; do
  case $arm in ctl*) x=$CTL_ENV ;; *) x=$N16_ENV ;; esac
  TAG=$PFX-$arm LINES=$LINE DEPTHS=$D STEPS=anchor EXTRA_ENV="$x" bash $B/perf/run-w8-decomp.sh 2>&1 | grep -E "^\s+\[|ABORT|died|timeout|extra:"
done
if [ "$PROF" = 1 ]; then
  for arm in ctl n16; do
    case $arm in ctl) x=$CTL_ENV ;; *) x=$N16_ENV ;; esac
    TAG=$PFX-prof-$arm LINES=$LINE DEPTHS=$D STEPS=metalprof EXTRA_ENV="$x" bash $B/perf/run-w8-decomp.sh 2>&1 | grep -E "^\s+\[|ABORT|died|timeout|TOTAL|m[12] "
  done
fi
echo INGRAPH-DONE
