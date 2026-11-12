#!/bin/bash
# forecast 6, in the graph: q4 pinned width 8, anchor + per-op + group-timed profile, control and mode-2 split-K interleaved
set -u
B=/Users/troff/play/llama.cpp-splitk; R=/Users/troff/play/kvquant-experiments/results/splitk-nov10; mkdir -p $R
for arm in ${ARMS:-ctl1 k4a k8a k8b k4b ctl2}; do
  case $arm in ctl*) x="";; k4*) x="GGML_MM_SKINNY_KS=4 GGML_MM_SKINNY_KS_MODE=2";; k8*) x="GGML_MM_SKINNY_KS=8 GGML_MM_SKINNY_KS_MODE=2";; k2*) x="GGML_MM_SKINNY_KS=2 GGML_MM_SKINNY_KS_MODE=2";; esac
  B=$B TAG=${PFX:-skq}-$arm LINES=${LINE:-q4} DEPTHS=7 NPRED=300 STEPS="anchor metalprof metalgroups" EXTRA_ENV="$x" bash $B/perf/run-w8-decomp.sh > $R/${PFX:-skq}-$arm.log 2>&1
  grep -E "anchor|metalprof |metalgroups" $R/${PFX:-skq}-$arm.log | head -3 | sed "s/^/$arm /"
done
echo SPLITK-GRAPH-DONE
