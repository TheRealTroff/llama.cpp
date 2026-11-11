#!/bin/bash
# split-K at the picks' controller config. ud: one recorded pick trace replayed control / split interleaved (same tokens if the
# text holds; a fork shows as desync). Both lines: the canonical free-running arms, interleaved (texts may differ: statistical).
set -u
export B=/Users/troff/play/llama.cpp-splitk
Q=$B/perf/run-fuse-quick.sh
OUT=/Users/troff/play/kvquant-experiments/results/fuse-quick
KS="GGML_MM_SKINNY_KS=8"
for line in ud q4; do
  TAG=skc-nov10-$line; TRACE=$OUT/$TAG.picks; rm -f "$TRACE"
  env TAG=$TAG-rec PICK_LINES=$line ARMS=turbo4-n3 NPRED=1200 LV=5 EXTRA="LLAMA_SPEC_EV_DBG=1 LLAMA_SPEC_EV_TRACE=$TRACE" bash $Q
  echo "recorded $(wc -l < "$TRACE" | tr -d ' ') picks"
  i=0
  for arm in ctl ks ks ctl ctl ks ks ctl; do
    i=$((i+1)); x=""; [ $arm = ks ] && x="$KS"
    env TAG=$TAG-rep$i-$arm PICK_LINES=$line ARMS=turbo4-n3 NPRED=1200 LV=5 EXTRA="LLAMA_SPEC_EV_DBG=1 LLAMA_SPEC_EV_REPLAY=$TRACE $x" bash $Q
    for log in "$OUT"/$TAG-rep$i-$arm-$line-*.server.log; do
      printf "    %s\n" "$(grep -h 'spec-ev: k hist' "$log" | tail -1 | grep -o 'replay \[.*\]' || echo 'replay [NO REPLAYED PICKS]')"
      grep -h "spec-ev: replay" "$log" | grep -i "desync\|exhausted\|cannot" | head -2 | sed 's/^/    /'
    done
  done
done
echo "=== free-running canonical arms (benchprompt), interleaved"
for line in ud q4; do
  i=0
  for arm in ctl ks ks ctl; do
    i=$((i+1)); x=""; [ $arm = ks ] && x="$KS"
    env LINE=$line TURBO=1 MULTISLOT=0 VISION=0 ARMS="pick-n6-600 turbo4-n3-600 turbo4-n3-300" TAG=skc-nov10-free$i-$arm-$line EXTRA="$x" bash $B/perf/run-prod-pick.sh 2>&1 | grep -E "^\[|extra|commit|binary"
  done
done
echo SPLITK-CTRL-DONE
