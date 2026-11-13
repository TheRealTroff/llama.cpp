#!/bin/bash
# seeded dumps of every MUL_MAT eval case: the ud pick env with and without GGML_MM_SKINNY_GEN_N16=1 (perf/ud-skinny-n16.md)
# usage: B=<tree> [LINE=ud] [TAG=ident] [X="FLAG=V ..."] bash ident.sh
set -u
B=${B:?set B=<tree>}; LINE=${LINE:-ud}; TAG=${TAG:-ident}
BIN=$B/build/bin/test-backend-ops
R=${R:-/Users/troff/play/kvquant-experiments/results/udn16-nov13}/$TAG-$LINE; mkdir -p $R
source $B/perf/pick.sh
pick_env $LINE
echo "== $TAG $LINE ($(cd $B && git rev-parse --short HEAD) + $(cd $B && git status --porcelain | wc -l | tr -d ' ') dirty)"
for arm in base n16; do
  x="GGML_MM_SKINNY_GEN_N16=0"; [ $arm = n16 ] && x="GGML_MM_SKINNY_GEN_N16=1"
  d=$R/dump-$arm; rm -rf $d; mkdir -p $d
  (cd $B && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" $x ${X:-} GGML_TEST_SEED=7 GGML_TEST_DUMP=$d "$BIN" test -o MUL_MAT -b MTL0) > $R/test-$arm.log 2>&1
  echo "$LINE $arm: $(grep -E '[0-9]+/[0-9]+ tests passed' $R/test-$arm.log | tail -1) dumps $(ls $d | wc -l | tr -d ' ') n16 pipelines $(grep -c 'skinny_n16' $R/test-$arm.log) metal-init-errors $(grep -c 'failed to initialize the Metal library' $R/test-$arm.log)"
done
same=0; diff=0
for f in $R/dump-base/*.bin; do if cmp -s $f $R/dump-n16/$(basename $f); then same=$((same+1)); else diff=$((diff+1)); echo "DIFF $(basename $f)"; fi; done | head -40
for f in $R/dump-base/*.bin; do if cmp -s $f $R/dump-n16/$(basename $f); then same=$((same+1)); else diff=$((diff+1)); fi; done
echo "$LINE n16 vs base: $same identical, $diff differ"
grep -E "FAIL" $R/test-*.log | head -10
