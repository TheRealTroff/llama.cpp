#!/bin/bash
# the ud port of mode-2 split-K: correctness at the real shapes, isolated timing, base byte identity on both lines, in-graph, KLD
set -u
SP=/private/tmp/claude-501/-Users-troff-play/2bf66571-aac6-4eef-8078-2b7537aef967/scratchpad
B=/Users/troff/play/llama.cpp-splitk; BIN=$B/build/bin/test-backend-ops
R=/Users/troff/play/kvquant-experiments/results/splitk-nov10; mkdir -p $R/ud-eval
source $B/perf/pick.sh
EV="q5_K_soa:5120:8:17408;iq4_xs_soa:5120:8:17408;q4_K_soa:5120:8:17408;q5_K_soa:5120:8:6144;iq4_xs_soa:5120:7:6144;q4_K_soa:5120:6:6144"
echo "== A. ud correctness + seeded dumps at the real shapes ($(cd $B && git rev-parse --short HEAD) + $(cd $B && git status --porcelain | wc -l | tr -d ' ') dirty)"
pick_env ud
for arm in base k2 k4 k8; do
  x="GGML_MM_SKINNY_KS=0"; [ $arm != base ] && x="GGML_MM_SKINNY_KS=${arm#k}"
  d=$R/ud-eval/dump-$arm; rm -rf $d; mkdir -p $d
  (cd $B && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" $x GGML_TEST_MM_EVAL_SHAPES="$EV" GGML_TEST_SEED=7 GGML_TEST_DUMP=$d "$BIN" test -o MUL_MAT -b MTL0 -p 'm=5120,n=[678],k=(17408|6144),') > $R/ud-eval/test-$arm.log 2>&1
  echo "ud $arm: $(grep -E '[0-9]+/[0-9]+ tests passed' $R/ud-eval/test-$arm.log | tail -1) dumps $(ls $d | wc -l | tr -d ' ') ks pipelines $(grep -c '_ks=' $R/ud-eval/test-$arm.log)"
done
python3 - $R/ud-eval <<'PY'
import sys, os, glob, numpy as np
d = sys.argv[1]
for arm in ['k2', 'k4', 'k8']:
    same = 0; worst = 0.0; n = 0
    for f in sorted(glob.glob(f'{d}/dump-base/*.bin')):
        a = np.fromfile(f, dtype=np.float32); b = np.fromfile(f'{d}/dump-{arm}/{os.path.basename(f)}', dtype=np.float32)
        n += 1
        if a.tobytes() == b.tobytes(): same += 1
        else: worst = max(worst, float(np.max(np.abs(a - b))/np.max(np.abs(a))))
    print(f"ud {arm} vs base: {same}/{n} dumps identical, worst max|a-b|/max|a| = {worst:.2e}")
PY
grep -E "FAIL|NMSE" $R/ud-eval/test-*.log | head -5
echo "== B. ud isolated timing"
LINE=ud R=$R/iso-ud ARMS="base m2k2 m2k4 m2k8" SHAPES="q5_K_soa:5120:17408 iq4_xs_soa:5120:17408 q4_K_soa:5120:17408 q5_K_soa:5120:6144" REPS=4 bash $SP/splitk_probe.sh | sed -n '/^q5_K_soa-m5120-k17408$/,$p'
echo "== C. ud in the graph (pinned width 8)"
LINE=ud PFX=sku ARMS="ctl1 k8a k8b ctl2" bash $SP/splitk_graph.sh
echo "== D. base byte identity on both lines (KS unset) against the dumps of the r16 probe's base arm (the prod kernels)"
for line in ud q4; do
  pick_env $line
  d=$R/dump-$line-base; rm -rf $d; mkdir -p $d
  (cd $B && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" GGML_TEST_SEED=7 GGML_TEST_DUMP=$d "$BIN" test -o MUL_MAT -b MTL0) > $R/test-$line-base.log 2>&1
  same=0; diff=0; ref=/Users/troff/play/kvquant-experiments/results/opinteract-nov10/r16/dump-$line-base
  for f in $ref/*.bin; do if cmp -s $f $d/$(basename $f); then same=$((same+1)); else diff=$((diff+1)); fi; done
  echo "$line base: $(grep -E '[0-9]+/[0-9]+ tests passed' $R/test-$line-base.log | tail -1); dumps $(ls $d | wc -l | tr -d ' ') vs prod-kernel dumps $(ls $ref | wc -l | tr -d ' '): $same identical, $diff differ"
done
echo "== E. ud pairwise decode KLD at width 8"
LINE=ud KSS="8" bash $SP/kld_splitk.sh | grep -E "^---|Mean +KLD|Maximum KLD|99.9% +KLD|Same top|RMS"
echo UD-CHAIN-DONE
