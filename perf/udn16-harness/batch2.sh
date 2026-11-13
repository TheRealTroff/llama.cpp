#!/bin/bash
# (1) the pinned widths 9 and 12 in the graph, one alternating pair each; (2) prod's seeded MUL_MAT dumps under today's ud pick env,
# compared as a multiset with the branch's flag-off dumps (the eval list grew, so indices shift; contents must all be found)
set -u
B=/Users/troff/play/llama.cpp-udn16; P=/Users/troff/play/llama.cpp-prod
R=/Users/troff/play/kvquant-experiments/results/udn16-nov13
for D in 8 11; do
  B=$B D=$D PFX=udn16-nov13-w$((D+1)) ARMS="ctl1 n16a ctl2 n16b" PROF=0 bash $B/perf/udn16-harness/ingraph.sh
done
source $P/perf/pick.sh; pick_env ud
d=$R/dump-prod-ud; rm -rf $d; mkdir -p $d
(cd $P && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" GGML_TEST_SEED=7 GGML_TEST_DUMP=$d $P/build/bin/test-backend-ops test -o MUL_MAT -b MTL0) > $R/test-prod-ud.log 2>&1
echo "prod ($(git -C $P rev-parse --short HEAD), binary $(stat -f '%Sm' $P/build/bin/test-backend-ops)): $(grep -E '[0-9]+/[0-9]+ tests passed' $R/test-prod-ud.log | tail -1) dumps $(ls $d | wc -l | tr -d ' ')"
python3 - $d $R/ident-ud/dump-base <<'PY'
import sys, os, hashlib, collections
def ms(d): return collections.Counter(hashlib.sha1(open(os.path.join(d,f),'rb').read()).hexdigest() for f in os.listdir(d))
p, b = ms(sys.argv[1]), ms(sys.argv[2])
missing = p - b
print(f"prod dumps {sum(p.values())}, branch flag-off dumps {sum(b.values())}, prod dumps not found in the branch set: {sum(missing.values())}, extra in branch: {sum((b-p).values())}")
PY
echo BATCH2-DONE
