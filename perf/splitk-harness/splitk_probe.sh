#!/bin/bash
# forecast 6 of perf/splitk-single-op.md: the split-K q4_0 SoA tile, isolated timing, mirrored reps.
#   arms: base | m<mode>k<KS>
set -u
B=/Users/troff/play/llama.cpp-splitk; BIN=$B/build/bin/test-backend-ops
R=${R:-/Users/troff/play/kvquant-experiments/results/splitk-nov10/iso}; mkdir -p $R
ARMS=${ARMS:-"base m1k2 m1k4 m1k8 m2k2 m2k4 m2k8"}
SHAPES=${SHAPES:-"q4_0_soa:5120:17408 q4_0_soa:5120:6144"}
REPS=${REPS:-4}
LINE=${LINE:-q4}
source $B/perf/pick.sh; pick_env $LINE
echo "binary $BIN ($(stat -f '%Sm' "$BIN")) commit $(cd $B && git rev-parse --short HEAD) + $(cd $B && git status --porcelain | wc -l | tr -d ' ') dirty; arms $ARMS; shapes $SHAPES; reps $REPS" | tee $R/README.txt
armenv() { case $1 in base) echo "GGML_MM_SKINNY_KS=0";; m1k*) echo "GGML_MM_SKINNY_KS=${1#m1k} GGML_MM_SKINNY_KS_MODE=1";; m2k*) echo "GGML_MM_SKINNY_KS=${1#m2k} GGML_MM_SKINNY_KS_MODE=2";; esac; }
run() { # arm type m k
  (cd $B && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" $(armenv $1) ${EXTRA:-} GGML_TEST_MM_SHAPES="$2:$3:8:$4;" "$BIN" perf -o MUL_MAT -b MTL0 -p "type_a=$2,type_b=f32,m=$3,n=8,k=$4," 2>&1)
}
set -- $SHAPES; IFS=: read t m k <<<"$1"; run base $t $m $k > $R/warmup.log
for rep in $(seq 1 $REPS); do
  order="$ARMS"; [ $((rep % 2)) -eq 0 ] && order=$(echo $ARMS | tr ' ' '\n' | tail -r | tr '\n' ' ')
  for arm in $order; do
    for s in $SHAPES; do IFS=: read t m k <<<"$s"
      out=$(run $arm $t $m $k); us=$(echo "$out" | grep -oE '[0-9.]+ us/run' | tail -1); np=$(echo "$out" | grep -c '_ks=')
      echo "rep$rep $arm $t-m$m-k$k ${us:-NO-TIMING} kspipes=$np" | tee -a $R/README.txt
    done
  done
done
python3 - $R/README.txt <<'PY' | tee -a $R/README.txt
import re, sys, statistics, collections
d = collections.OrderedDict()
for ln in open(sys.argv[1]):
    m = re.match(r'rep\d+ (\S+) (\S+) ([\d.]+) us/run', ln)
    if m: d.setdefault(m.group(2), collections.OrderedDict()).setdefault(m.group(1), []).append(float(m.group(3)))
for shape, a in d.items():
    mb = statistics.median(a['base']) if 'base' in a else None
    print(shape)
    for arm, v in a.items():
        md = statistics.median(v)
        print(f"  {arm:6s} {md:8.1f} us  spread {100*(max(v)-min(v))/md:4.1f}%  " + (f"ratio {md/mb:.3f}  d {md-mb:+.1f} us" if mb else ''))
PY
echo SPLITK-PROBE-DONE
