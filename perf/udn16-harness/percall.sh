#!/bin/bash
# isolated per-call timing at N columns: the ud pick env, arms base (GGML_MM_SKINNY_GEN_N16=0) and n16 (=1), interleaved
# and mirrored reps after one discarded warm-up (perf/ud-skinny-n16.md). Each arm's log carries its own pipeline name.
#   B=<tree> [LINE=ud] [N=16] [REPS=3] [ARMS="base n16"] [SHAPES="type:m:k ..."] [TAG=percall] bash percall.sh
# an arm is name or name:FLAG=V,FLAG=V (base = N16 off, anything else = N16 on plus its flags)
set -u
B=${B:?set B=<tree>}; LINE=${LINE:-ud}; N=${N:-16}; REPS=${REPS:-3}; TAG=${TAG:-percall}
ARMS=${ARMS:-base n16}
SHAPES=${SHAPES:-iq4_xs_soa:5120:17408 q5_K_soa:5120:17408 q4_K_soa:5120:17408 iq4_xs_soa:17408:5120 q5_K_soa:17408:5120 q5_K_soa:6144:5120 q4_K_soa:5120:10240 q4_K_soa:5120:6144 q6_K_soa:248320:5120 q8_0:48:5120 q6_K:1024:5120}
BIN=$B/build/bin/test-backend-ops
OUT=${R:-/Users/troff/play/kvquant-experiments/results/udn16-nov13}/$TAG-$LINE-n$N; mkdir -p "$OUT"
source "$B/perf/pick.sh"; pick_env "$LINE"
# SHAPES here are type:rows:K as the census prints s0=[K, rows]: m = rows, k = K
MMSHAPES=$(for s in $SHAPES; do IFS=: read t m k <<<"$s"; printf '%s:%s:%s:%s;' "$t" "$m" "$N" "$k"; done)
run() { # arm type m k
  local arm=$1 x="GGML_MM_SKINNY_GEN_N16=1"; local name=${arm%%:*} fl=""
  [ "$name" = base ] && x="GGML_MM_SKINNY_GEN_N16=0"
  [ "$arm" != "$name" ] && fl=$(echo "${arm#*:}" | tr ',' ' ')
  (cd "$B" && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" $x $fl GGML_TEST_MM_SHAPES="$MMSHAPES" "$BIN" perf -o MUL_MAT -b MTL0 -p "type_a=$2,type_b=f32,m=$3,n=$N,k=$4,")
}
: > "$OUT/README.txt"
echo "binary $BIN ($(stat -f '%Sm' "$BIN")), $(git -C $B rev-parse --short HEAD) + $(git -C $B status --porcelain | wc -l | tr -d ' ') dirty; line $LINE; n=$N; arms $ARMS; reps $REPS" | tee -a "$OUT/README.txt"
set -- $SHAPES; IFS=: read t m k <<<"$1"; run base "$t" "$m" "$k" > "$OUT/warmup.log" 2>&1
echo "warm-up: $(grep -oE '[0-9.]+ us/run' "$OUT/warmup.log" | tail -1)" | tee -a "$OUT/README.txt"
for rep in $(seq 1 "$REPS"); do
  arms="$ARMS"; [ $((rep % 2)) -eq 0 ] && arms=$(echo $ARMS | tr ' ' '\n' | tail -r | tr '\n' ' ')
  for s in $SHAPES; do IFS=: read t m k <<<"$s"; id=$t-m$m-k$k
    for arm in $arms; do an=${arm%%:*}
      run "$arm" "$t" "$m" "$k" > "$OUT/time-$id-$an-rep$rep.log" 2>&1
      us=$(grep -oE '[0-9.]+ us/run' "$OUT/time-$id-$an-rep$rep.log" | tail -1); nrun=$(grep -c 'us/run' "$OUT/time-$id-$an-rep$rep.log")
      pl=$(grep -oE 'name = kernel_mul_m[a-z0-9_]*' "$OUT/time-$id-$an-rep$rep.log" | grep -v cvt | sort -u | sed 's/name = //' | tr '\n' ' ')
      echo "rep$rep $id $an ${us:-NO-TIMING} (matches $nrun) $pl" | tee -a "$OUT/README.txt"
    done
  done
done
python3 - "$OUT/README.txt" <<'PY' | tee -a "$OUT/README.txt"
import re, sys, statistics, collections
d = collections.OrderedDict(); pl = {}
for ln in open(sys.argv[1]):
    m = re.match(r'rep\d+ (\S+)-m(\d+)-k(\d+) (\S+) ([\d.]+) us/run \(matches (\d+)\) ?(.*)', ln)
    if m:
        key = (m.group(1), int(m.group(2)), int(m.group(3)))
        d.setdefault(key, collections.OrderedDict()).setdefault(m.group(4), []).append(float(m.group(5)))
        pl[(key, m.group(4))] = m.group(7).strip()
        if m.group(6) != '1': print('WARNING: more than one perf case matched', m.group(0).strip())
print('type            rows      K   arm        median us  spread%   vs base   pipeline')
for key, arms in d.items():
    b = statistics.median(arms['base']) if 'base' in arms else None
    for a, v in arms.items():
        med = statistics.median(v)
        print(f"{key[0]:12s} {key[1]:7d} {key[2]:6d}   {a:8s} {med:10.1f}  {100*(max(v)-min(v))/med:6.1f}   {(med/b if b else 0):.3f}   {pl[(key, a)]}")
PY
