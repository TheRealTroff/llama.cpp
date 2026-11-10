#!/bin/bash
# Isolated timing of MUL_MAT at arbitrary (type, m, k) shapes, n = 8, under a line's pick env (perf/op-interaction.md, 2026-11-10).
# The GGML_TEST_MM_SHAPES hook of test-backend-ops; timing only (no capture). Reps are mirrored (odd reps forward, even reversed)
# after one discarded warm-up; the table at the end is the per-shape median.
#   B=/Users/troff/play/llama.cpp-prod LINE=q4 SHAPES="q4_0_soa:5120:17408 q4_0_soa:10240:8704" REPS=3 OUT=<dir> perf/run-shape-ladder.sh
# Use: the constant-bytes ladder (m*s, k/s) prices what a finer grid of shorter chains would recover of a small grid's under-fill
# (the split-K ceiling, without the partial-sum combine) on the kernel that already exists.
set -u
B=${B:?set B=<built tree>}; BIN=$B/build/bin/test-backend-ops
LINE=${LINE:?set LINE=q4|ud}; SHAPES=${SHAPES:?set SHAPES="type:m:k ..."}; REPS=${REPS:-3}; N=${N:-8}
OUT=${OUT:?set OUT=<results dir>}; mkdir -p "$OUT"
source "$B/perf/pick.sh"; pick_env "$LINE"
MMSHAPES=$(for s in $SHAPES; do IFS=: read t m k <<<"$s"; printf '%s:%s:%s:%s;' "$t" "$m" "$N" "$k"; done)
run() { # type m k
  (cd "$B" && env GGML_MV_REPACK=2 "${PICK_ENV[@]}" GGML_TEST_MM_SHAPES="$MMSHAPES" "$BIN" perf -o MUL_MAT -b MTL0 -p "type_a=$1,type_b=f32,m=$2,n=$N,k=$3,")
}
echo "binary $BIN ($(stat -f '%Sm' "$BIN")); line $LINE; n=$N; shapes $SHAPES; reps $REPS; env GGML_MV_REPACK=2 ${PICK_ENV[*]}" | tee "$OUT/README.txt"
set -- $SHAPES; IFS=: read t m k <<<"$1"; run "$t" "$m" "$k" > "$OUT/warmup.log" 2>&1
echo "warm-up: $(grep -oE '[0-9.]+ us/run' "$OUT/warmup.log" | tail -1)" | tee -a "$OUT/README.txt"
for rep in $(seq 1 "$REPS"); do
  order="$SHAPES"; [ $((rep % 2)) -eq 0 ] && order=$(echo $SHAPES | tr ' ' '\n' | tail -r | tr '\n' ' ')
  for s in $order; do IFS=: read t m k <<<"$s"; id=$t-m$m-k$k
    run "$t" "$m" "$k" > "$OUT/time-$id-rep$rep.log" 2>&1
    us=$(grep -oE '[0-9.]+ us/run' "$OUT/time-$id-rep$rep.log" | tail -1); nrun=$(grep -c 'us/run' "$OUT/time-$id-rep$rep.log")
    echo "rep$rep $id ${us:-NO-TIMING} (matches $nrun)" | tee -a "$OUT/README.txt"
  done
done
python3 - "$OUT/README.txt" <<'PY' | tee -a "$OUT/README.txt"
import re, sys, statistics, collections
d = collections.OrderedDict()
for ln in open(sys.argv[1]):
    m = re.match(r'rep\d+ (\S+)-m(\d+)-k(\d+) ([\d.]+) us/run \(matches (\d+)\)', ln)
    if m:
        d.setdefault((m.group(1), int(m.group(2)), int(m.group(3))), []).append(float(m.group(4)))
        if m.group(5) != '1': print('WARNING: more than one perf case matched', m.group(0))
print('type            m      k  TG/core   bytes~m*k   median us   spread%   vs first shape of the same type and m*k')
base = {}
for (t, m, k), v in d.items():
    med = statistics.median(v); key = (t, m*k); base.setdefault(key, med)
    print(f"{t:12s} {m:6d} {k:6d}  {m/32/20:6.1f}  {m*k/1e6:9.1f}M  {med:9.1f}   {100*(max(v)-min(v))/med:6.1f}   {med/base[key]:.3f}")
PY
