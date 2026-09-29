#!/bin/bash
# perf/run-skinny-direct-percall.sh - per-call A/B of the direct-A q4_0 SoA skinny tile (perf/skinny-direct-mma.md)
# against the staged kernel: test-backend-ops perf on the three width-6..8 round shapes, arms interleaved, REPS
# passes, the routed pipeline name read from each timing invocation's own output (a missing/identical name = routing
# alarm, not a result).  B = the tree whose build runs (export it: run-prod-pick.sh-style silent defaults are a trap).
#   B=/Users/troff/play/llama.cpp-skinnydm ARMS="0 1 2 3 11 12 13" WIDTHS="6 7 8" REPS=2 perf/run-skinny-direct-percall.sh [TAG]
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
B=${B:?export B=<tree>}
BIN=$B/build/bin/test-backend-ops
TAG=${1:-skinny-direct-$(date +%m%d-%H%M)}
OUT=/Users/troff/play/kvquant-experiments/results/$TAG; mkdir -p "$OUT"
ARMS=${ARMS:-0 1 2 3 11 12 13}
WIDTHS=${WIDTHS:-6 7 8}
REPS=${REPS:-2}
SHAPES=${SHAPES:-"17408:5120 5120:17408 6144:5120"}   # m:k of the round's three q4 projections (w8-decomp-sep18.md)
exec > >(tee "$OUT/percall.log") 2>&1
echo "=== $TAG  tree $B @ $(cd "$B" && git rev-parse --short HEAD)  arms: $ARMS  widths: $WIDTHS  reps: $REPS"
for rep in $(seq 1 $REPS); do
  for w in $WIDTHS; do
    for mk in $SHAPES; do
      m=${mk%%:*}; k=${mk##*:}
      for a in $ARMS; do
        filt="type_a=q4_0_soa,type_b=f32,m=$m,n=$w,k=$k,"
        out=$(cd "$B" && env GGML_MV_REPACK=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_MM_SKINNY_BSPLIT=2 GGML_MM_SKINNY_DIRECT=$a \
              "$BIN" perf -o MUL_MAT -b MTL0 -p "$filt" 2>&1)
        us=$(echo "$out" | grep -oE '[0-9.]+ us/run' | head -1)
        kn=$(echo "$out" | grep -oE 'kernel_mul_mm_skinny[a-z0-9_]*' | sort -u | tr '\n' ' ')
        printf "rep%d w=%d m=%-6d k=%-6d dir=%-2d %-14s %s\n" "$rep" "$w" "$m" "$k" "$a" "${us:-NO-PERF-CASE}" "${kn:-NO-KERNEL-NAME}"
      done
    done
  done
done
echo "--- medians by arm (us/run), per width x shape"
grep -E '^rep' "$OUT/percall.log" | python3 -c '
import sys,re,collections,statistics
d=collections.defaultdict(list); names={}
for l in sys.stdin:
    m=re.match(r"rep\d+ w=(\d+) m=(\d+)\s+k=(\d+)\s+dir=(\d+)\s+([0-9.]+) us/run\s+(.*)",l)
    if not m: continue
    w,mm,k,a,us,kn=m.groups(); d[(int(w),int(mm),int(k),int(a))].append(float(us)); names[int(a)]=kn.strip()
keys=sorted(set((w,mm,k) for (w,mm,k,a) in d)); arms=sorted(set(a for (_,_,_,a) in d))
print("w  m      k      "+" ".join(f"dir={a:<2d}     " for a in arms))
for (w,mm,k) in keys:
    base=statistics.median(d[(w,mm,k,arms[0])]) if (w,mm,k,arms[0]) in d else None
    row=[]
    for a in arms:
        v=d.get((w,mm,k,a))
        if not v: row.append("   -       "); continue
        med=statistics.median(v); pct=f"{100*(med/base-1):+5.1f}%" if base else ""
        row.append(f"{med:7.1f}{pct:>7s}")
    print(f"{w}  {mm:<6d} {k:<6d} "+" ".join(row))
for a in arms: print(f"dir={a}: {names.get(a)}")
'
