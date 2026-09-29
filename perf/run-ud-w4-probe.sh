#!/bin/bash
# perf/run-ud-w4-probe.sh - ceiling probes of the UD line's width-4 SoA kernels (perf/ud-w4-ceiling.md).
# The pick kernels (iq4_xs v5, q4_K/q5_K v2) with their compute deleted (ld), their FMAs deleted (dq) or their
# activation loads deleted too (wt), timed on the three round shapes at n=4 against the untouched kernel and
# the width-1 reader (n=1). Wrong results by design on the probe arms - the routing proof is that they FAIL
# the correctness test at n=4 and pass at n=1.
#   B=<build dir> TAG=<tag> REPS=2 perf/run-ud-w4-probe.sh
set -euo pipefail
cd "$(dirname "$0")/.."
B=${B:-build}; TAG=${TAG:-udw4probe-$(date +%m%d-%H%M)}; REPS=${REPS:-2}
OUT=${OUT:-$HOME/play/kvquant-experiments/results}
source perf/pick.sh; pick_env ud; export "${PICK_ENV[@]}"
RE='type_a=(iq4_xs|q4_K|q5_K)_soa,type_b=f32,m=(17408|5120),n=(1|4),k=(5120|17408|6144),'
echo "TAG=$TAG B=$B prod=$(git rev-parse --short HEAD) bin=$(stat -f %Sm "$B/bin/test-backend-ops")"
echo "PICK_ENV: ${PICK_ENV[*]}"
for rep in $(seq "$REPS"); do
  for arm in base ld dq wt; do
    if [ "$arm" = base ]; then unset GGML_MV_UD_W4_PROBE; else export GGML_MV_UD_W4_PROBE=$arm; fi
    "$B/bin/test-backend-ops" perf -b MTL0 -o MUL_MAT -p "$RE" > "$OUT/$TAG-$arm-r$rep.txt" 2>&1
    echo "arm=$arm rep=$rep: $(grep -c 'us/run' "$OUT/$TAG-$arm-r$rep.txt") rows"
  done
done
# routing proof
unset GGML_MV_UD_W4_PROBE
"$B/bin/test-backend-ops" test -b MTL0 -o MUL_MAT -p "$RE" > "$OUT/$TAG-route-base.txt" 2>&1 || true
GGML_MV_UD_W4_PROBE=ld "$B/bin/test-backend-ops" test -b MTL0 -o MUL_MAT -p "$RE" > "$OUT/$TAG-route-ld.txt" 2>&1 || true
echo "route: base $(grep -c 'OK$' "$OUT/$TAG-route-base.txt") OK / $(grep -c 'FAIL' "$OUT/$TAG-route-base.txt") FAIL; ld $(grep -c 'OK$' "$OUT/$TAG-route-ld.txt") OK / $(grep -c 'FAIL' "$OUT/$TAG-route-ld.txt") FAIL (expect the n=4 rows to FAIL)"
python3 perf/ud-w4-probe-table.py "$TAG" | tee "$OUT/$TAG-table.txt"
