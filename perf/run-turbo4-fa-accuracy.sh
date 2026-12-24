#!/bin/bash
# Same deterministic inputs in fresh processes; the routing flags are cached per process.
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/turbo4-accuracy-sep08}
mkdir -p "$OUT"
clang++ -std=c++17 -O3 -ffp-contract=off -DACCELERATE_NEW_LAPACK \
    -I "$B/ggml/include" -I "$B/ggml/src" "$B/perf/turbo4-fa-accuracy.cpp" \
    -L "$B/build/bin" -lggml -lggml-base -framework Accelerate \
    "-Wl,-rpath,$B/build/bin" -o "$B/build/bin/turbo4-fa-accuracy"
COMMON=(GGML_FA_VEC_MAX=3 GGML_FA_MM_NWG=8 GGML_FA_GQA_HEADS=4,6
        GGML_FA_GQA4_NWG=6 GGML_FA_GQA_W3_NWG=13 GGML_FA_QT=1 GGML_FA_QR=8
        GGML_FA_Q16=1 GGML_METAL_LOG_LEVEL=2 TURBO_AUTO_ASYMMETRIC=0)
if [ "$#" = 0 ]; then set -- --suite; fi
for tr in ${ARMS:-9 7}; do
    env "${COMMON[@]}" GGML_FA_TR="$tr" "$B/build/bin/turbo4-fa-accuracy" "$@" \
        > "$OUT/tr$tr.log" 2>&1
    rg 'FIXTURE|ACCURACY|cases passed' "$OUT/tr$tr.log"
done
