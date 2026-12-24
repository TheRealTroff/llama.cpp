#!/bin/bash
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/turbo4-accuracy-timing-sep08}
mkdir -p "$OUT"
COMMON=(GGML_FA_VEC_MAX=3 GGML_FA_MM_NWG=8 GGML_FA_GQA_HEADS=4,6
        GGML_FA_GQA4_NWG=6 GGML_FA_GQA_W3_NWG=13 GGML_FA_QT=1 GGML_FA_QR=8
        GGML_FA_Q16=1 GGML_METAL_LOG_LEVEL=2 TURBO_AUTO_ASYMMETRIC=0)
FILTER=${FILTER:-'hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=(8448|24576|98304),nb=(4|5|512),mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=turbo4,type_V=turbo4,'}
i=0
for tr in ${ARMS:-9 7 10 10 7 9}; do
    i=$((i+1))
    env "${COMMON[@]}" GGML_FA_TR="$tr" "$B/build/bin/test-backend-ops" perf \
        -o FLASH_ATTN_EXT -b MTL0 -p "$FILTER" > "$OUT/$i-tr$tr.log" 2>&1
    echo "ARM $i tr=$tr"
    rg 'FLASH_ATTN_EXT\(|runs -|compiling pipeline: base.*flash_attn_ext_' "$OUT/$i-tr$tr.log"
done
