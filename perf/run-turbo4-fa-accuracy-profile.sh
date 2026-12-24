#!/bin/bash
# Focused follow-up to the existing Turbo4 FA census; never use captured timing as speed proof.
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/profiles/turbo4-accuracy-sep08}
SKILL=/Users/troff/.codex/skills/metal-gpu-profile/references
PY=/Users/troff/play/.venv-convert/bin/python3
mkdir -p "$OUT"
COMMON=(GGML_FA_VEC_MAX=3 GGML_FA_MM_NWG=8 GGML_FA_GQA_HEADS=4,6
        GGML_FA_GQA4_NWG=6 GGML_FA_GQA_W3_NWG=13 GGML_FA_QT=1 GGML_FA_QR=8
        GGML_FA_Q16=1 GGML_METAL_LOG_LEVEL=2 TURBO_AUTO_ASYMMETRIC=0)
for tr in ${ARMS:-7 12}; do
    case "$tr" in 7) kernel=qtnw ;; 12) kernel=qtnfs2 ;; *) echo 'supported arms: 7 12' >&2; exit 1 ;; esac
    if [ -e "$OUT/tr$tr.gputrace" ] || [ -e "$OUT/tr$tr.replay" ]; then
        echo "profile already exists; select a new OUT: $OUT" >&2; exit 1
    fi
    env "${COMMON[@]}" GGML_FA_TR="$tr" MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=2 \
        "$B/build/bin/test-backend-ops" perf -o FLASH_ATTN_EXT -b MTL0 \
        -p 'hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=8448,nb=4,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=turbo4,type_V=turbo4,' \
        > "$OUT/tr$tr.capture.log" 2>&1
    rg -q "base = 'kernel_flash_attn_ext_${kernel}_turbo4_dk256_dv256'" "$OUT/tr$tr.capture.log"
    trace=$(rg -o '/tmp/perf-metal-[0-9]+\.gputrace' "$OUT/tr$tr.capture.log" | head -1)
    [[ "$trace" =~ ^/tmp/perf-metal-[0-9]+\.gputrace$ ]] && [ -d "$trace" ]
    mv -- "$trace" "$OUT/tr$tr.gputrace"
    python3 "$SKILL/metal-profile-headless.py" "$OUT/tr$tr.gputrace" "$OUT/tr$tr.replay" \
        > "$OUT/tr$tr.replay.log" 2>&1
    python3 "$SKILL/gpuprofiler-stats.py" --all "$OUT/tr$tr.replay/streamData" > "$OUT/tr$tr.stats.txt"
    "$PY" "$B/perf/shaderprof-table.py" "$OUT/tr$tr.replay/raw" --kernel flash_attn_ext --top 30 \
        --json "$OUT/tr$tr.instr.json" > "$OUT/tr$tr.instr.txt" 2>&1
    echo "profiled tr=$tr ($kernel): $OUT"
done
