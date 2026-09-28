#!/bin/bash
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export B OUT
for suite in switch mixed; do
    for line in q4 ud; do
        for arm in 0 1; do
            tag=selector-$suite-$line-d3-$arm
            slots=1
            [ "$suite" != mixed ] || slots=2
            ADAPTIVE=0 LINE=$line ARM=$arm DEPTH=3 TAG=$tag SUITE=$suite SLOTS=$slots NPRED=48 \
                PROMPT="$B/perf/prompts/quickprompt-3000.txt" DFLASH_SELECTOR_AUDIT=1 DFLASH_CONF_LOG=1 \
                GGML_METAL_LOG_LEVEL=2 LV=5 "$B/perf/run-selector-check.sh" > "$OUT/$tag.console.log" 2>&1
        done
    done
done
