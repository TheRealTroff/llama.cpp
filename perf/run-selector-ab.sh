#!/bin/bash
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export B OUT
for line in q4 ud; do
    for depth in 3 7; do
        run=0
        for arm in 0 1 1 0; do
            run=$((run+1))
            tag=selector-perf-$line-d$depth-$run-$arm
            env -u DFLASH_SELECTOR_AUDIT -u DFLASH_CONF_LOG -u GGML_METAL_LOG_LEVEL \
                ADAPTIVE=0 LINE=$line ARM=$arm DEPTH=$depth TAG=$tag NPRED=300 \
                PROMPT="$B/perf/prompts/quickprompt-3000.txt" \
                "$B/perf/run-selector-check.sh" > "$OUT/$tag.console.log" 2>&1
        done
    done
done
