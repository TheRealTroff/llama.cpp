#!/bin/bash
# Fresh-process ABBA using the canonical server harness and the current line manifest.
set -euo pipefail
B=${B:-/Users/troff/play/llama.cpp-dflash-window-prefill}
LINE=${LINE:-q4}
OUT=/Users/troff/play/kvquant-experiments/results/work-elimination-20260928
for run in a1 b1 b2 a2; do
    arm=0
    case "$run" in b*) arm=1 ;; esac
    name="wp-perf-$LINE-$run"
    B="$B" LINE="$LINE" TAG="work-elimination-20260928/$name" TURBO=1 MULTISLOT=0 VISION=0 \
        ARMS=turbo4-n3-300 EXTRA="DFLASH_WINDOW_PREFILL=$arm" \
        bash "$B/perf/run-prod-pick.sh" > "$OUT/$name.console.log" 2>&1
    cp /tmp/prodpick-turbo4-n3-300.txt "$OUT/$name.txt"
    rg 'n_predict=300' "$OUT/$name.console.log"
    rg 'prompt eval time|        eval time|spec-ev summary' "$OUT/$name-turbo4-n3-300.server.log"
done
