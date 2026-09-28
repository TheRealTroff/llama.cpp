#!/bin/bash
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export PROMPT=${PROMPT:-$B/perf/prompts/quickprompt-3000.txt}
# The server's default total verify budget is 8, which caps two slots to depth 3.
export LLAMA_SPEC_SLOT_BUDGET=16
for line in ${PICK_LINES:-q4 ud}; do
  for arm in 0 1; do
    tag=anchor-wide2-$line-d7-$arm
    LINE=$line ARM=$arm DEPTH=7 NPRED=24 NP=2 TRACE=1 LV=5 TAG=$tag \
      "$B/perf/run-anchor-head.sh" >"$OUT/$tag.console.log" 2>&1
    python3 "$B/perf/trim-anchor-trace.py" "$OUT/$tag.trace"
    cat "$OUT/$tag.console.log"
  done
  /Users/troff/play/.venv-convert/bin/python "$B/perf/compare-anchor-head.py" \
    "$OUT/anchor-wide2-$line-d7-0.trace" "$OUT/anchor-wide2-$line-d7-1.trace" 8 2 \
    > "$OUT/anchor-compare-wide2-$line-d7.txt"
done
