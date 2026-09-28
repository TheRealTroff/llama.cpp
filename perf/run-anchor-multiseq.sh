#!/bin/bash
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export PROMPT=${PROMPT:-$B/perf/prompts/quickprompt-3000.txt}
for line in q4 ud; do
  for depth in ${DEPTHS:-3}; do
    for arm in 0 1; do
      tag=anchor-multi-$line-d$depth-$arm
      LINE=$line ARM=$arm DEPTH=$depth NPRED=24 NP=2 TRACE=1 LV=5 TAG=$tag \
        "$B/perf/run-anchor-head.sh" >"$OUT/$tag.console.log" 2>&1
      python3 "$B/perf/trim-anchor-trace.py" "$OUT/$tag.trace"
      cat "$OUT/$tag.console.log"
    done
    /Users/troff/play/.venv-convert/bin/python "$B/perf/compare-anchor-head.py" \
      "$OUT/anchor-multi-$line-d$depth-0.trace" "$OUT/anchor-multi-$line-d$depth-1.trace" \
      > "$OUT/anchor-compare-multi-$line-d$depth.txt"
  done
done
