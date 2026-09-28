#!/bin/bash
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export PROMPT=${PROMPT:-$B/perf/prompts/quickprompt-3000.txt}
for line in q4 ud; do
  for depth in 3 7; do
    rep=0
    for arm in 0 1 1 0; do
      rep=$((rep+1))
      tag=anchor-perf-$line-d$depth-$rep-$arm
      LINE=$line ARM=$arm DEPTH=$depth NPRED=${NPRED:-300} TRACE=0 LV=3 TAG=$tag \
        "$B/perf/run-anchor-head.sh" >"$OUT/$tag.console.log" 2>&1
      cat "$OUT/$tag.console.log"
      sleep 2
    done
  done
done
