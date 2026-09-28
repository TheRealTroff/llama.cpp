#!/bin/bash
set -euo pipefail
H=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for line in q4 ud; do
 for depth in 3 7; do
  rep=0
  for arm in 0 1 1 0; do
   rep=$((rep+1))
   bash "$H/inject-run-final.sh" "$line" "$depth" "$arm" "inject-time-$line-d$depth-r$rep-$arm" 300 normal
  done
 done
done
