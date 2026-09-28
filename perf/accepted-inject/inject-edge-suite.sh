#!/bin/bash
set -euo pipefail
H=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for line in q4 ud; do
 for depth in 3 7; do
  for arm in 0 1; do bash "$H/inject-run-final.sh" "$line" "$depth" "$arm" "inject-edge-$line-d$depth-$arm" 300 edge; done
 done
done
