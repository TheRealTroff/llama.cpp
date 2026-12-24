#!/bin/bash
# A/B the dflash drafter quant type. Hypothesis: the 19.9 ms/round draft_call is
# inflated ~1.5x because the drafter is Q4_K_M and BOTH small-batch fast paths
# (GGML_MV_NC, GGML_MM_SKINNY) are hard-gated on GGML_TYPE_Q4_0
# (ggml-metal-ops.cpp:2532 and :2579). The drafter's noise block is ne11=6,
# squarely inside skinny's [5,8] window -- which it cannot enter as q4_K.
#
# Alternating A/B/A/B to control for drift. Unprofiled (profiler costs ~15%).
# dflash-prof timers in speculative.cpp report the drafter decode directly.
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
PORT=8092
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"

A_MD=/Users/troff/play/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
B_MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 300, 'temperature': 0}))")

run_one() {
  local label=$1 md=$2 nmax=$3
  local slog="$OUT/draftquant-$label.server.log"
  GGML_MV_NC=2 GGML_MM_SKINNY=5 \
    "$B/llama-server" -m "$M" -md "$md" -c 10240 -fa on \
    -ctk f16 -ctv f16 --spec-type draft-dflash --spec-draft-n-max "$nmax" \
    --port $PORT >"$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$label] server died:"; tail -4 "$slog"; return 1; }
  done
  [ $ok = 1 ] || { echo "[$label] health timeout"; kill -9 $pid; return 1; }

  local res
  res=$(echo "$REQ" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | python3 -c "
import json,sys
d=json.load(sys.stdin)
if 'error' in d: print('ERROR', json.dumps(d['error'])[:160]); sys.exit(0)
t=d.get('timings',{})
acc=100*t.get('draft_n_accepted',0)/t['draft_n'] if t.get('draft_n') else 0
print('%.2f t/s  acc=%.1f%%  draft_n=%d' % (t.get('predicted_per_second',0), acc, t.get('draft_n',0)))
# stash the completion text so we can diff outputs across configs
open('/tmp/out-$label.txt','w').write(d.get('content',''))
")
  local dec
  dec=$(grep -o "noise decode avg [0-9.]*" "$slog" | tail -1 | awk '{print $4}')
  echo "[$label] $res  | drafter noise-decode ${dec:-n/a} ms/round"

  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 25); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
}

for rep in 1 2; do
  echo "--- rep $rep ---"
  run_one "q4km-n5-r$rep"  "$A_MD" 5
  run_one "pq40-n5-r$rep"  "$B_MD" 5
done

echo "--- depth sweep on the winner (optimum moves as drafting cheapens) ---"
for n in 3 7; do
  run_one "pq40-n$n" "$B_MD" $n
done

echo "=== output identity check (temp 0) ==="
for f in /tmp/out-q4km-n5-r1.txt /tmp/out-pq40-n5-r1.txt /tmp/out-pq40-n3.txt; do
  [ -f "$f" ] && echo "$(shasum "$f" | cut -c1-12)  $f"
done
echo "=== done ==="
