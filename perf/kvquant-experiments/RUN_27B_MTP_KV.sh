#!/bin/bash
# Combined MTP x KV-cache-type bench on the 27B — prod branch build.
# Per-request speculative.n_max is compiled out upstream (server-schema.cpp #if 0),
# so each (KV config, depth) pair gets its own server launch. depth "plain" =
# --spec-type none. One request each: raw B-tree prompt, 300 tok, temp 0;
# predicted_per_second is decode-only so no warmup needed.
# Reference (perf/results.md, f16 KV): plain 13.0, n-max=1 17.3, 2: 16.8, 3: 16.0.
#
# Usage: bash RUN_27B_MTP_KV.sh [model.gguf] [tag]
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M="${1:-$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/*/Qwen3.8-27B-Q4_0.gguf 2>/dev/null | head -1)}"
TAG="${2:-q4_0}"
PORT=8077
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"
[ -z "$M" ] && echo "model not found" && exit 1
echo "model: $M"

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 300, 'temperature': 0}))")

run_one() { # $1=kvname $2=ctk $3=ctv $4=TURBO_AUTO_ASYMMETRIC $5=depth(plain|1|2|3)
  local name=$1 ctk=$2 ctv=$3 aa=$4 depth=$5
  local slog="$OUT/mtpkv-$TAG-$name-$depth.server.log"
  local spec_args="--spec-type none"
  [ "$depth" != plain ] && spec_args="--spec-type draft-mtp --spec-draft-n-max $depth"
  TURBO_AUTO_ASYMMETRIC=$aa "$B/llama-server" -m "$M" -c 10240 -fa on \
    -ctk "$ctk" -ctv "$ctv" $spec_args --port $PORT >"$slog" 2>&1 &
  local pid=$!
  for i in $(seq 1 150); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$name/$depth] server died:"; tail -3 "$slog"; return 1; }
  done
  echo "$REQ" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | \
    python3 -c "
import json,sys
d=json.load(sys.stdin)
if 'error' in d:
    print('[$name] depth=$depth: ERROR %s' % json.dumps(d['error'])[:200]); sys.exit(0)
t=d.get('timings',{})
acc=''
if t.get('draft_n'): acc=' acc=%.0f%%' % (100*t.get('draft_n_accepted',0)/t['draft_n'])
print('[$name] depth=$depth: %.1f t/s (prompt %.0f t/s)%s' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), acc))
" || echo "[$name] depth=$depth: request failed"
  # llama-server can hang in Metal teardown on SIGTERM; escalate to SIGKILL and
  # confirm the process (and its ~19 GB) is actually gone before the next launch
  kill $pid 2>/dev/null
  for i in $(seq 1 15); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 2
  [ "$depth" = plain ] && grep -h 'KV buffer size' "$slog" | tail -2 | sed "s/^/[$name] /"
  return 0
}

for depth in plain 1 2 3; do
  run_one f16      f16    f16    1 $depth
done
for depth in plain 1 2 3; do
  run_one q8_0     q8_0   q8_0   1 $depth
done
for depth in plain 1 2 3; do
  run_one turbo4aa turbo4 turbo4 1 $depth
done
for depth in plain 1 2 3; do
  run_one turbo4   turbo4 turbo4 0 $depth
done
for depth in plain 1 2 3; do
  run_one turbo3   turbo3 turbo3 0 $depth
done
echo ALL_DONE
