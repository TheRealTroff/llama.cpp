#!/bin/bash
# e2e A/B for GGML_MM_SKINNY_BPF (branch metal-mm-skinny-bprefetch).
#   0 = shipped (16 scalar B loads inside the barrier window)
#   1 = B prefetched into registers a slice ahead, scalar loads
#   3 = 4 float4 B loads, still inside the barrier window
# Full prod pick env in both arms; arms interleaved so session drift cancels.
# Usage: bash RUN_BPF_AB.sh <mode> [n_predict]
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi

MODE=${1:-3}
NPRED=${2:-600}
B=/Users/troff/play/llama.cpp-prod
BIN=$B/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf
PORT=8093
OUT=/Users/troff/play/kvquant-experiments/results
TAG=bpf$MODE-$(date +%m%d-%H%M)
mkdir -p "$OUT"

PICK_ENV=(GGML_MV_NC=2 GGML_MM_SKINNY=5 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1)
SPEC=(-md "$MD" --spec-type draft-dflash --spec-draft-n-max 6)

echo "=== BPF=$MODE e2e A/B: $TAG, n_predict $NPRED ==="
echo "commit : $(cd "$B" && git rev-parse --short HEAD) on $(cd "$B" && git rev-parse --abbrev-ref HEAD) ($(cd "$B" && git status --porcelain | wc -l | tr -d ' ') files dirty)"
echo "binary : $(date -r "$BIN/llama-server" '+%Y-%m-%d %H:%M')"

run_one() {
  local label=$1 bpf=$2
  local slog="$OUT/$TAG-$label.server.log"
  if lsof -ti :$PORT >/dev/null 2>&1; then echo "[$label] ABORT: port busy"; return 1; fi
  env "${PICK_ENV[@]}" GGML_MM_SKINNY_BPF=$bpf "$BIN/llama-server" -m "$M" -c 10240 \
    -fa on -ctk f16 -ctv f16 "${SPEC[@]}" --port $PORT >"$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$label] server died:"; tail -4 "$slog"; return 1; }
  done
  [ $ok = 1 ] || { echo "[$label] health timeout"; kill -9 $pid; return 1; }
  lsof -ti :$PORT 2>/dev/null | grep -qx "$pid" || { echo "[$label] ABORT: foreign listener"; kill -9 $pid 2>/dev/null; return 1; }
  python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': $NPRED, 'temperature': 0}))" \
  | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | python3 -c "
import json,sys,hashlib
d=json.load(sys.stdin)
if 'error' in d: print('[$label] ERROR', json.dumps(d['error'])[:160]); sys.exit(0)
t=d.get('timings',{}); c=d.get('content','')
acc=100*t.get('draft_n_accepted',0)/t['draft_n'] if t.get('draft_n') else 0
print('[%-14s] BPF=$bpf %6.3f t/s  acc=%5.1f%%  n=%d  sha1=%s'
      % ('$label', t.get('predicted_per_second',0), acc, t.get('predicted_n',0),
         hashlib.sha1(c.encode()).hexdigest()[:12]))
"
  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 25); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
}

run_one ctrl-a   0
run_one bpf-a    $MODE
run_one ctrl-b   0
run_one bpf-b    $MODE
