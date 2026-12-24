#!/bin/bash
# Re-derive the round decomposition at the current prod pick (post GDN-fusion).
#
# Two profiled runs on the same binary (draft-sink-window @ e335471f):
#   n6    — uniform Q4_0 + pure-Q4_0 drafter + MV_NC=2 SKINNY=5 FA_VEC_MAX=5 FA_MM_NWG=8 GDN_FUSE_WB=1, dflash n-max 6
#   b1    — same envs, --spec-type none (batch-1 floor)
# The per-op dump prints 2-3x (global g_prof_entries, one Metal ctx per model):
# parse only the LAST dump. If "ts factor = 1.000" appears, absolute ms are
# meaningless — use shares only.
#
# Usage: bash RUN_ROUND_DECOMP.sh <label>
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf
LABEL=${1:-rd}
PORT=8093
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 300, 'temperature': 0}))")

run_one() {
  local tag=$1; shift
  local slog="$OUT/rounddecomp-$LABEL-$tag.server.log"
  echo "=== [$tag] $* ==="
  if lsof -ti :$PORT >/dev/null 2>&1; then
    echo "[$tag] ABORT: port $PORT busy before start (stale server?)"; return 1
  fi
  env GGML_MV_NC=2 GGML_MM_SKINNY=5 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 \
  GGML_GDN_FUSE_WB=1 GGML_METAL_PROFILE=1 \
    "$B/llama-server" -m "$M" -c 10240 -fa on -ctk f16 -ctv f16 \
    --port $PORT "$@" >"$slog" 2>&1 &
  local pid=$!

  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$tag] server died:"; tail -5 "$slog"; return 1; }
  done
  [ $ok = 1 ] || { echo "[$tag] health timeout"; kill -9 $pid; return 1; }
  lsof -ti :$PORT 2>/dev/null | grep -qx "$pid" || {
    echo "[$tag] ABORT: port $PORT is served by another process, not our server"
    kill -9 $pid 2>/dev/null; return 1; }

  echo "$REQ" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | python3 -c "
import json,sys,hashlib
d=json.load(sys.stdin)
if 'error' in d: print('[$tag] ERROR', json.dumps(d['error'])[:200]); sys.exit(0)
t=d.get('timings',{})
acc=' acc=%.1f%%' % (100*t.get('draft_n_accepted',0)/t['draft_n']) if t.get('draft_n') else ''
sha=hashlib.sha256(d.get('content','').encode()).hexdigest()[:12]
print('[$tag] %.2f t/s (PROFILED, inflated)%s draft_n=%s sha=%s' % (
    t.get('predicted_per_second',0), acc, t.get('draft_n'), sha))
"
  # SIGTERM only: the profile dumps inside ggml_metal_free during teardown.
  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 90); do
    grep -q "ggml_metal_prof: *total ms" "$slog" && { echo "[$tag] profile dumped"; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  sleep 2
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$tag] log: $slog"
}

run_one n6 -md "$MD" --spec-type draft-dflash --spec-draft-n-max 6
run_one b1 --spec-type none
