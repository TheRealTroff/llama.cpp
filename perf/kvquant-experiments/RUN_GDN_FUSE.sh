#!/bin/bash
# A/B the fused GDN snapshot writeback (GGML_GDN_FUSE_WB=1).
#
# The GDN kernel writes its K snapshots into dst, then a separate CPY moves them
# into the recurrent state cache. Fused, the kernel writes straight to the cache
# and the CPY node is dropped (n_fuse), removing ~2.1 GB/round of traffic.
#
# The ceiling probe (RUN_GDN_WB_CEILING.sh) measured 8.13 ms/round for removing
# 6/7 of that copy, so the full removal should land near ~9.5 ms/round.
#
# Correctness signal: fusion moves the SAME values to the SAME destinations, so
# the completion must stay byte-identical. A changed sha means a real bug.
# Trigger signal: the GDN writeback CPY row must vanish from the profiler dump.
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf
PORT=8093
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 600, 'temperature': 0}))")

run_one() {
  local label=$1 fuse=$2 prof=$3; shift 3
  local slog="$OUT/gdnfuse-$label.server.log"
  if lsof -ti :$PORT >/dev/null 2>&1; then
    echo "[$label] ABORT: port $PORT busy before start (stale server?)"; return 1
  fi
  env GGML_MV_NC=2 GGML_MM_SKINNY=5 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 \
    ${fuse:+GGML_GDN_FUSE_WB=$fuse} ${prof:+GGML_METAL_PROFILE=1} \
    "$B/llama-server" -m "$M" -c 10240 -fa on -ctk f16 -ctv f16 \
    -md "$MD" --spec-type draft-dflash --spec-draft-n-max 6 \
    --port $PORT "$@" >"$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$label] server died:"; tail -4 "$slog"; return 1; }
  done
  [ $ok = 1 ] || { echo "[$label] health timeout"; kill -9 $pid; return 1; }
  # a leftover server on this port would answer /health and we would measure ITS config
  lsof -ti :$PORT 2>/dev/null | grep -qx "$pid" || {
    echo "[$label] ABORT: port $PORT is served by another process, not our server"
    kill -9 $pid 2>/dev/null; return 1; }
  echo "$REQ" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | python3 -c "
import json,sys,hashlib
d=json.load(sys.stdin)
if 'error' in d: print('[$label] ERROR', json.dumps(d['error'])[:160]); sys.exit(0)
t=d.get('timings',{})
acc=100*t.get('draft_n_accepted',0)/t['draft_n'] if t.get('draft_n') else 0
sha=hashlib.sha256(d.get('content','').encode()).hexdigest()[:12]
print('[$label] %.2f t/s  acc=%.1f%%  sha=%s' % (t.get('predicted_per_second',0), acc, sha))
"
  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 90); do
    [ -n "$prof" ] && { grep -q "ggml_metal_prof: *total ms" "$slog" && break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  sleep 2; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "    --- round timers ---"
  grep -E "spec-prof (draft_call|dec_sub_tg|dec_syn_tg)" "$slog" | tail -3
  if [ -n "$prof" ]; then
    echo "    --- GDN writeback CPY rows (should be ABSENT when fused) ---"
    grep "CPY" "$slog" | grep "786432" | tail -3
  fi
  sleep 5
}

echo "=== control: separate CPY ==="
run_one "base" "" ""

echo "=== fused writeback ==="
run_one "fused" 1 ""

echo "=== control repeat ==="
run_one "base2" "" ""

echo "=== profiled pair (trigger check) ==="
run_one "base-prof"  ""  1
run_one "fused-prof" 1   1
