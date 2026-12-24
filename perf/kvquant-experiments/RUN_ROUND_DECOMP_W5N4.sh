#!/bin/bash
# Round decomposition at the 2026-08-28 pick (dflash n4 + w5r4h + v3 + repack).
#
# Four runs, same binary, same prompt, n_predict 300, temp 0:
#   anchor-n4 / anchor-b1 — UNPROFILED, give the real t/s that deflates profiled ticks
#   prof-n4   / prof-b1   — GGML_METAL_PROFILE=1, spec-prof terms + per-op dump
# Per round-decomp-fused.md: per-op dump prints 2-3x, parse only the LAST dump;
# CPU-side terms come from spec-prof deflated by (real round / profiled round).
#
# Usage: bash RUN_ROUND_DECOMP_W5N4.sh <label> [only-substring]
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf
LABEL=${1:-rdw5}
ONLY=${2:-}
PORT=8093
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"

PICK_ENV=(GGML_MV_NC=2 GGML_MM_SKINNY=6 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1
          GGML_MV_REPACK=1 GGML_MV_SOA_W4=1 GGML_MV_SOA_W4_R4KP=3
          GGML_MV_SOA_W5=4 GGML_MV_SOA_W5_HALF=1)

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 300, 'temperature': 0}))")

run_one() {
  local tag=$1 prof=$2; shift 2
  [ -n "$ONLY" ] && case "$tag" in *"$ONLY"*) ;; *) return 0 ;; esac
  local slog="$OUT/rounddecomp-$LABEL-$tag.server.log"
  local extra=()
  [ "$prof" = 1 ] && extra=(GGML_METAL_PROFILE=1)
  echo "=== [$tag] prof=$prof $* ==="
  if lsof -ti :$PORT >/dev/null 2>&1; then
    echo "[$tag] ABORT: port $PORT busy before start (stale server?)"; return 1
  fi
  env "${PICK_ENV[@]}" ${extra[@]+"${extra[@]}"} \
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
print('[$tag] %.3f t/s%s draft_n=%s sha=%s' % (
    t.get('predicted_per_second',0), acc, t.get('draft_n'), sha))
"
  # SIGTERM only: the profile dumps inside ggml_metal_free during teardown.
  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 90); do
    grep -q "ggml_metal_prof: *total ms" "$slog" && break
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  sleep 2
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$tag] log: $slog"
}

run_one anchor-n4 0 -md "$MD" --spec-type draft-dflash --spec-draft-n-max 4
run_one anchor-b1 0 --spec-type none
run_one prof-n4   1 -md "$MD" --spec-type draft-dflash --spec-draft-n-max 4
run_one prof-b1   1 --spec-type none
echo "=== done ==="
