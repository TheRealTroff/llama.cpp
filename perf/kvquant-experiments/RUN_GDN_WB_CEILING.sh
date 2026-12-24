#!/bin/bash
# Ceiling probe for the lazy GDN snapshot writeback lever.
#
# The verify pass copies n_written = min(n_seq_tokens, K) snapshot slots per SSM
# layer into the recurrent cache (48 layers x ~3.0 MB x 7 slots ~= 1.0 GB written +
# 1.0 GB read per round). Only the ACCEPTED position's state is ever restored, so an
# acceptance-aware writeback would copy 1 slot instead of 7.
#
# LLAMA_GDN_WB_SLOTS=1 clamps the copy to one slot. This is DELIBERATELY INCORRECT
# (other rollback groups go stale -> wrong rollback), so e2e t/s and acceptance are
# MEANINGLESS here. The measurement is `spec-prof dec_syn_tg` = verify GPU wait per
# round, which is apples-to-apples because the verify batch shapes are identical
# either way (drafter still drafts n-max tokens regardless of acceptance).
#
# Decision rule: dec_syn_tg should drop ~7-8 ms/round if the traffic is on the
# critical path. Flat => refuted like small-ne01, don't build the real thing.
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
  local label=$1 slots=$2
  local slog="$OUT/gdnwb-$label.server.log"
  env GGML_MV_NC=2 GGML_MM_SKINNY=5 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 \
    ${slots:+LLAMA_GDN_WB_SLOTS=$slots} \
    "$B/llama-server" -m "$M" -c 10240 -fa on -ctk f16 -ctv f16 \
    -md "$MD" --spec-type draft-dflash --spec-draft-n-max 6 \
    --port $PORT >"$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$label] server died:"; tail -4 "$slog"; return 1; }
  done
  [ $ok = 1 ] || { echo "[$label] health timeout"; kill -9 $pid; return 1; }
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
  for i in $(seq 1 25); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "    --- last spec-prof block ---"
  grep -E "spec-prof (draft_call|dec_sub_tg|dec_syn_tg)" "$slog" | tail -3
  sleep 5
}

echo "=== control: correct writeback (all 7 slots) ==="
run_one "base" ""

echo "=== ceiling: 1 slot only (INCORRECT rollback -- timing probe only) ==="
run_one "slots1" 1

echo "=== control repeat ==="
run_one "base2" ""
