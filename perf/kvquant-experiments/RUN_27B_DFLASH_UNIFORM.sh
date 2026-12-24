#!/bin/bash
# DFlash2 vs built-in MTP on the byte-uniform Q4_0 file, current prod kernels.
# DFlash2's last number (18.8 t/s, n3) predates both the uniform-Q4_0 file and the
# multi-column mv kernel; MTP was re-measured on both (19.9 d4, 19.5 d1+NC2) and
# DFlash2 was not. Same protocol as RUN_27B_MTP_KV.sh: llama-server, raw B-tree
# prompt, 300 tok, temp 0, ctx 10240, f16 KV, one launch per config.
# GGML_MV_REPACK is left OFF everywhere (+15 GB residency for ~0.4 t/s).
#
# Usage: bash RUN_27B_DFLASH_UNIFORM.sh
set -u
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
MD=/Users/troff/play/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
PORT=8078
OUT=/Users/troff/play/kvquant-experiments/results
mkdir -p "$OUT"

REQ=$(python3 -c "
import json
p = open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt': p, 'n_predict': 300, 'temperature': 0}))")

# $1=label $2=spec args $3=env assignments
run_one() {
  local label=$1 spec=$2 envs=$3
  local slog="$OUT/dflashuni-$label.server.log"
  env $envs "$B/llama-server" -m "$M" -c 10240 -fa on \
    -ctk f16 -ctv f16 $spec --port $PORT >"$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 200); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "[$label] server died:"; tail -4 "$slog"; break; }
  done
  if [ $ok = 1 ]; then
    echo "$REQ" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | \
      python3 -c "
import json,sys
d=json.load(sys.stdin)
if 'error' in d:
    print('[$label] ERROR %s' % json.dumps(d['error'])[:200]); sys.exit(0)
t=d.get('timings',{})
acc=''
if t.get('draft_n'): acc=' acc=%.0f%%' % (100*t.get('draft_n_accepted',0)/t['draft_n'])
print('[$label] %.2f t/s (prompt %.0f t/s)%s' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), acc))
" || echo "[$label] request failed"
  fi
  kill $pid 2>/dev/null
  for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 3
}

echo "=== controls ==="
run_one "plain"          "--spec-type none"                              "GGML_MM_SKINNY=4"
run_one "mtp-d4-skinny"  "--spec-type draft-mtp --spec-draft-n-max 4"    "GGML_MM_SKINNY=4"
run_one "mtp-d1-nc2"     "--spec-type draft-mtp --spec-draft-n-max 1"    "GGML_MV_NC=2 GGML_MM_SKINNY=4"

echo "=== dflash2 (skinny routing) ==="
for n in 2 3 4 5; do
  run_one "dflash-n$n-skinny" "-md $MD --spec-type draft-dflash --spec-draft-n-max $n" "GGML_MM_SKINNY=4"
done

echo "=== dflash2 (multi-column mv at N2) ==="
for n in 1 2 3; do
  run_one "dflash-n$n-nc2" "-md $MD --spec-type draft-dflash --spec-draft-n-max $n" "GGML_MV_NC=2 GGML_MM_SKINNY=4"
done

echo "=== done ==="
