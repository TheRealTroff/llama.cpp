#!/bin/bash
# f16 pick env, DFlash depth 3 (verify width 4), 8K prompt, GGML_FA_VEC_MAX=5 (pick) vs 2 (widths 3-4 batched), mirrored 5/2/2/5.
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
B=/Users/troff/play/llama.cpp-prod; BIN=$B/build/bin; PORT=8097
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf; MD=/Users/troff/play/Qwen3.8-27B-DFlash2-pureQ4_0.gguf
ENV=(GGML_MV_NC=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1 GGML_MV_REPACK=1 GGML_MV_SOA_PIN=1 GGML_MV_SOA_W3=1 GGML_MV_SOA_W4=1 GGML_MV_SOA_W4_R4KP=3 GGML_MV_SOA_W5=4 GGML_MV_SOA_W5_HALF=1 GGML_MV_SOA_WL_XL=1 GGML_METAL_GET_MEMCPY=1 DFLASH_FUSED_INJECT=1 DFLASH_ASYNC_INJECT=1 LLAMA_DRAFT_WINDOW=1024 GGML_MM_ACC_HALF=1 GGML_MM_N64=1)
one() { local vm=$1 label=$2
  env "${ENV[@]}" GGML_FA_VEC_MAX=$vm "$BIN/llama-server" -m "$M" -c 10240 -fa on -ctk f16 -ctv f16 -md "$MD" --spec-type draft-dflash --spec-draft-n-max 3 --port $PORT > /Users/troff/play/kvquant-experiments/results/vecmax-$label.server.log 2>&1 &
  local pid=$!
  for i in $(seq 1 200); do curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 2; done
  python3 -c "import json;print(json.dumps({'prompt':open('/Users/troff/play/benchprompt.txt').read(),'n_predict':600,'temperature':0}))" | curl -s -X POST "http://127.0.0.1:$PORT/completion" -d @- | python3 -c "
import json,sys,hashlib
d=json.load(sys.stdin); t=d['timings']; c=d['content']
acc=100*t.get('draft_n_accepted',0)/t['draft_n'] if t.get('draft_n') else 0
rounds=t['predicted_n']-t.get('draft_n_accepted',0)
print('[%-10s] VEC_MAX=%s %6.3f t/s  round %7.3f ms  acc %5.1f%%  sha %s' % ('$label','$vm',t['predicted_per_second'],t['predicted_ms']/rounds,acc,hashlib.sha1(c.encode()).hexdigest()[:12]))"
  kill -TERM $pid; for i in $(seq 1 25); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5
}
one 5 vm5-a; one 2 vm2-a; one 2 vm2-b; one 5 vm5-b
echo "VECMAX DONE"
