set -u
OUT=/tmp/h2h; mkdir -p $OUT; rm -f $OUT/*.txt
B=/Users/troff/play/llama.cpp-prod/build/bin
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
PORT=8090
REQ=$(python3 -c "
import json
p=open('/Users/troff/play/benchprompt.txt').read()
print(json.dumps({'prompt':p,'n_predict':300,'temperature':0}))")

echo '### initial cooldown 180s (thermal) ###'; sleep 180

echo '### llama.cpp: uniform Q4_0 + GGML_MV_NC=2 + GGML_MM_SKINNY=5 + MTP d1 ###'
for i in 1 2 3 4 5; do
  GGML_MV_NC=2 GGML_MM_SKINNY=5 "$B/llama-server" -m "$M" -c 10240 -fa on \
    -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 1 --port $PORT \
    >/tmp/h2h-srv-$i.log 2>&1 &
  pid=$!; ok=0
  for t in $(seq 1 200); do curl -sf -o /dev/null http://127.0.0.1:$PORT/health && { ok=1; break; }; sleep 2; kill -0 $pid 2>/dev/null || break; done
  if [ $ok = 1 ]; then
    echo "$REQ" | curl -s -X POST http://127.0.0.1:$PORT/completion -d @- | python3 -c "
import json,sys
d=json.load(sys.stdin); t=d.get('timings',{})
acc = 100*t.get('draft_n_accepted',0)/t['draft_n'] if t.get('draft_n') else 0
print('%.4f %.1f' % (t.get('predicted_per_second',0), acc))" >> $OUT/llama.txt
  fi
  kill $pid 2>/dev/null; for t in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "  llama run $i done: $(tail -1 $OUT/llama.txt)"
  [ $i -lt 5 ] && { echo '  pause 120s'; sleep 120; }
done

echo '### pause 180s before switching framework ###'; sleep 180

echo '### dflash_mlx 0.1.10+omlx.6: block 5, w4:gs64, adaptive verify ###'
cd /Users/troff/play
/Users/troff/play/omlx/.venv/bin/dflash benchmark \
  --model /Users/troff/play/mlx-models/mlx-community/Qwen3.8-27B-4bit \
  --draft /Users/troff/play/mlx-models/incoai/Qwen3.8-27B-DFlash2 \
  --prompt-file /tmp/btree.jsonl \
  --max-tokens 300 --block-tokens 5 --no-chat-template --no-eos \
  --draft-quant w4:gs64 --only-dflash --repeat 5 --cooldown 120 \
  > $OUT/dflash_raw.txt 2>&1
tail -20 $OUT/dflash_raw.txt
echo "ARTIFACTS: $(ls -dt /Users/troff/play/.artifacts/dflash/benchmarks/*/ | head -1)"
echo '### done ###'
