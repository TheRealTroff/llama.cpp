#!/bin/bash
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
LINE=${LINE:-q4}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/turbo4-fixtures-sep08-$LINE}
PORT=${PORT:-8097}
mkdir -p "$OUT"
if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "port $PORT busy" >&2; exit 1; fi
source "$B/perf/pick.sh"
pick_check "$LINE"
pick_env "$LINE"
pick_args "$LINE"
env "${PICK_ENV[@]}" LLAMA_TRACE_DUMP="$OUT" LLAMA_TRACE_LAYERS=3,31,63 \
    LLAMA_TRACE_DATA_LAYERS=999 LLAMA_TRACE_FA_INPUTS=1 LLAMA_TRACE_MAX_MB=32 \
    "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" "${PICK_SPEC[@]}" \
    --host 127.0.0.1 --port "$PORT" -np 1 -lv 5 > "$OUT/server.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
python3 - "$PORT" "$OUT" "$pid" <<'PY'
import json, os, sys, time, urllib.request
port, out, pid = sys.argv[1:]
base = 'http://127.0.0.1:' + port
for _ in range(180):
    os.kill(int(pid), 0)
    try:
        with urllib.request.urlopen(base + '/health', timeout=2) as r:
            if r.status == 200: break
    except Exception: time.sleep(1)
else: raise RuntimeError('server health timeout')
prompt = os.environ.get('PROMPT')
if prompt is None:
    with open('/Users/troff/play/benchprompt.txt') as f: prompt = f.read()
body = json.dumps(dict(prompt=prompt, n_predict=int(os.environ.get('NPRED', '32')), temperature=0, cache_prompt=False)).encode()
with urllib.request.urlopen(urllib.request.Request(base+'/completion', data=body, headers={'Content-Type':'application/json'}), timeout=600) as r:
    data = json.load(r)
with open(out+'/completion.json','w') as f: json.dump(data,f)
if 'error' in data: raise RuntimeError(data['error'])
print(data.get('timings'))
PY
rg 'attention fixture:' "$OUT/server.log"
