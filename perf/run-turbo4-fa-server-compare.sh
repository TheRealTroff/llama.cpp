#!/bin/bash
# Fresh, isolated servers; identical manifests except GGML_FA_TR. No capture/profiling.
# Text may change, so token/s includes acceptance/workload changes: not a kernel speed proof.
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
LINE=${LINE:-q4}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/turbo4-server-accuracy-sep08-$LINE}
PORT=${PORT:-8097}
NPRED=${NPRED:-300}
mkdir -p "$OUT"
source "$B/perf/pick.sh"
pick_check "$LINE"
pick_env "$LINE"
pick_args "$LINE"
pick_print "$LINE" > "$OUT/manifest.txt"
git -C "$B" diff > "$OUT/source.diff"
git -C "$B" rev-parse HEAD > "$OUT/base-commit.txt"
pid=''
cleanup() {
    if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; pid=''; fi
}
trap cleanup EXIT
i=0
for tr in ${ARMS:-9 7 7 9}; do
    i=$((i+1))
    if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "port $PORT busy" >&2; exit 1; fi
    label="$i-tr$tr"
    env "${PICK_ENV[@]}" GGML_FA_TR="$tr" GGML_METAL_LOG_LEVEL=2 \
        "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" "${PICK_SPEC[@]}" \
        --host 127.0.0.1 --port "$PORT" -np 1 -lv 5 > "$OUT/$label.server.log" 2>&1 &
    pid=$!
    python3 - "$PORT" "$OUT" "$pid" "$label" "$NPRED" <<'PY'
import hashlib, json, os, sys, time, urllib.request
port, out, pid, label, npred = sys.argv[1:]
base = 'http://127.0.0.1:' + port
for _ in range(180):
    os.kill(int(pid), 0)
    try:
        with urllib.request.urlopen(base + '/health', timeout=2) as r:
            if r.status == 200: break
    except Exception: time.sleep(1)
else: raise RuntimeError('server health timeout')
with open('/Users/troff/play/benchprompt.txt') as f: prompt = f.read()
body = json.dumps(dict(prompt=prompt, n_predict=int(npred), temperature=0, cache_prompt=False)).encode()
with urllib.request.urlopen(urllib.request.Request(base+'/completion', data=body, headers={'Content-Type':'application/json'}), timeout=600) as r:
    data = json.load(r)
with open(out+'/'+label+'.json','w') as f: json.dump(data,f)
if 'error' in data: raise RuntimeError(data['error'])
assert data.get('content'), 'empty completion'
print(label, 'sha256='+hashlib.sha256(data['content'].encode()).hexdigest(), data.get('timings'), flush=True)
PY
    cleanup
done
