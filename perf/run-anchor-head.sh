#!/bin/bash
# One fresh-process arm; source the production manifest for model and routing flags.
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
LINE=${LINE:-q4} ARM=${ARM:-0} DEPTH=${DEPTH:-3} NPRED=${NPRED:-96}
TAG=${TAG:-anchor-$LINE-d$DEPTH-$ARM} PORT=${PORT:-8093} LV=${LV:-3}
export PICK_SPEC_EV=${PICK_SPEC_EV:-0}
source "$B/perf/pick.sh"
pick_env "$LINE"; pick_args "$LINE"
PROMPT_FILE=$(pick_prompt "${PROMPT:-/Users/troff/play/benchprompt.txt}")
mkdir -p "$OUT"
if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "Port $PORT busy" >&2; exit 1; fi
extra=("DFLASH_ANCHOR_HEAD_PRUNE=$ARM")
if [ "${TRACE:-0}" = 1 ]; then
  mkdir -p "$OUT/$TAG.trace"
  extra+=("LLAMA_TRACE_DUMP=$OUT/$TAG.trace" "LLAMA_TRACE_LAYERS=" "LLAMA_TRACE_MAX_MB=16")
fi
pid=
cleanup() {
  if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM
printf 'line=%s arm=%s depth=%s npred=%s\n' "$LINE" "$ARM" "$DEPTH" "$NPRED"
env "${PICK_ENV[@]}" "${extra[@]}" \
  "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" \
  -md "$PICK_DRAFTER" --spec-type draft-dflash --spec-draft-n-max "$DEPTH" \
  -lv "$LV" --port "$PORT" -np "${NP:-1}" >"$OUT/$TAG.server.log" 2>&1 &
pid=$!
healthy=0
for ((i=0;i<300;i++)); do
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then healthy=1; break; fi
  if ! kill -0 "$pid" 2>/dev/null; then tail -30 "$OUT/$TAG.server.log"; exit 1; fi
  sleep 1
done
[ "$healthy" = 1 ]
python3 - "$PORT" "$PROMPT_FILE" "$NPRED" "$OUT/$TAG.json" "${NP:-1}" <<'PY'
import concurrent.futures, hashlib, json, sys, urllib.request
port, prompt, n, out, np = sys.argv[1:]
def run(slot):
    body = json.dumps(dict(prompt=open(prompt).read(), n_predict=int(n), temperature=0, seed=1234, cache_prompt=False, return_tokens=True, id_slot=slot)).encode()
    req = urllib.request.Request('http://127.0.0.1:'+port+'/completion', data=body, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r: return json.load(r)
with concurrent.futures.ThreadPoolExecutor() as ex: results=list(ex.map(run, range(int(np))))
json.dump(results, open(out,'w'), indent=2)
for d in results:
    assert d.get('timings',{}).get('predicted_n',0)>0, d
    print(json.dumps({'timings':d['timings'],'sha256':hashlib.sha256(d.get('content','').encode()).hexdigest(), 'tokens_sha256':hashlib.sha256(json.dumps(d.get('tokens')).encode()).hexdigest()}))
PY
cleanup
pid=
