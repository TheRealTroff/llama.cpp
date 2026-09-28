#!/bin/bash
set -euo pipefail
B=${B:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
mkdir -p "$OUT"
line=$1; depth=$2; arm=$3; tag=$4; npred=${5:-96}; mode=${6:-normal}
export PICK_SPEC_EV=0 PICK_DEPTH=$depth
source "$B/perf/pick.sh"
pick_env "$line"; pick_args "$line"
port=8098
if lsof -ti :$port >/dev/null 2>&1; then echo 'port busy'; exit 1; fi
extra=(DFLASH_ACCEPTED_INJECT="$arm" DFLASH_ACCEPTED_INJECT_STATS=1)
[ "$mode" != edge ] || extra+=(DFLASH_INJECT_RING_TRACE=1 DFLASH_TRACE=1)
if [ "$mode" = probe ] || [ "$mode" = trace ]; then
 mkdir -p "$OUT/$tag.trace"
 [ "$mode" != probe ] || extra+=(DFLASH_INJECT_PROBE=1)
 extra+=(DFLASH_INJECT_TRACE=1 LLAMA_TRACE_DUMP="$OUT/$tag.trace" LLAMA_TRACE_LAYERS=0,1,2,3,4 GGML_METAL_LOG_LEVEL=2)
fi
prompt=$(pick_prompt "$B/perf/prompts/quickprompt-3000.txt")
loglevel=3
[[ "$mode" != probe && "$mode" != trace ]] || loglevel=5
pid=
cleanup() {
 if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; fi
}
trap cleanup EXIT
printf '%s\n' "${PICK_ENV[@]}" "${extra[@]}" > "$OUT/$tag.env"
env "${PICK_ENV[@]}" "${extra[@]}" "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" "${PICK_SPEC[@]}" -np 1 -lv "$loglevel" --port "$port" > "$OUT/$tag.server.log" 2>&1 &
pid=$!
for ((i=0;i<300;i++)); do
 if curl -sf -o /dev/null "http://127.0.0.1:$port/health"; then break; fi
 kill -0 "$pid" || exit 1
 sleep 1
done
python3 - "$OUT/$tag.json" "$npred" "$prompt" "$port" "$mode" <<'PY'
import json,sys,time,urllib.request,hashlib
out,n,prompt,port,mode=sys.argv[1:]
s=open(prompt).read()
def request(s,n,cache):
 body=json.dumps(dict(prompt=s,n_predict=int(n),temperature=0,cache_prompt=cache,seed=123,return_tokens=True)).encode()
 t=time.monotonic(); d=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:'+port+'/completion',data=body,headers={'Content-Type':'application/json'}),timeout=900)); d['wall_seconds']=time.monotonic()-t
 d['content_sha256']=hashlib.sha256(d.get('content','').encode()).hexdigest()
 return d
if mode=='edge':
 long=s.replace('<|im_end|>', '\n'+s.split('<|im_start|>user\n',1)[1].split('<|im_end|>')[0]+'<|im_end|>',1)
 ds=[request(s,n,False),request(long,n,False),request(long,n,True)]
 ds.append(request(long+ds[-1]['content'],17,True))
else: ds=[request(s,n,False)]
json.dump(ds,open(out,'w'),indent=2)
for d in ds: print(out,d.get('timings'),d['content_sha256'],d['wall_seconds'])
PY

if [ "$arm" = 1 ] && [ "$mode" = trace ]; then
 rg -q 'inject-prefix:.*avoided=[1-2]' "$OUT/$tag.server.log" || { echo 'ERROR: no compacted injection'; exit 1; }
fi
