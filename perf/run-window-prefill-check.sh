#!/bin/bash
set -euo pipefail
B=${B:-/Users/troff/play/llama.cpp-dflash-window-prefill}
LINE=${LINE:-q4}
ARM=${ARM:-0}
TAG=${TAG:-window-prefill-$LINE-$ARM}
PORT=${PORT:-8107}
OUT=/Users/troff/play/kvquant-experiments/results/work-elimination-20260928
export PICK_SPEC_EV=0
source "$B/perf/pick.sh"
pick_check "$LINE" || exit 1
pick_env "$LINE"
pick_args "$LINE"
if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "Port $PORT busy"; exit 1; fi
env "${PICK_ENV[@]}" DFLASH_WINDOW_PREFILL="$ARM" GGML_METAL_SYNC_TIMEOUT=15 \
    "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" "${PICK_SPEC[@]}" \
    -np 1 -lv 5 --port "$PORT" > "$OUT/$TAG.server.log" 2>&1 &
pid=$!
cleanup() {
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for ((i=0; i<200; i++)); do
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then ready=1; break; fi
    kill -0 "$pid" || exit 1
    sleep 1
done
[ "$ready" = 1 ]
lsof -ti :"$PORT" | grep -qx "$pid"
python3 "$B/perf/window-prefill-driver.py" "$PORT" "$OUT/$TAG.json"
if rg -q 'sync-guard: backend|failed to process speculative batch' "$OUT/$TAG.server.log"; then exit 1; fi
