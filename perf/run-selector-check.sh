#!/bin/bash
set -euo pipefail
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}
LINE=${LINE:-q4}
ARM=${ARM:-0}
DEPTH=${DEPTH:-3}
TAG=${TAG:-selector-$LINE-d$DEPTH-$ARM}
PORT=${PORT:-8113}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/work-elimination-20260928}
export PICK_SPEC_EV=${ADAPTIVE:-0} PICK_DEPTH=$DEPTH
source "$B/perf/pick.sh"
pick_check "$LINE" || exit 1
pick_env "$LINE"
pick_args "$LINE"
mkdir -p "$OUT"
if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "Port $PORT busy"; exit 1; fi
printf 'line=%s arm=%s depth=%s suite=%s\n' "$LINE" "$ARM" "$DEPTH" "${SUITE:-single}"
printf 'env: %s\n' "${PICK_ENV[*]} DFLASH_SELECTOR_PATH=$ARM"
env "${PICK_ENV[@]}" DFLASH_SELECTOR_PATH="$ARM" GGML_METAL_SYNC_TIMEOUT=15 \
    "$B/build/bin/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" "${PICK_SPEC[@]}" \
    -np "${SLOTS:-1}" -lv "${LV:-3}" --port "$PORT" > "$OUT/$TAG.server.log" 2>&1 &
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
python3 "$B/perf/selector-driver.py" "$PORT" "$OUT/$TAG.json"
if rg -q 'sync-guard: backend|failed to process speculative batch' "$OUT/$TAG.server.log"; then exit 1; fi
