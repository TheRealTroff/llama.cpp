#!/bin/bash
# perf/run-gdn-proj-shadow.sh - price the shadow of the two 5120x48 GDN projections (ssm_beta/ssm_alpha) on the wall
# (2026-10-25, owner: "Measured we go then"). The Oct 24 census charges them ~5% of the SERIALIZED decode GPU time at
# width 8 (54x the byte floor); the Aug 22 refutation (small-ne01-routing.md) says they run hidden under ssm_in in the
# concurrent encoder. Pinned width 8 (PICK_SPEC_EV=0, depth 7), the manifest env of each line, Turbo4 cache, chat-templated
# benchprompt, 300 tokens, -lv 3 for the per-round spec-prof split. Arms per pass, interleaved with the control:
#   control                       the pick as is
#   small48   (q4 only)           GGML_MV_NC_SMALL=48    the Aug 22 mv-nc route for ne01 <= 48 only (this row; byte-identical)
#   small2048 (q4 only)           GGML_MV_NC_SMALL=2048  + the [5120,1024] k/v rows (the census's second reading)
#   skip48    (both lines)        GGML_MM_SKIP_NE01=48   the op is not encoded at widths 2..8 = the deletion probe, the
#                                 upper bound of any replacement; output is GARBAGE, so read the ROUND (dec_syn_tg +
#                                 draft_call), never its t/s (acceptance changes with the text)
# The verdict is the round time of the pinned width-8 verify: sha must hold on the small* arms.
#   TAG=gdnshadow-<date>  PASSES=2  LINES_RUN="q4 ud"  NPRED=300  PORT=8093  SKIP_ROWS=48|1024  MVNC_ARMS=0|1
# LINES_RUN, not LINES (zsh owns LINES). Run detached (nohup ... & disown); the log is the table.
set -u
if [ -z "${CAFFEINATED:-}" ]; then
    exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"
fi
B=${B:-/Users/troff/play/llama.cpp-gdnshadow}
BIN=$B/build/bin
OUT=/Users/troff/play/kvquant-experiments/results
TAG=${TAG:-gdnshadow-$(date +%m%d-%H%M)}
LINES_RUN=${LINES_RUN:-q4 ud}
PASSES=${PASSES:-2}
DEPTH=${DEPTH:-7}
NPRED=${NPRED:-300}
KV=${KV:-turbo4}
LV=${LV:-3}
PORT=${PORT:-8093}
SKIP_ROWS=${SKIP_ROWS:-48}   # the census row under test: 48 = ssm_beta/ssm_alpha (Oct 25), 1024 = attn_k/attn_v
MVNC_ARMS=${MVNC_ARMS:-0}   # 1 adds the Aug 22 mv-nc route arms on q4 (only meaningful for SKIP_ROWS=48)
export PICK_SPEC_EV=0   # fixed depth: width 8 on every round, never the controller
source "$B/perf/pick.sh"
PROMPT_FILE=$(pick_prompt "${PROMPT:-/Users/troff/play/benchprompt.txt}")
mkdir -p "$OUT"

echo "=== GDN projection shadow: $TAG ==="
echo "repo   : $B"
echo "commit : $(git -C "$B" rev-parse --short HEAD) on $(git -C "$B" rev-parse --abbrev-ref HEAD) ($(git -C "$B" status --porcelain | wc -l | tr -d ' ') files dirty)"
echo "binary : $(date -r "$BIN/llama-server" '+%Y-%m-%d %H:%M')  libggml-metal $(date -r "$BIN/libggml-metal.dylib" '+%Y-%m-%d %H:%M')"
echo "lines  : $LINES_RUN   depth: $DEPTH (verify width $((DEPTH+1)))   kv: $KV   npred: $NPRED   passes: $PASSES   skip rows: $SKIP_ROWS   mv-nc arms: $MVNC_ARMS"
echo "prompt : $PROMPT_FILE (PICK_CHAT=$PICK_CHAT)"
if lsof -ti :"$PORT" >/dev/null 2>&1; then echo "ABORT: port $PORT busy" >&2; exit 1; fi

server_pid=
cleanup_server() {
  if [ -n "$server_pid" ] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true
  fi
  server_pid=
}
trap cleanup_server EXIT INT TERM

run_arm() {  # run_arm <line> <label> [ENV=VAL ...]
  local line=$1 label=$2; shift 2
  pick_env "$line" "$KV"; pick_args "$line" "$KV"
  local slog=$OUT/$TAG-$line-$label.server.log
  env "${PICK_ENV[@]}" "$@" "$BIN/llama-server" -m "$PICK_MODEL" "${PICK_ARGS[@]}" \
      -md "$PICK_DRAFTER" --spec-type draft-dflash --spec-draft-n-max "$DEPTH" \
      -lv "$LV" --port "$PORT" >"$slog" 2>&1 &
  server_pid=$!
  local healthy=0
  for _ in $(seq 1 300); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { healthy=1; break; }
    kill -0 "$server_pid" 2>/dev/null || { echo "[$line $label] server died:"; tail -8 "$slog"; return 1; }
    sleep 2
  done
  [ "$healthy" = 1 ] || { echo "[$line $label] health timeout"; return 1; }
  python3 -c "import json; print(json.dumps({'prompt': open('$PROMPT_FILE').read(), 'n_predict': $NPRED, 'temperature': 0}))" \
    | curl -sS -o "$OUT/$TAG-$line-$label.json" -X POST "http://127.0.0.1:$PORT/completion" -d @-
  cleanup_server; sleep 3
  python3 - "$OUT/$TAG-$line-$label.json" "$line $label" "$slog" "$*" <<'PY'
import json, sys, hashlib, re
d = json.load(open(sys.argv[1])); t = d.get("timings", {})
acc = 100.0*t.get("draft_n_accepted",0)/t["draft_n"] if t.get("draft_n") else 0.0
sha = hashlib.sha1(d.get("content","").encode()).hexdigest()[:12]
prof = {}
for ln in open(sys.argv[3], errors="replace"):
    m = re.search(r'spec-prof (\S+)\s+n =\s+(\d+), avg =\s+([\d.]+) ms', ln)
    if m: prof[m.group(1)] = (int(m.group(2)), float(m.group(3)))
ds = prof.get("dec_syn_tg", (0, 0.0)); dc = prof.get("draft_call", (0, 0.0))
print(f"  [{sys.argv[2]:<22}] {t.get('predicted_per_second',0):7.3f} t/s  acc={acc:5.1f}%  n={t.get('predicted_n',0)}  "
      f"rounds={dc[0]}  round={ds[1]+dc[1]:.2f} ms (dec_syn_tg {ds[1]:.2f} + draft_call {dc[1]:.2f})  sha1={sha}  env={sys.argv[4] or '-'}", flush=True)
PY
}

for line in $LINES_RUN; do
  echo; echo "--- warmup $line (discarded) ---"
  run_arm "$line" warm
done
for p in $(seq 1 "$PASSES"); do
  for line in $LINES_RUN; do
    echo; echo "--- pass $p, $line, width $((DEPTH+1)) ---"
    run_arm "$line" "control-p$p"
    if [ "$line" = q4 ] && [ "$MVNC_ARMS" = 1 ]; then
      run_arm "$line" "small48-p$p"   GGML_MV_NC_SMALL=48
      run_arm "$line" "control2-p$p"
      run_arm "$line" "small2048-p$p" GGML_MV_NC_SMALL=2048
      run_arm "$line" "control3-p$p"
    fi
    run_arm "$line" "skip$SKIP_ROWS-p$p"  GGML_MM_SKIP_NE01="$SKIP_ROWS"
  done
done
echo; echo "=== done $(date) === logs: $OUT/$TAG-*"
