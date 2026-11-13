#!/bin/bash
# the slot budget on the ud line with the 16-column tile (perf/ud-skinny-n16.md): N executors on N slots (+ one idle slot), Turbo4,
# 8192 per slot, 300 tokens each, the line's pick. Arms "N:b8" = the pick as it is (LLAMA_SPEC_SLOT_BUDGET default 8, tile off),
# "N:b16" = budget 16 + the two tile flags, either with ":dD" = pinned depth D (PICK_SPEC_EV=0; the budget still caps it).
#   B=<tree> [LINE=ud] [PFX=udn16-sb] [REP=1] ARMS="2:b8:d3 2:b16:d7 2:b8 2:b16 ..." bash slotbudget.sh
set -u
export B=${B:?set B=<tree>}
LINE=${LINE:-ud}; PFX=${PFX:-udn16-sb}; REP=${REP:-1}; NPRED=${NPRED:-300}
OUT=/Users/troff/play/kvquant-experiments/results
# 03-chat-support stops at 43 tokens (its natural end): it goes last, so only an 8-slot arm runs it and the others keep N equal streams
P=$B/perf/prompts
export EXEC_PROMPTS=${EXEC_PROMPTS:-"$P/01-code-explain.txt $P/02-prose-creative.txt $P/04-math-derivation.txt $P/05-json-boilerplate.txt $P/06-algorithms.txt $P/07-shell-script.txt $P/08-story.txt $P/03-chat-support.txt"}
TILE="GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=1"
for arm in ${ARMS:?set ARMS}; do
  IFS=: read n b d <<<"$arm"
  case $b in b8) x="" ;; b8t) x="$TILE" ;; b8w16) x="LLAMA_SPEC_SLOT_BUDGET_WIDE=16 $TILE" ;;   # 16 from 4 generating slots on, 8 below
             b8w16f3) x="LLAMA_SPEC_SLOT_BUDGET_WIDE=16 LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3 $TILE" ;;   # 16 from 3 generating slots on
             b*) x="LLAMA_SPEC_SLOT_BUDGET=${b#b} LLAMA_SPEC_SLOT_BUDGET_WIDE=${b#b} $TILE" ;; esac
  x="$x ${XENV:-}"   # XENV="FLAG=V ..." rides on every arm (give such a run its own PFX)
  tag=$PFX-n$n-$b${d:+-$d}-r$REP
  if [ -n "${d:-}" ]; then depth=${d#d}; ev=0; else depth=""; ev=1; fi
  LINE=$LINE PORT=8099 TAG=$tag KV=turbo4 ARMS=split PHASES=execs EXEC_ROUNDS=1 NPRED_EXEC=$NPRED CTX_COORD=8192 CTX_EXEC=8192 SYNC_TIMEOUT=15 \
    PICK_SPEC_EV=$ev N_EXEC=$n DEPTH=$depth LV=3 EXTRA_ENV="$x" bash $B/perf/run-slot-mix.sh > $OUT/$tag.console.log 2>&1
  python3 - $OUT/$tag-split.json "$arm r$REP" $OUT/$tag-split.server.log <<'PY'
import json, sys, re, statistics
try: j = json.load(open(sys.argv[1]))
except Exception as e: print(f'{sys.argv[2]:16s} NO RESULT ({e})'); sys.exit(0)
rs = [r for r in j['results'] if r.get('phase') == 'execs']
log = open(sys.argv[3], errors='replace').read()
toks = sum(r['predicted_n'] for r in rs); wall = j['phase_wall']['execs']
dec = max(r['predicted_ms'] for r in rs)/1e3
dn = sum(r.get('draft_n') or 0 for r in rs); da = sum(r.get('draft_n_accepted') or 0 for r in rs)
guard = '  SYNC GUARD' if 'sync-guard: backend' in log else ''
st = (j.get('steady') or {}).get('execs')
stx = f"ALL-{st['n_streams']}-GENERATING {st['agg_tps']:6.2f} t/s ({st['tokens']} tok / {st['window_s']:.1f} s)  " if st else ''
shas = ' '.join(r['sha1'][:6] for r in sorted(rs, key=lambda r: r['id_slot']))
print(f"{sys.argv[2]:16s} {stx}agg {toks/wall:6.2f} t/s over the wall ({toks} tok / {wall:5.1f} s)  decode-only {sum(r['predicted_n']/ (r['predicted_ms']/1e3) for r in rs):6.2f}  per stream {statistics.mean(r['tps'] for r in rs):5.2f}  acc {100*da/max(1,dn):4.1f}% ({da}/{dn})  n {'/'.join(str(r['predicted_n']) for r in rs)}  sha {shas}{guard}")
PY
done
echo SB-DONE
