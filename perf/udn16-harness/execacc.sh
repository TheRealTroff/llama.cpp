#!/bin/bash
# executor draft acceptance by layout (the 2026-11-13 collapse hunt, perf/ud-skinny-n16.md): 3 executors alone, one round of 300 tokens,
# ud pick, Turbo4, slot 0 idle. Arms "name|ARMS-layout|CTX_COORD|extra env (space separated)|drafter (optional)"
#   B=<tree whose binary and pick.sh run> ARMS_SPEC="repro|classes|102400|| ..." bash execacc.sh
set -u
export B=${B:?set B=<tree>}
LINE=${LINE:-ud}; PFX=${PFX:-udn16-acc}; NPRED=${NPRED:-200}
OUT=/Users/troff/play/kvquant-experiments/results
P=$B/perf/prompts
export EXEC_PROMPTS="$P/01-code-explain.txt $P/02-prose-creative.txt $P/04-math-derivation.txt"
IFS=';' read -ra SPECS <<<"${ARMS_SPEC:?set ARMS_SPEC}"
for spec in "${SPECS[@]}"; do
  IFS='|' read name layout cc x drafter <<<"$spec"
  tag=$PFX-$name
  ( [ -n "${drafter:-}" ] && export PICK_DRAFTER=$drafter
    LINE=$LINE PORT=8099 TAG=$tag KV=${KV:-turbo4} ARMS=$layout PHASES=execs EXEC_ROUNDS=1 NPRED_EXEC=$NPRED N_EXEC=${N_EXEC:-3} CTX_COORD=$cc CTX_EXEC=8192 \
      SYNC_TIMEOUT=20 LV=3 PICK_ALLOW_EXTRA=1 EXTRA_ENV="$x" bash $B/perf/run-slot-mix.sh > $OUT/$tag.console.log 2>&1 )
  python3 - $OUT/$tag-$layout.json "$name [$layout $cc] $x ${drafter:+drafter=$(basename ${drafter:-})}" <<'PY'
import json, sys
try: rs = json.load(open(sys.argv[1]))['results']
except Exception as e: print(f'{sys.argv[2]}: NO RESULT ({e})'); sys.exit(0)
rs = sorted(rs, key=lambda r: r['id_slot'])
print(f"{sys.argv[2]}\n     " + '   '.join(f"slot {r['id_slot']} acc {r['draft_n_accepted']}/{r['draft_n']} {r['tps']:.1f} t/s {r['sha1'][:6]}" for r in rs))
PY
done
echo ACC-DONE
