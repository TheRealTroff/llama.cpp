#!/bin/bash
# the mixed coordinator arm (perf/ud-skinny-n16.md): one resident long stream (slot 0, the 96K prompt) + 3 executors (8192 each),
# the packed --ctx-seq-sizes layout, ud pick, Turbo4; phases execs, solo, mix (run-slot-mix.sh).
#   B=<tree> ARMS="name:binary-tree:env ..." bash mixcoord.sh      env = b8 | wide (budget 16 from 3 generating slots + the tile flags)
#   e.g. ARMS="prod:/Users/troff/play/llama.cpp-prod:b8 fixed:$B:b8 wide:$B:wide"
set -u
export B=${B:?set B=<tree>}
LINE=${LINE:-ud}; PFX=${PFX:-udn16-mix}
OUT=/Users/troff/play/kvquant-experiments/results
P=$B/perf/prompts
export EXEC_PROMPTS=${EXEC_PROMPTS:-"$P/01-code-explain.txt $P/02-prose-creative.txt $P/04-math-derivation.txt $P/05-json-boilerplate.txt $P/06-algorithms.txt $P/07-shell-script.txt"}
for arm in ${ARMS:?set ARMS}; do
  IFS=: read name tree e <<<"$arm"
  case $e in b8) x="" ;; wide) x="LLAMA_SPEC_SLOT_BUDGET_WIDE=16 LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3 GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=1" ;; *) echo "unknown env $e"; continue ;; esac
  x="$x ${XENV:-}"   # XENV="FLAG=V ..." rides on every arm
  tag=$PFX-$name
  LINE=$LINE BIN=$tree/build/bin PORT=8099 TAG=$tag KV=turbo4 ARMS=classes PHASES=execs,solo,mix EXEC_ROUNDS=2 N_EXEC=3 CTX_COORD=102400 CTX_EXEC=8192 \
    SYNC_TIMEOUT=20 LV=3 EXTRA_ENV="$x" bash $B/perf/run-slot-mix.sh > $OUT/$tag.console.log 2>&1
  python3 - $OUT/$tag-classes.json "$name ($e, $(basename $tree))" <<'PY'
import json, sys, statistics
try: j = json.load(open(sys.argv[1]))
except Exception as e: print(f'{sys.argv[2]}: NO RESULT ({e})'); sys.exit(0)
rs = j['results']; st = j.get('steady') or {}
def acc(r): return f"{r.get('draft_n_accepted') or 0}/{r.get('draft_n') or 0}"
print(f"== {sys.argv[2]}")
for ph in ('execs', 'mix'):
    ex = [r for r in rs if r.get('phase') == ph and r.get('role') == 'exec']
    if not ex: continue
    s = st.get(ph)
    print(f"  {ph:5s} executors: all-generating {s['agg_tps']:6.2f} t/s ({s['tokens']} tok / {s['window_s']:.1f} s)" if s else f"  {ph:5s} executors: no window", end='')
    print(f"   per stream mean {statistics.mean(r['tps'] for r in ex):5.2f}  acc {sum(r.get('draft_n_accepted') or 0 for r in ex)}/{sum(r.get('draft_n') or 0 for r in ex)}  sha {' '.join(r['sha1'][:6] for r in sorted(ex, key=lambda r: (r['round'], r['id_slot'])))}")
for r in rs:
    if r.get('role') == 'coord':
        ov = r.get('tps_overlap'); tl = r.get('tps_tail')
        print(f"  {r['phase']:5s} coordinator: {r['tps']:6.2f} t/s  n={r['predicted_n']} acc {acc(r)} prompt {r['prompt_n']} tok in {r['prompt_ms']/1e3:.1f} s" + (f"  beside the executors {ov:.2f} t/s ({r.get('n_overlap')} tok), after them {tl if tl is None else round(tl,2)}" if ov else '') + f"  sha {r['sha1'][:6]}")
PY
done
echo MIX-DONE
