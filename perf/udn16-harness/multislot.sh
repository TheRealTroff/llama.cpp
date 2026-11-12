#!/bin/bash
# multi-sequence graphs at 9..16 verify columns: three executors on three slots at pinned depth D (3 x (D+1) columns, the slot
# budget lifted to 16), f16 KV, streaming top-k off - the 16-column generic tile off vs on; PASS = the same sha per slot
#   B=<tree> [LINE=ud] [DEPTHS="3 4"] [NPRED=48] bash multislot.sh
set -u
export B=${B:?set B=<tree>}
LINE=${LINE:-ud}; DEPTHS=${DEPTHS:-3 4}; NPRED=${NPRED:-48}
OUT=/Users/troff/play/kvquant-experiments/results
for D in $DEPTHS; do
  for arm in off on; do
    x=0; [ $arm = on ] && x=1
    TAG=udn16-nov13-ms-d$D-$arm
    LINE=$LINE PORT=8099 TAG=$TAG KV=f16 ARMS=split PHASES=execs EXEC_ROUNDS=1 NPRED_EXEC=$NPRED CTX_COORD=8192 SYNC_TIMEOUT=12 PICK_SPEC_EV=0 \
      N_EXEC=3 DEPTH=$D LV=5 PICK_ALLOW_EXTRA=1 EXTRA_ENV="GGML_TOPK_STREAM=0 LLAMA_SPEC_SLOT_BUDGET=16 GGML_MM_SKINNY_N16=1 GGML_MM_SKINNY_GEN_N16=$x" \
      bash $B/perf/run-slot-mix.sh > $OUT/$TAG.console.log 2>&1
    python3 - $OUT/$TAG-split.json "d$D $arm" $OUT/$TAG-split.server.log <<'PY'
import json, sys, re
try: rs = json.load(open(sys.argv[1]))['results']
except Exception as e: print(f'{sys.argv[2]}: NO RESULT ({e})'); sys.exit(0)
try: log = open(sys.argv[3], errors='replace').read()
except Exception: log = ''
n16 = len(set(re.findall(r"name = '(kernel_mul_mm_skinny_n16_\S+)'", log)))
guard = 'sync-guard: backend' in log
for r in sorted(rs, key=lambda r: r['id_slot']):
    print(f"{sys.argv[2]}: slot {r['id_slot']} sha={r.get('sha1')} acc={r.get('draft_n_accepted')}/{r.get('draft_n')} n={r.get('predicted_n')} t/s={r.get('predicted_per_second', 0):.2f} {r.get('text','')[:40]!r}")
print(f"{sys.argv[2]}: n16 pipelines compiled {n16}{'  SYNC GUARD FIRED' if guard else ''}")
PY
  done
done
echo MS-DONE
