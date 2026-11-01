#!/bin/bash
# FA decode (the 24-row Turbo4 tile) isolated timing by simdgroups per threadgroup - the FA residency ladder
# (perf/kernel-perf-model.md, fa decode, 2026-10-31). Arms interleaved (ABAB), uncaptured, under the line's pick env.
#   LINE=ud KV=8448 NB=4 NSGS="8 4" REPS=2 EXTRA="GGML_METAL_PROBE=1" perf/run-fa-nsg-timing.sh
set -u
B=${B:-/Users/troff/play/llama.cpp-fa-model}; BIN=$B/build/bin/test-backend-ops
LINE=${LINE:-ud}; KV=${KV:-8448}; NB=${NB:-4}; NSGS=${NSGS:-"8 4"}; REPS=${REPS:-2}; EXTRA=${EXTRA:-}; TAG=${TAG:-}
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/fa-model-oct31}; mkdir -p "$OUT"
source "$B/perf/pick.sh"; pick_env "$LINE"
FILT="hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=$KV,nb=$NB,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=turbo4,type_V=turbo4,"
LOG=$OUT/nsg-timing-$LINE-kv$KV-nb$NB${TAG:+-$TAG}.txt
echo "# $(date '+%F %T') binary $BIN ($(stat -f '%Sm' "$BIN")) line $LINE kv $KV nb $NB extra '$EXTRA'" | tee -a "$LOG"
for rep in $(seq 1 "$REPS"); do
  for nsg in $NSGS; do
    res=$(cd "$B" && caffeinate -i env "${PICK_ENV[@]}" $EXTRA GGML_FA_Q24_NSG=$nsg "$BIN" perf -o FLASH_ATTN_EXT -b MTL0 -p "$FILT" 2>&1 | grep -E 'us/run|loaded kernel_flash_attn_ext_q' | grep -v reduce)
    echo "$res" | awk -v nsg="$nsg" -v rep="$rep" '/loaded/ {k=$0; sub(/.*loaded /,"",k); sub(/ .*/,"",k)} /us\/run/ {printf "nsg %s rep %s %s us/run  %s\n", nsg, rep, $4, k}' | tee -a "$LOG"
  done
done
