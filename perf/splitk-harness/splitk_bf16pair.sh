#!/bin/bash
# Paired run against the trained model: unsplit vs split-K (KS=8) decode logits at -b 8, both scored per position
# against the bf16 as-trained reference (24 chunks, 24,552 positions). One line at a time (2 x 12.2 GB of logits).
set -u
B=/Users/troff/play/llama.cpp-splitk; BIN=$B/build/bin/llama-perplexity
SP=/private/tmp/claude-501/-Users-troff-play/2bf66571-aac6-4eef-8078-2b7537aef967/scratchpad
L=/Users/troff/play/kvquant-experiments/logits
OUT=/Users/troff/play/kvquant-experiments/results/splitk-nov10/bf16pair; mkdir -p $OUT
W=/Users/troff/play/kvquant-experiments/data/wikitext-2-raw/wiki.test.raw
REFSRC=/Volumes/offload/kld-references/kld-base-kld-bf16ref-sep08.dat
REF=$L/kld-base-kld-bf16ref-sep08.dat
echo "binary $BIN ($(stat -f '%Sm' "$BIN")) commit $(cd $B && git rev-parse --short HEAD) + $(cd $B && git status --porcelain | wc -l | tr -d ' ') dirty" | tee $OUT/README.txt
if [ ! -s "$REF" ]; then
  cp "$REFSRC" "$REF" || { echo "ABORT: bf16 copy failed"; exit 1; }
  want=$(awk '{print $1}' "$REFSRC.sha256"); got=$(shasum -a 256 "$REF" | awk '{print $1}')
  echo "bf16 ref sha256 want $want got $got" | tee -a $OUT/README.txt
  [ "$want" = "$got" ] || { echo "ABORT: bf16 sha mismatch"; exit 1; }
fi
for LINE in ${LINES_:-q4 ud}; do
  M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf; [ $LINE = ud ] && M=/Users/troff/play/Qwen3.8-27B-UD-Q4_K_M-SOA-V3.gguf
  source $B/perf/pick.sh; pick_env $LINE
  for arm in base ks8; do
    X=; [ $arm = ks8 ] && X="GGML_MM_SKINNY_KS=8"
    D=$L/kld-base-splitk-bf16pair-$LINE-$arm.dat
    echo "--- $LINE $arm: ${PICK_ENV[*]} $X $(date +%H:%M:%S)" | tee -a $OUT/README.txt
    (cd $B && env "${PICK_ENV[@]}" $X caffeinate -dimsu "$BIN" -m "$M" -f "$W" -c 2048 --chunks 24 -fa on -ctk f16 -ctv f16 \
       --kl-divergence-base "$D" -b 8 -ub 8 > $OUT/$LINE-$arm.log 2>&1) || { echo "FAILED $LINE $arm"; tail -5 $OUT/$LINE-$arm.log; exit 1; }
    grep -E 'Final estimate' $OUT/$LINE-$arm.log | sed "s/^/  $LINE $arm /" | tee -a $OUT/README.txt
  done
  echo "--- $LINE fisher $(date +%H:%M:%S)" | tee -a $OUT/README.txt
  python3 $B/perf/kld-fisher.py "$REF" $L/kld-base-splitk-bf16pair-$LINE-base.dat $L/kld-base-splitk-bf16pair-$LINE-ks8.dat \
     --label-x unsplit --label-y ks8 --out $OUT/$LINE-rows.npz 2> $OUT/$LINE-fisher.err | tee $OUT/$LINE-fisher.txt
  python3 $B/perf/kld-paired.py $OUT/$LINE-rows.npz | tee $OUT/$LINE-paired.txt
  # the pairwise view from the same two files (base = unsplit), as a route check: must be non-zero and match the 12-chunk run
  python3 $B/perf/kld-fisher.py $L/kld-base-splitk-bf16pair-$LINE-base.dat $L/kld-base-splitk-bf16pair-$LINE-ks8.dat 2>/dev/null | head -3 | tee $OUT/$LINE-pairwise.txt
  [ -s $OUT/$LINE-rows.npz ] && rm -f $L/kld-base-splitk-bf16pair-$LINE-base.dat $L/kld-base-splitk-bf16pair-$LINE-ks8.dat
done
rm -f "$REF"
echo BF16PAIR-DONE
