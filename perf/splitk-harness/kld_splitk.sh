#!/bin/bash
# pairwise decode KLD of the split-K q4_0 SoA tile at verify width 8 against the unsplit tile, q4 line, f16 cache both sides
set -u
B=/Users/troff/play/llama.cpp-splitk; LINE=${LINE:-q4}
source $B/perf/pick.sh; pick_env $LINE; M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf; [ $LINE = ud ] && M=/Users/troff/play/Qwen3.8-27B-UD-Q4_K_M-SOA-V3.gguf
common=(B=$B REF=$M CHUNKS=12 TAG=kld-pair-${LINE}dec8-nov10 REF_EXTRA="-b 8 -ub 8" PPL_EXTRA="-b 8 -ub 8")
# base (unsplit) + self-check arm (unsplit again: the floor)
env "${PICK_ENV[@]}" "${common[@]}" LABEL=-self bash $B/perf/run-quant-kld.sh $M
for ks in ${KSS:-8 4}; do
  env "${PICK_ENV[@]}" "${common[@]}" GGML_MM_SKINNY_KS=$ks LABEL=-ks$ks bash $B/perf/run-quant-kld.sh $M
done
echo KLD-SPLITK-DONE
