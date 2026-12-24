#!/bin/bash
# Localize the Turbo4 KLD tail seen in chunk 7 of the 2K x 8 wikitext run (2026-09-02).
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
B=/Users/troff/play/llama.cpp-prod; cd $B
S=/private/tmp/claude-501/-Users-troff-play/6bc69f4f-7ac7-43fa-85b2-ee8d853452b0/scratchpad
R=/Users/troff/play/kvquant-experiments/results
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
W=/Users/troff/play/kvquant-experiments/data/wikitext-2-raw/wiki.test.raw
export GGML_MV_NC=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1
export GGML_MV_REPACK=1 GGML_MV_SOA_PIN=1 GGML_MV_SOA_W3=1 GGML_MV_SOA_W4=1 GGML_MV_SOA_W4_R4KP=3 GGML_MV_SOA_W5=4 GGML_MV_SOA_W5_HALF=1 GGML_MV_SOA_WL_XL=1
export GGML_METAL_GET_MEMCPY=1 GGML_MM_ACC_HALF=1 GGML_MM_N64=1 TURBO_AUTO_ASYMMETRIC=0 GGML_FA_GQA_HEADS=4,6
BASE=$S/kld-base-tail.dat
stamp() { echo; echo "##### $(date '+%H:%M:%S') $*"; }
summ() { grep -E 'Mean +KLD|Maximum +KLD|99.9% +KLD|Same top p' "$1" | sed 's/^ */    /'; grep -E '^ *7 +[0-9.]+ +' "$1" | sed 's/^ */    chunk7 cum: /'; }
stamp "base: f16 cache, 2K x 8"
build/bin/llama-perplexity -m $M -f $W -c 2048 --chunks 8 -fa on -ctk f16 -ctv f16 --kl-divergence-base $BASE > $R/kldtail-ref.log 2>&1 || { echo FAILED; exit 1; }
run() { local tag=$1; shift; stamp "test: $tag"; env "$@" build/bin/llama-perplexity -m $M -f $W -c 2048 --chunks 8 -fa on --kl-divergence --kl-divergence-base $BASE "${EXTRA[@]}" > $R/kldtail-$tag.log 2>&1 || { echo FAILED; return; }; summ $R/kldtail-$tag.log; }
EXTRA=(-ctk turbo4 -ctv turbo4);            run repro           X=1
EXTRA=(-ctk turbo4 -ctv f16);               run k-only          X=1
EXTRA=(-ctk f16 -ctv turbo4);               run v-only          X=1
EXTRA=(-ctk turbo4 -ctv turbo4 -ub 512);    run ub512           X=1
EXTRA=(-ctk turbo4 -ctv turbo4);            run asym            TURBO_AUTO_ASYMMETRIC=1
EXTRA=(-ctk turbo4 -ctv turbo4);            run gqa-off         GGML_FA_GQA_HEADS=1
EXTRA=(-ctk turbo4 -ctv turbo4);            run no-acch         GGML_MM_ACC_HALF=0
EXTRA=(-ctk q8_0 -ctv q8_0);                run q8_0-cache      X=1
rm -f $BASE
stamp "TAIL DONE"
