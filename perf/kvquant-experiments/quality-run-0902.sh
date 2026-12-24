#!/bin/bash
# Quality metrics for the Turbo4 KV line, 2026-09-02. Sequential on the GPU.
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
B=/Users/troff/play/llama.cpp-prod; cd $B
S=/private/tmp/claude-501/-Users-troff-play/6bc69f4f-7ac7-43fa-85b2-ee8d853452b0/scratchpad
R=/Users/troff/play/kvquant-experiments/results
M=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0.gguf
# prefill numerics as in production for both arms of every comparison
export GGML_MV_NC=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1
export GGML_MV_REPACK=1 GGML_MV_SOA_PIN=1 GGML_MV_SOA_W3=1 GGML_MV_SOA_W4=1 GGML_MV_SOA_W4_R4KP=3 GGML_MV_SOA_W5=4 GGML_MV_SOA_W5_HALF=1 GGML_MV_SOA_WL_XL=1
export GGML_METAL_GET_MEMCPY=1 DFLASH_FUSED_INJECT=1 DFLASH_ASYNC_INJECT=1 LLAMA_DRAFT_WINDOW=1024 GGML_MM_ACC_HALF=1 GGML_MM_N64=1
export TURBO_AUTO_ASYMMETRIC=0 GGML_FA_GQA_HEADS=4,6 GGML_FA_GQA4_NWG=6 GGML_FA_GQA_W3_NWG=13
stamp() { echo; echo "##### $(date '+%H:%M:%S') $*"; }

stamp "RUN 1a: KLD, cache only, 8K context x 2 chunks (wikitext, teacher-forced)"
KV=turbo4 REF=$M REF_KV=f16 CTX=8192 CHUNKS=2 TAG=kldkv-8k-0902 perf/run-quant-kld.sh $M
rm -f $S/kld-base-kldkv-8k-0902.dat

stamp "RUN 1b: KLD, cache only, 2K context x 8 chunks (context dependence)"
KV=turbo4 REF=$M REF_KV=f16 CTX=2048 CHUNKS=8 TAG=kldkv-2k-0902 perf/run-quant-kld.sh $M
rm -f $S/kld-base-kldkv-2k-0902.dat

stamp "RUN 2a: generate the agreement corpus with the f16-cache model (5 prompts x 2048, greedy)"
TAG=agree-0902 NPRED=2048 perf/run-agreement.sh $M
C=/Users/troff/play/kvquant-experiments/data/generated-agree-0902.txt
stamp "RUN 2b: score the corpus - f16 cache reference vs Turbo4 cache (Same top p = greedy agreement)"
W=$C KV=turbo4 REF=$M REF_KV=f16 CTX=2048 CHUNKS=5 TAG=agreekv-0902 perf/run-quant-kld.sh $M
rm -f $S/kld-base-agreekv-0902.dat

stamp "RUN 3: five-prompt corpus e2e, f16 vs Turbo4, depths 3 and 4, 2 mirrored passes each"
for d in 3 4; do
  B=$B KV=f16    DEPTH=$d REPS=2 TAG=corpus-f16-n$d-0902    perf/run-dflash-corpus.sh
  B=$B KV=turbo4 DEPTH=$d REPS=2 TAG=corpus-turbo4-n$d-0902 perf/run-dflash-corpus.sh
done

stamp "RUN 4: pair LUT A/B (Turbo4 pick arm, LUT on/off/off/on; then kernel-level width 1 and 4)"
TURBO=1 TAG=lut-on-1  ARMS="turbo4-n3-600" perf/run-prod-pick.sh
TURBO_FORCE_PAIR_LUT=0 TURBO=1 TAG=lut-off-1 ARMS="turbo4-n3-600" perf/run-prod-pick.sh
TURBO_FORCE_PAIR_LUT=0 TURBO=1 TAG=lut-off-2 ARMS="turbo4-n3-600" perf/run-prod-pick.sh
TURBO=1 TAG=lut-on-2  ARMS="turbo4-n3-600" perf/run-prod-pick.sh
for spec in "nb=1" "nb=4"; do
  C="hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=8448,$spec,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=turbo4,"
  for lut in 1 0 0 1; do
    printf 'kernel %s LUT=%s: ' "$spec" $lut
    TURBO_FORCE_PAIR_LUT=$lut build/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b MTL0 -p "$C" 2>&1 | grep -o '[0-9.]* us/run' | head -1
  done
done
stamp "ALL DONE"
