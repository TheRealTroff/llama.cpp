#!/bin/bash
# Filled-100K e2e on the Turbo4 line, 2026-09-02. Fresh server per arm, 96K-token prompt.
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
R=/Users/troff/play/kvquant-experiments/RUN_TURBO4_100K_DEPTH.sh
P=/Users/troff/play/kvquant-experiments/data/longprompt-96k.txt
export PROMPT=$P B=/Users/troff/play/llama.cpp-prod REPS=1 WARMUP=0 COOL=10 NPRED=600 SPEC=dflash DRAFT_KV=f16 LV=3 CTX=102400
stamp() { echo; echo "##### $(date '+%H:%M:%S') $*"; }
stamp "A: width 4 (depth 3), f16 then Turbo4 then Turbo4 then f16"
DEPTHS=3 CACHE_ORDER="f16 turbo4" TAG=f100k-w4-p1 $R
DEPTHS=3 CACHE_ORDER="turbo4 f16" TAG=f100k-w4-p2 $R
stamp "B: width 5 (depth 4), Turbo4 GQA reuse on vs off (the 42 ms/round projection)"
DEPTHS=4 CACHE_ORDER="turbo4" GGML_FA_GQA_HEADS=6 TAG=f100k-w5-gqa-on-1  $R
DEPTHS=4 CACHE_ORDER="turbo4" GGML_FA_GQA_HEADS=1 TAG=f100k-w5-gqa-off-1 $R
DEPTHS=4 CACHE_ORDER="turbo4" GGML_FA_GQA_HEADS=1 TAG=f100k-w5-gqa-off-2 $R
DEPTHS=4 CACHE_ORDER="turbo4" GGML_FA_GQA_HEADS=6 TAG=f100k-w5-gqa-on-2  $R
stamp "C: width 5 f16 for the premium at the f16 line's best width"
DEPTHS=4 CACHE_ORDER="f16" TAG=f100k-w5-f16 $R
stamp "F100K DONE"
