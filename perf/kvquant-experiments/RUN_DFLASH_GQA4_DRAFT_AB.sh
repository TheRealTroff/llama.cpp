#!/bin/bash
# Three-way DFlash draft-cache comparison at the production depth:
# F16 draft KV, Turbo4 with GQA4 disabled, and Turbo4 with GQA4 reuse.
set -euo pipefail

if [ -z "${CAFFEINATED:-}" ]; then
    exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"
fi

BASE_TAG=${BASE_TAG:-dflash-gqa4-draft-ab-$(date +%m%d-%H%M)}
RUNNER=/Users/troff/play/kvquant-experiments/RUN_TURBO4_100K_DEPTH.sh
B=${B:-/Users/troff/play/llama.cpp-turbo4-gqa4-draft}
BIN=${BIN:-$B/build/bin}
NPRED=${NPRED:-600}

run_arm() {
    local order=$1
    local arm=$2
    local draft_kv=$3
    local gqa_heads=$4
    local gqa4_nwg=$5
    local tag=$BASE_TAG-o$order-$arm

    env CAFFEINATED=1 B="$B" BIN="$BIN" TAG="$tag" \
        DEPTHS=3 CACHE_ORDER=turbo4 REPS=1 WARMUP=0 COOL=5 \
        NPRED="$NPRED" LV=3 SPEC=dflash DRAFT_KV="$draft_kv" \
        GGML_FA_GQA_HEADS="$gqa_heads" GGML_FA_GQA4_NWG="$gqa4_nwg" \
        "$RUNNER"
}

echo "=== DFlash GQA4 draft-cache A/B: $BASE_TAG ==="
echo "--- pass 1: F16, Turbo4 control, Turbo4 GQA4 ---"
run_arm 1 f16 f16 4,6 6
run_arm 2 turbo4-control turbo4 6 0
run_arm 3 turbo4-gqa4 turbo4 4,6 6

echo "--- pass 2: mirrored ---"
run_arm 4 turbo4-gqa4 turbo4 4,6 6
run_arm 5 turbo4-control turbo4 6 0
run_arm 6 f16 f16 4,6 6

python3 - "$BASE_TAG" <<'PY'
import csv
import glob
import statistics
import sys

tag = sys.argv[1]
groups = {"f16": [], "turbo4-control": [], "turbo4-gqa4": []}
for arm in groups:
    for path in glob.glob(f"/Users/troff/play/kvquant-experiments/results/{tag}-o*-{arm}.tsv"):
        with open(path) as f:
            groups[arm].extend(csv.DictReader(f, delimiter="\t"))

print("\n  arm                 t/s   round ms  out/round  acceptance  RSS GiB  hashes")
for arm, rows in groups.items():
    mean = lambda field: statistics.mean(float(row[field]) for row in rows)
    hashes = ",".join(sorted({row["sha1"] for row in rows}))
    print(f"  {arm:<18} {mean('tps'):7.3f} {mean('round_ms'):10.3f} "
          f"{mean('output_per_round'):10.3f} {mean('accept_pct'):10.2f}% "
          f"{mean('rss_kib')/1048576:8.3f}  {hashes}")
PY
