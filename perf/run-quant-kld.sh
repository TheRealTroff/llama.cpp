#!/bin/bash
# How much quality does the weight format cost? The whole speed stack is gated on Q4_0
# (skinny and repack are hard-gated on GGML_TYPE_Q4_0), and that choice was never priced
# against a better quant -- uniform-Q4_0 was only ever PPL-checked against ANOTHER Q4_0
# (mtp-kv-results.md:262, 6.5286 vs unsloth 6.5879).
#
# This measures the test model against q8_0 reference logits. KLD, not PPL: at these chunk
# counts a PPL confidence interval is ~1.4% and the Q4_0-vs-q8_0 delta lives right at that
# edge, while KLD is per-token and resolves it easily. PPL comes out of the same runs anyway.
#
#   perf/run-quant-kld.sh                      # q8_0 ref vs uniform-Q4_0, 24 chunks
#   CHUNKS=48 perf/run-quant-kld.sh <model>... # more power, ~1.02 GB of logits per chunk
set -u

if [ -z "${CAFFEINATED:-}" ]; then
    exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"
fi

B=${B:-/Users/troff/play/llama.cpp-prod}   # the stored-SoA GGUFs need a build with the stored types (ud-model.md step 13)
BIN=$B/build/bin
# W is the scoring corpus. Overridable so the same machinery can score model-GENERATED
# text instead of wikitext - see run-agreement.sh, which is what makes 'Same top p'
# read as a greedy acceptance rate rather than a teacher-forced wikitext statistic.
W=${W:-/Users/troff/play/kvquant-experiments/data/wikitext-2-raw/wiki.test.raw}
REF=${REF:-/Users/troff/play/Qwen3.8-27B-conv-q8_0.gguf}
# the q8_0 reference lives on the offload share since 2026-11-10 (owner: weeks between runs); copy it back before a run
[ -f "$REF" ] || { echo "$0: reference $REF is not on disk - restore it: cp /Volumes/offload/play-archive/models/$(basename "$REF") \"$REF\" (open 'smb://NUCLEAR/offload' mounts the share; sha256 beside it)" >&2; exit 2; }
CHUNKS=${CHUNKS:-24}   # NB: only the reference arm honours it - in --kl-divergence mode the tool scores the base file's own chunk count
CTX=${CTX:-2048}
# KV cache types. REF_KV/KV default to f16 so the ONLY variable is the weights; set KV=turbo4
# (and REF=<same model as the test>) to price the CACHE instead: same weights both sides,
# f16 cache as the reference, quantized cache as the test. Extra env (TURBO_AUTO_ASYMMETRIC)
# passes through from the caller.
REF_KV=${REF_KV:-f16}
KV=${KV:-f16}
SCRATCH=${SCRATCH:-/Users/troff/play/kvquant-experiments/logits}   # ~1.02 GB per chunk; durable, reused across runs of one TAG
LABEL=${LABEL:-}          # suffix on the per-test log name, for re-scoring one file under another env (exported by the caller)
# PPL_EXTRA: extra llama-perplexity args for the TEST arm only. The default scoring runs each 2048-token
# chunk as one batch, i.e. the PREFILL kernels; PPL_EXTRA="-b 4 -ub 4" scores the same positions through
# the width-4 DECODE kernels (mv, GQA decode FA, GDN decode) against the same reference logits
# (README rule "the KLD gate is a prefill-path gate", 2026-09-09). ~500x the decode calls per chunk.
PPL_EXTRA=${PPL_EXTRA:-}
REF_EXTRA=${REF_EXTRA:-}   # same, for the reference arm (a decode-path base for a pairwise decode-vs-decode score)
OUT=/Users/troff/play/kvquant-experiments/results
TAG=${TAG:-kld-$(date +%m%d-%H%M)}
mkdir -p "$OUT" "$SCRATCH"

TESTS=("$@")
[ ${#TESTS[@]} -eq 0 ] && TESTS=(/Users/troff/play/Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf)

BASE="$SCRATCH/kld-base-$TAG.dat"
# Archived bases (2026-09-17, q4-decode-kld.md "Where the bases live"): the .dat files compress 15x with zstd and the
# kept ones live on the offload volume as $ARCHIVE/<base>.zst. When the raw base is absent and the archive exists,
# KLD_BASE_MODE=fifo (default) streams it through a FIFO into every test run (the scorer reads the base strictly
# sequentially - one ifstream, no seek), KLD_BASE_MODE=local decompresses it into $SCRATCH first (12 GB, ~10 s).
ARCHIVE=${ARCHIVE:-/Volumes/offload/kld-references}
KLD_BASE_MODE=${KLD_BASE_MODE:-fifo}
BASE_ZST=""
if [ ! -s "$BASE" ] && [ -s "$ARCHIVE/$(basename "$BASE").zst" ]; then
  if [ "$KLD_BASE_MODE" = local ]; then
    echo "base   : decompressing $ARCHIVE/$(basename "$BASE").zst -> $BASE"
    zstd -d -q -f "$ARCHIVE/$(basename "$BASE").zst" -o "$BASE" || { echo "ABORT: zstd -d failed"; exit 1; }
  else
    BASE_ZST="$ARCHIVE/$(basename "$BASE").zst"
  fi
fi
# base_open <tag>: sets BASE_ARG, the path to pass as --kl-divergence-base (the raw file, or a FIFO fed by zstd -dc);
# base_close reaps the feeder. NOT a command substitution: the feeder's open() of the FIFO blocks until the reader
# opens it, and a $(...) subshell cannot return while a child still holds its stdout - that deadlocked the first form.
base_open() {
  if [ -n "$BASE_ZST" ]; then
    BASE_FIFO="$SCRATCH/.fifo-$TAG-$1-$$"; rm -f "$BASE_FIFO"; mkfifo "$BASE_FIFO"
    zstd -dc "$BASE_ZST" > "$BASE_FIFO" & BASE_FEED=$!
    BASE_ARG="$BASE_FIFO"
  else
    BASE_ARG="$BASE"
  fi
}
base_close() { [ -n "${BASE_FEED:-}" ] && { wait "$BASE_FEED" 2>/dev/null; rm -f "$BASE_FIFO"; BASE_FEED=""; }; return 0; }
NEED=$(python3 -c "print(int(248320*$CTX*2*$CHUNKS/1e9)+2)")
FREE=$(df -g "$SCRATCH" | tail -1 | awk '{print $4}')
echo "=== weight-quant KLD: $TAG ==="
echo "ref    : $REF"
echo "tests  : ${TESTS[*]}"
echo "chunks : $CHUNKS at -c $CTX  (~$((CHUNKS*CTX)) tokens); ref KV $REF_KV, test KV $KV"
echo "commit : $(cd "$B" && git rev-parse --short HEAD) on $(cd "$B" && git rev-parse --abbrev-ref HEAD)"
echo "binary : $(date -r "$BIN/llama-perplexity" '+%Y-%m-%d %H:%M')"
if [ -s "$BASE" ]; then
  echo "logits : $BASE (reusing, $(du -g "$BASE" | cut -f1) GB on disk)"
elif [ -n "$BASE_ZST" ]; then
  echo "logits : $BASE_ZST (archived, $(du -m "$BASE_ZST" | cut -f1) MB, streamed through a FIFO)"
else
  echo "logits : $BASE  (to generate, need ~${NEED} GB, ${FREE} GB free)"
fi
echo

# 1. reference logits. -fa on with f16 KV both sides so the ONLY variable is the weights.
# The space check belongs HERE, not above: an existing base file is reused and needs no
# room, and hoisting the check aborted a legitimate reuse run at 14 GB free on 2026-08-23.
if [ ! -s "$BASE" ] && [ -z "$BASE_ZST" ]; then
  [ "$FREE" -lt "$NEED" ] && { echo "ABORT: not enough space for the base logits"; exit 1; }
  echo "--- generating reference logits from $(basename "$REF") ---"
  "$BIN/llama-perplexity" -m "$REF" -f "$W" -c "$CTX" --chunks "$CHUNKS" -fa on \
    -ctk "$REF_KV" -ctv "$REF_KV" --kl-divergence-base "$BASE" ${REF_EXTRA:-} >"$OUT/$TAG-ref.log" 2>&1 \
    || { echo "FAILED, see $OUT/$TAG-ref.log"; tail -5 "$OUT/$TAG-ref.log"; exit 1; }
  grep -E 'Final estimate' "$OUT/$TAG-ref.log" | sed 's/^/  ref /'
fi

# 2. each test model against those logits
for M in "${TESTS[@]}"; do
  n=$(basename "$M" .gguf)$LABEL
  echo
  echo "--- $n vs reference ---"
  base_open "$n"
  "$BIN/llama-perplexity" -m "$M" -f "$W" -c "$CTX" --chunks "$CHUNKS" -fa on \
    -ctk "$KV" -ctv "$KV" --kl-divergence --kl-divergence-base "$BASE_ARG" $PPL_EXTRA \
    >"$OUT/$TAG-$n.log" 2>&1 \
    || { base_close; echo "FAILED, see $OUT/$TAG-$n.log"; tail -5 "$OUT/$TAG-$n.log"; continue; }
  base_close
  grep -E 'Mean KLD|Maximum KLD|99.0%|99.9%|Median KLD|Mean Delta|top token|Same top|RMS|PPL ratio|Final estimate' \
    "$OUT/$TAG-$n.log" | sed 's/^/  /'
done

echo
[ -n "$BASE_ZST" ] && echo "base streamed from $BASE_ZST" || echo "logits file kept at $BASE - delete it when done (~${NEED} GB); zstd -3 it into $ARCHIVE to keep it (15x)"
