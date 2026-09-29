#!/bin/bash
# perf/run-skinny-direct-profile.sh - per-instruction profile of the staged vs direct q4_0 SoA skinny tile at one shape
# (metal-gpu-profile skill: capture the 2nd graph compute of a test-backend-ops perf case, gpudebug headless replay,
# shaderprof-table decode). One arm at a time; the pipeline name of each capture is checked from its own log.
#   B=<tree> ARMS="0 11" SHAPE="m=5120,n=8,k=17408" perf/run-skinny-direct-profile.sh [TAG]
set -u
B=${B:?export B=<tree>}; BIN=$B/build/bin/test-backend-ops
TAG=${1:-skinny-direct-prof-$(date +%m%d-%H%M)}
OUT=/Users/troff/play/kvquant-experiments/profiles/$TAG; mkdir -p "$OUT"
ARMS=${ARMS:-0 11}; SHAPE=${SHAPE:-m=5120,n=8,k=17408}
HEADLESS=/Users/troff/.claude/skills/metal-gpu-profile/references/metal-profile-headless.py
PY=${PY:-/Users/troff/play/.venv-convert/bin/python3}
cd "$B"
for d in $ARMS; do
  log=$OUT/dir$d.capture.log
  env MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=2 GGML_MV_REPACK=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 \
      GGML_MM_SKINNY_BSPLIT=2 GGML_MM_SKINNY_DIRECT=$d "$BIN" perf -o MUL_MAT -b MTL0 -p "type_a=q4_0_soa,type_b=f32,$SHAPE," > "$log" 2>&1
  trace=$(grep -oE '/tmp/perf-metal-[0-9]+\.gputrace' "$log" | head -1)
  kn=$(grep -oE 'kernel_mul_mm_skinny[a-z0-9_]*_f32\b' "$log" | sort -u | tr '\n' ' ')
  echo "dir=$d trace=$trace kernels=$kn  $(grep -oE '[0-9.]+ us/run' "$log" | head -1)"
  [ -n "$trace" ] || { echo "  NO TRACE (see $log)"; continue; }
  python3 "$HEADLESS" "$trace" "$OUT/dir$d" > "$OUT/dir$d.replay.log" 2>&1 || { echo "  replay FAILED (see $OUT/dir$d.replay.log)"; tail -3 "$OUT/dir$d.replay.log"; continue; }
  "$PY" "$B/perf/shaderprof-table.py" "$OUT/dir$d/raw" --kernel kernel_mul_mm_skinny --top 40 --json "$OUT/dir$d.prof.json" > "$OUT/dir$d.prof.txt" 2>&1
  head -30 "$OUT/dir$d.prof.txt"
  rm -rf "$trace"
done
echo "profiles: $OUT"
