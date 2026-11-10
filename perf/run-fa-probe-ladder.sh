#!/bin/bash
# The decode FA deletion ladder (perf/kernel-perf-model.md fa decode, 2026-10-31): every GGML_METAL_PROBE arm timed clean at
# KV (interleaved with the real kernel), then captured + joined at 8K with a translator metallib built with the arm's macro
# (perf/run-fa-profile.sh per arm, CENSUS_METALLIB per arm) so the simulators can take each arm's own machine code.
#   ARMS="0 1 2 3 4 5 6 7" KV=204800 perf/run-fa-probe-ladder.sh
set -u
# B is required. The GGML_METAL_PROBE / _PROBE_RES / _FORM runtime-compile hook is NOT on prod (owner 2026-11-10: merge the tools, not the
# probe hook); it lives at exp/fa-decode-model eb8495914. A tree without it would ignore the env and time the real kernel: refuse.
B=${B:?set B=<tree> (the probe/form hook lives on exp/fa-decode-model eb8495914, not prod)}
hook_guard() { case "$*" in *GGML_METAL_PROBE*|*GGML_METAL_FORM*) grep -q 'getenv("GGML_METAL_PROBE")' "$B/ggml/src/ggml-metal/ggml-metal-device.m" || { echo "$0: $B has no GGML_METAL_PROBE/FORM hook (exp/fa-decode-model eb8495914) - the env would be ignored" >&2; exit 2; };; esac; }
ARMS=${ARMS:-"0 1 2 3 4 5 6 7"}; KV=${KV:-204800}; LINE=${LINE:-ud}
hook_guard GGML_METAL_PROBE
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/fa-model-oct31}
for n in $ARMS; do
    [ "$n" = 0 ] && ex= || ex="GGML_METAL_PROBE=$n"
    NSGS=8 REPS=2 KV=$KV EXTRA="$ex" TAG=probe$n LINE=$LINE "$B/perf/run-fa-nsg-timing.sh" 2>&1 | grep -v '^#'
done
for n in $ARMS; do
    [ "$n" = 0 ] && continue
    lib=$B/build-air/probe$n.metallib
    if [ ! -f "$lib" ] || [ "$B/ggml/src/ggml-metal/ggml-metal.metal" -nt "$lib" ]; then
        (cd "$B" && xcrun metal -fmodules-cache-path=/tmp/air-module-cache -DGGML_METAL_HAS_BF16=1 -DTURBO_USE_4MAG=1 -DTURBO_USE_PAIR_LUT=1 -DGGML_METAL_PROBE=$n \
            -c ggml/src/ggml-metal/ggml-metal.metal -Iggml/src/ggml-metal -Iggml/src -o "$B/build-air/probe$n.air" > "$B/build-air/probe$n.log" 2>&1 \
            && xcrun metallib "$B/build-air/probe$n.air" -o "$lib") || { echo "probe$n: metallib build FAILED (see build-air/probe$n.log)"; continue; }
    fi
    CENSUS_METALLIB=$lib LINE=$LINE KV=8448 NB=4 ARMS="probe$n:GGML_METAL_PROBE=$n" OUT=$OUT/profile-kv8448-nb4 "$B/perf/run-fa-profile.sh" 2>&1 | grep -E "^probe|FAILED|NO TRACE"
done
echo "ladder done"
