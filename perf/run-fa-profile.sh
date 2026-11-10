#!/bin/bash
# Per-instruction profile + machine-IR join of the decode FA tile under chosen env arms (perf/kernel-perf-model.md, fa decode,
# 2026-10-31): the census row pipeline (uncaptured timing, capture, headless replay, stats, shaderprof-table, agx-nt-opt mir +
# align via kernel-census.py join_row) on the FA perf case. One row per arm.
#   LINE=ud KV=8448 NB=4 ARMS="nsg8:GGML_FA_Q24_NSG=8 nsg4:GGML_FA_Q24_NSG=4" perf/run-fa-profile.sh   -> OUT/<label>.{timing,capture.log,instr.json,join.json}
# Arm = label:env (comma-separated env assignments). The translator metallib is built from THIS tree's source (EXTRA_DEFS adds -D flags).
set -u
# B is required. The GGML_METAL_PROBE / _PROBE_RES / _FORM runtime-compile hook is NOT on prod (owner 2026-11-10: merge the tools, not the
# probe hook); it lives at exp/fa-decode-model eb8495914. A tree without it would ignore the env and time the real kernel: refuse.
B=${B:?set B=<tree> (the probe/form hook lives on exp/fa-decode-model eb8495914, not prod)}
hook_guard() { case "$*" in *GGML_METAL_PROBE*|*GGML_METAL_FORM*) grep -q 'getenv("GGML_METAL_PROBE")' "$B/ggml/src/ggml-metal/ggml-metal-device.m" || { echo "$0: $B has no GGML_METAL_PROBE/FORM hook (exp/fa-decode-model eb8495914) - the env would be ignored" >&2; exit 2; };; esac; }
BIN=$B/build/bin/test-backend-ops
LINE=${LINE:-ud}; KV=${KV:-8448}; NB=${NB:-4}; ARMS=${ARMS:-"nsg8:GGML_FA_Q24_NSG=8 nsg4:GGML_FA_Q24_NSG=4"}; EXTRA_DEFS=${EXTRA_DEFS:-}
hook_guard "$ARMS $EXTRA_DEFS"
OUT=${OUT:-/Users/troff/play/kvquant-experiments/results/fa-model-oct31/profile-kv$KV-nb$NB}; mkdir -p "$OUT"
PY=${PY:-/Users/troff/play/.venv-convert/bin/python3}
STATS=/Users/troff/.claude/skills/metal-gpu-profile/references/gpuprofiler-stats.py
HEADLESS=/Users/troff/.claude/skills/metal-gpu-profile/references/metal-profile-headless.py
FILT="hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=$KV,nb=$NB,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=turbo4,type_V=turbo4,permute=\[0,1,2,3\],kv_view=1"
source "$B/perf/pick.sh"; pick_env "$LINE"; ENVS="${PICK_ENV[*]}"
export CENSUS_METALLIB=${CENSUS_METALLIB:-$B/build-air/ggml.metallib}
if [ ! -f "$CENSUS_METALLIB" ] || [ "$B/ggml/src/ggml-metal/ggml-metal.metal" -nt "$CENSUS_METALLIB" ]; then
    mkdir -p "$(dirname "$CENSUS_METALLIB")"
    (cd "$B" && xcrun metal -fmodules-cache-path=/tmp/air-module-cache -DGGML_METAL_HAS_BF16=1 -DTURBO_USE_4MAG=1 -DTURBO_USE_PAIR_LUT=1 $EXTRA_DEFS \
        -c ggml/src/ggml-metal/ggml-metal.metal -Iggml/src/ggml-metal -Iggml/src -o "${CENSUS_METALLIB%.metallib}.air" > "${CENSUS_METALLIB%.metallib}.log" 2>&1 \
        && xcrun metallib "${CENSUS_METALLIB%.metallib}.air" -o "$CENSUS_METALLIB") &
    LIBPID=$!
else LIBPID=; fi
echo "binary $BIN ($(stat -f '%Sm' "$BIN")); filter $FILT; line $LINE; metallib $CENSUS_METALLIB" | tee -a "$OUT/README.txt"
for arm in $ARMS; do
    id=${arm%%:*}; envs=${arm#*:}; envs=${envs//,/ }
    (cd "$B" && env $ENVS $envs "$BIN" perf -o FLASH_ATTN_EXT -b MTL0 -p "$FILT" 2>&1) | grep -E 'us/run|loaded kernel_' > "$OUT/$id.timing.txt"
    echo "$id: $(grep -oE '[0-9.]+ us/run' "$OUT/$id.timing.txt" | tail -1) $(grep -oE 'loaded kernel_flash_attn_ext_q[^ ]*' "$OUT/$id.timing.txt" | tail -1)" | tee -a "$OUT/README.txt"
    if [ ! -d "$OUT/$id.gputrace" ]; then
        (cd "$B" && env MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=2 $ENVS $envs "$BIN" perf -o FLASH_ATTN_EXT -b MTL0 -p "$FILT") > "$OUT/$id.capture.log" 2>&1
        trace=$(grep -oE '/tmp/perf-metal-[0-9]+\.gputrace' "$OUT/$id.capture.log" | head -1)
        [ -n "$trace" ] && [ -d "$trace" ] && mv "$trace" "$OUT/$id.gputrace" || { echo "$id: NO TRACE" | tee -a "$OUT/README.txt"; continue; }
    fi
    [ -f "$OUT/$id.replay/streamData" ] || python3 "$HEADLESS" "$OUT/$id.gputrace" "$OUT/$id.replay" > "$OUT/$id.replay.log" 2>&1 || { echo "$id: replay FAILED" | tee -a "$OUT/README.txt"; continue; }
    python3 "$STATS" --all "$OUT/$id.replay/streamData" > "$OUT/$id.stats.txt" 2>&1
    "$PY" "$B/perf/shaderprof-table.py" "$OUT/$id.replay/raw" --kernel flash_attn_ext --top 5 --json "$OUT/$id.instr.json" > "$OUT/$id.instr.txt" 2>&1
    rm -rf "$OUT/$id.replay/raw" /tmp/com.apple.gputools.profiling
done
[ -n "$LIBPID" ] && wait $LIBPID
for arm in $ARMS; do
    id=${arm%%:*}; [ -f "$OUT/$id.instr.json" ] || continue
    python3 - "$B/perf/kernel-census.py" "$OUT" "$id" <<'PY' | tee -a "$OUT/README.txt"
import importlib.util, json, sys, os
spec = importlib.util.spec_from_file_location('kc', sys.argv[1]); kc = importlib.util.module_from_spec(spec); spec.loader.exec_module(kc)
d, rid = sys.argv[2], sys.argv[3]
ks = [k for k in json.load(open(os.path.join(d, rid + '.instr.json'))) if k['role'] == 'main' and 'reduce' not in k['kernel']]
k = max(ks, key=lambda k: k['executed_total']); m = {'kernel_traced': k['kernel']}
kc.join_row(d, rid, m)
print(rid, k['kernel'], 'join', m.get('join', 'FAILED: ' + m.get('join_error', '?')))
PY
done
echo "done $OUT" | tee -a "$OUT/README.txt"
