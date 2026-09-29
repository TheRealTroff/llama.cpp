#!/bin/bash
# perf/run-skinny-direct-gate.sh - test-backend-ops correctness of the direct-A q4_0 SoA skinny tile forms vs CPU at
# widths 6/7/8 (21 built-in shapes + the 18-case exported-projection fixture), the routed pipeline read from the SAME run.
# bash on purpose: `env $E cmd` under zsh does not word-split and silently tests the staged kernel (2026-09-30).
#   B=<tree> ARMS="1 11" perf/run-skinny-direct-gate.sh
set -u
B=${B:?export B=<tree>}; BIN=$B/build/bin/test-backend-ops; ARMS=${ARMS:-1 11}
cd "$B"
for d in $ARMS; do
  o1=$(env GGML_MV_REPACK=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_MM_SKINNY_BSPLIT=2 GGML_MM_SKINNY_DIRECT=$d \
       "$BIN" test -o MUL_MAT -b MTL0 -p "type_a=q4_0_soa,type_b=f32,m=[0-9]+,n=[678],k=[0-9]+," 2>&1)
  o2=$(env GGML_MV_REPACK=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_MM_SKINNY_BSPLIT=2 GGML_MM_SKINNY_DIRECT=$d \
       "$BIN" test -o MUL_MAT -b MTL0 --test-file perf/skinny-soa-real-projections.ops 2>&1)
  printf "dir=%-5s builtin: %-22s fixture: %-22s kernels: %s\n" "$d" "$(echo "$o1" | grep -E 'tests passed|failed' | tail -1 | xargs)" \
      "$(echo "$o2" | grep -E 'tests passed|failed' | tail -1 | xargs)" "$(echo "$o1$o2" | grep -oE 'kernel_mul_mm_skinny[a-z0-9_]*_f32\b' | sort -u | tr '\n' ' ')"
  echo "$o1$o2" | grep -E "FAIL" | head -3
done
