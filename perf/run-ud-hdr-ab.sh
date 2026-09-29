#!/bin/bash
# perf/run-ud-hdr-ab.sh - the stored-header width-4 kernels (GGML_MV_UD_HDR=1: iq4_xs v7, q4_K/q5_K v3) vs the pick's
# half-plane kernels (v5/v2): correctness vs CPU, per-call timing, and the fixed-depth-3 e2e anchor whose sha must stay
# canonical (the forms compute the same half scale/min, so the text must not move). perf/ud-w4-ceiling.md
#   B=<tree> TAG=<tag> STEPS="test perf e2e" REPS=2 HDR=1|2 perf/run-ud-hdr-ab.sh
set -u
if [ -z "${CAFFEINATED:-}" ]; then exec env CAFFEINATED=1 caffeinate -dimsu "$0" "$@"; fi
export B=${B:-/Users/troff/play/llama.cpp-w4ud}
BIN=$B/build/bin
OUT=/Users/troff/play/kvquant-experiments/results
TAG=${TAG:-udhdr-$(date +%m%d-%H%M)}
STEPS=${STEPS:-test perf e2e}
REPS=${REPS:-2}
HDR=${HDR:-1}
export PICK_SPEC_EV=0
source "$B/perf/pick.sh"
pick_env ud turbo4
ENVS="${PICK_ENV[*]}"
echo "=== stored-header width-4 kernels: $TAG (HDR=$HDR) ==="
echo "commit : $(git -C "$B" rev-parse --short HEAD) on $(git -C "$B" rev-parse --abbrev-ref HEAD)   binary: $(date -r "$BIN/test-backend-ops" '+%Y-%m-%d %H:%M')"

case " $STEPS " in *" test "*)
  echo; echo "--- test: stored SoA types, widths 3-5, HDR=$HDR vs CPU ---"
  for t in iq4_xs_soa q4_K_soa q5_K_soa; do
    for n in 3 4 5; do
      r=$(env $ENVS GGML_MV_UD_HDR=$HDR "$BIN/test-backend-ops" test -b MTL0 -o MUL_MAT -p "type_a=$t,type_b=f32,m=(6144|5120|17408),n=$n,k=(5120|17408)," 2>&1 | grep -E "tests passed|FAIL|loaded kernel_mul_mv_(iq4_xs|q4_K|q5_K)_soa_w" | sed 's/.*loaded /loaded /; s/ *0x.*//' | sort -u | tr '\n' ' ')
      printf "  %-12s n=%d  %s\n" "$t" "$n" "$r"
    done
  done
  ;;
esac

case " $STEPS " in *" perf "*)
  echo; echo "--- perf: per call, half planes (0) vs header plane ($HDR), us/run + pipeline ---"
  for f in "type_a=iq4_xs_soa,type_b=f32,m=17408,n=4,k=5120," "type_a=iq4_xs_soa,type_b=f32,m=5120,n=4,k=17408," "type_a=iq4_xs_soa,type_b=f32,m=5120,n=4,k=6144," \
           "type_a=q4_K_soa,type_b=f32,m=17408,n=4,k=5120,"   "type_a=q4_K_soa,type_b=f32,m=5120,n=4,k=17408,"   "type_a=q4_K_soa,type_b=f32,m=5120,n=4,k=6144," \
           "type_a=q5_K_soa,type_b=f32,m=17408,n=4,k=5120,"   "type_a=q5_K_soa,type_b=f32,m=5120,n=4,k=17408,"   "type_a=q5_K_soa,type_b=f32,m=5120,n=4,k=6144," \
           $( [ "$HDR" -ge 2 ] && echo "type_a=iq4_xs_soa,type_b=f32,m=17408,n=3,k=5120, type_a=iq4_xs_soa,type_b=f32,m=17408,n=5,k=5120, type_a=q4_K_soa,type_b=f32,m=17408,n=3,k=5120, type_a=q4_K_soa,type_b=f32,m=17408,n=5,k=5120, type_a=q5_K_soa,type_b=f32,m=17408,n=3,k=5120, type_a=q5_K_soa,type_b=f32,m=17408,n=5,k=5120," ); do
    for rep in $(seq 1 "$REPS"); do
      for h in 0 $HDR; do
        o=$(env $ENVS GGML_MV_UD_HDR=$h "$BIN/test-backend-ops" perf -b MTL0 -o MUL_MAT -p "$f" 2>&1)
        us=$(grep -o "[0-9.]* us/run" <<<"$o" | head -1)
        k=$(grep -o "loaded kernel_mul_mv_[a-z0-9_]*_soa_w[0-9]_v[0-9]*" <<<"$o" | tail -1 | sed 's/loaded //')
        printf "  %-50s hdr=%d rep%d  %-14s %s\n" "$f" "$h" "$rep" "$us" "$k"
      done
    done
  done
  ;;
esac

case " $STEPS " in *" e2e "*)
  echo; echo "--- e2e: ud fixed depth 3 (every verify at width 4), pick env, hdr 0 vs $HDR interleaved x$REPS (run-w8-decomp.sh anchors) ---"
  for r in $(seq 1 "$REPS"); do
    for h in 0 $HDR; do
      TAG="$TAG-hdr$h-r$r" LINES=ud DEPTHS=3 STEPS=anchor EXTRA_ENV="GGML_MV_UD_HDR=$h" "$B/perf/run-w8-decomp.sh" 2>&1 | grep -E "^\s*\[|died|ABORT|timeout" | sed "s/^/  hdr=$h r$r /"
      grep -h -o "loaded kernel_mul_mv_\(iq4_xs\|q4_K\|q5_K\)_soa_w[0-9]_v[0-9]*" "$OUT/$TAG-hdr$h-r$r-ud-d3-anchor.server.log" | sort -u | sed 's/^/      /'
    done
  done
  ;;
esac
echo; echo "logs: $OUT/$TAG-*"
