#!/usr/bin/env python3
"""Append a two-slice prefetch candidate to the verified measurement shader."""
from pathlib import Path
import argparse
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--early", action="store_true", help="Move one-slice prefetch before staging instead of adding a bank")
parser.add_argument("--unroll2", action="store_true", help="Pair the early form with an equally unrolled baseline")
args = parser.parse_args()
if args.unroll2 and not args.early:
    parser.error("--unroll2 requires --early")
root = Path(__file__).resolve().parents[1]
out = root / ("build-prefetch-early-u2" if args.unroll2 else "build-prefetch-early" if args.early else "build-prefetch")
out.mkdir(exist_ok=True)
source = (root / "build-measurement/experiment.metal").read_text()
name = "kernel_mul_mm_skinny_q4_0_soa_f32"
start = source.index("kernel void " + name + "(")
end = source.index("\n// 16-column variant", start)
body = source[start:end].replace(name, "skinny_prefetch2")
initial = """    ib += NK/32;

    float rp[64];"""
replacement = """    ib += NK/32;

    half next_dh = 0.h;
    uint next_q0 = 0, next_q1 = 0, next_q2 = 0, next_q3 = 0;
    if (args.ne00 > NK) {
        const uint next_ibx = (FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib;
        next_dh = *(device const half *)(row0 + 2*next_ibx);
        next_q0 = packs[4*next_ibx + 0];
        next_q1 = packs[4*next_ibx + 1];
        next_q2 = packs[4*next_ibx + 2];
        next_q3 = packs[4*next_ibx + 3];
        ib += NK/32;
    }

    float rp[64];"""
assert body.count(initial) == 1
body = body.replace(initial, replacement)
old = """        // prefetch slice t+1 while the MACs run
        if (loop_k + NK < args.ne00) {
            ibx = (FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib;
            dh = *(device const half *)(row0 + 2*ibx);
            q0 = packs[4*ibx + 0];
            q1 = packs[4*ibx + 1];
            q2 = packs[4*ibx + 2];
            q3 = packs[4*ibx + 3];
            ib += NK/32;
        }
"""
new = """        // Keep slice t+1 and fetch t+2 before the current MACs.
        dh = next_dh;
        q0 = next_q0; q1 = next_q1; q2 = next_q2; q3 = next_q3;
        if (loop_k + 2*NK < args.ne00) {
            ibx = (FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib;
            next_dh = *(device const half *)(row0 + 2*ibx);
            next_q0 = packs[4*ibx + 0];
            next_q1 = packs[4*ibx + 1];
            next_q2 = packs[4*ibx + 2];
            next_q3 = packs[4*ibx + 3];
            ib += NK/32;
        }
"""
assert body.count(old) == 1
body = body.replace(old, new)
if args.early:
    body = source[start:end].replace(name, "skinny_prefetch_early")
    assert body.count(old) == 1
    body = body.replace(old, "")
    point = body.index("        threadgroup_barrier(mem_flags::mem_threadgroup);", body.index("    for (int loop_k"))
    body = body[:point] + old.replace("// prefetch slice t+1 while the MACs run", "// Prefetch after dequantization, before staging the current slice.") + "\n" + body[point:]
if args.unroll2:
    loop = "    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {"
    replacement_loop = "    #pragma clang loop unroll_count(2)\n" + loop
    assert body.count(loop) == 1
    body = body.replace("skinny_prefetch_early", "skinny_prefetch_early_u2").replace(loop, replacement_loop)
    control_body = source[start:end].replace(name, "skinny_unroll2").replace(loop, replacement_loop)
    body += "\n" + control_body
(out / "experiment.metal").write_text(source + "\n" + body)
subprocess.run(["xcrun", "metal", "-fmodules-cache-path=" + str(out / "module-cache"),
                "-DTURBO_USE_PAIR_LUT=1", "-I", str(root / "ggml/src"), "-I", str(root / "ggml/src/ggml-metal"),
                "-c", str(out / "experiment.metal"), "-o", str(out / "experiment.air")], check=True)
subprocess.run(["xcrun", "metallib", str(out / "experiment.air"), "-o", str(out / "experiment.metallib")], check=True)
