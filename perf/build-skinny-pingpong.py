#!/usr/bin/env python3
"""Build explicit alternating K-step schedules for offline inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"build-measurement/experiment.metal"
NAME = "kernel_mul_mm_skinny_q4_0_soa_f32"
LOOP = "    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {"
PREFETCH = """        // prefetch slice t+1 while the MACs run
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


def matching_brace(source, opening):
    depth = 0
    for pos in range(opening, len(source)):
        depth += (source[pos] == "{") - (source[pos] == "}")
        if depth == 0:
            return pos
    raise ValueError("Unbalanced kernel body")


def rename_bank(text, bank):
    for old, new in {"dh": bank+"_scale", **{f"q{i}": f"{bank}{i}" for i in range(4)}}.items():
        text = re.sub(r"\b"+old+r"\b", new, text)
    return text


def load(bank, conditional):
    lines = ["ibx = (FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib;",
             f"{bank}_scale = *(device const half *)(row0 + 2*ibx);"]
    lines += [f"{bank}{i} = packs[4*ibx + {i}];" for i in range(4)]
    lines += ["ib += NK/32;"]
    if conditional:
        return "        if (loop_k + NK < args.ne00) {\n" + "".join("            "+s+"\n" for s in lines) + "        }\n"
    return "".join("        "+s+"\n" for s in lines)


def paired_kernel(original, early):
    loop_start = original.index(LOOP)
    opening = loop_start + len(LOOP)-1
    closing = matching_brace(original, opening)
    step = original[opening+1:closing]
    assert step.count(PREFETCH) == 1
    prefix = rename_bank(original[:loop_start], "a")
    prefix += "    half b_scale = 0.h;\n    uint b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n\n"

    def emit_step(current, following, conditional):
        block = rename_bank(step, current)
        old_fetch = rename_bank(PREFETCH, current)
        if following is None:
            return block.replace(old_fetch, "")
        fetch = load(following, conditional)
        if early:
            block = block.replace(old_fetch, "")
            where = block.index("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            return block[:where] + fetch + "\n" + block[where:]
        return block.replace(old_fetch, fetch)

    # Both steps exist in the pair loop; only the second refill needs a tail guard.
    body = "    int pair_k = 0;\n    for (; pair_k + NK < args.ne00; pair_k += 2*NK) {\n"
    body += "        {\n        const int loop_k = pair_k;\n" + emit_step("a", "b", False) + "        }\n"
    body += "        {\n        const int loop_k = pair_k + NK;\n" + emit_step("b", "a", True) + "        }\n"
    body += "    }\n    if (pair_k < args.ne00) {\n        const int loop_k = pair_k;\n"
    body += emit_step("a", None, False) + "    }"
    name = "skinny_pair_early" if early else "skinny_pair_late"
    return (prefix + body + original[closing+1:]).replace(NAME, name)


def window_kernel(body, name):
    original_name = re.search(r"kernel void (\w+)\(", body).group(1)
    body = body.replace(original_name, name)
    argument = "ushort sgitg[[simdgroup_index_in_threadgroup]])"
    assert body.count(argument) == 1
    body = body.replace(argument, "ushort sgitg[[simdgroup_index_in_threadgroup]],\n        constant uint & window_mask [[buffer(4)]])")
    address = "(FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib"
    assert body.count(address) in (2, 3)
    return body.replace(address, "ib & window_mask")


def mma_variant(body, name, count):
    old_name = re.search(r"kernel void (\w+)\(", body).group(1)
    loop = "FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {"
    assert body.count(loop) in (1, 3)
    replacement = f"#pragma clang loop unroll_count({count})\n        for (short ik = 0; ik < NK/8; ik++) {{"
    return body.replace(old_name, name).replace(loop, replacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mma-sweep", action="store_true", help="Also inspect inner MMA unroll counts 1, 2 and 4")
    args = parser.parse_args()
    out = ROOT/("build-pingpong-mma" if args.mma_sweep else "build-pingpong")
    out.mkdir(exist_ok=True)
    source = BASE.read_text()
    evidence = json.loads((BASE.parent/"code-validation.json").read_text())
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == evidence["source_sha256"]
    start = source.index("kernel void " + NAME + "(")
    end = source.index("\n// 16-column variant", start)
    original = source[start:end]
    late = paired_kernel(original, False)
    early = paired_kernel(original, True)
    kernels = [late, early, window_kernel(late, "skinny_pair_late_window"), window_kernel(early, "skinny_pair_early_window")]

    archive = ROOT.parent/"kvquant-experiments/results"
    prior_sources = {}
    for folder, old_name, new_name in [
        ("m4-prefetch-candidate-oct29", "skinny_prefetch2", "skinny_prefetch2_window"),
        ("m4-prefetch-early-candidate-oct29", "skinny_prefetch_early", "skinny_prefetch_early_window"),
    ]:
        path = archive/folder/"artifacts/experiment.metal"
        text = path.read_text()
        start = text.index("kernel void " + old_name + "(")
        opening = text.index("{", start)
        body = text[start:matching_brace(text, opening)+1]
        kernels.append(window_kernel(body, new_name))
        prior_sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    if args.mma_sweep:
        for count in (1, 2, 4):
            for body, name in [(original, "skinny_single"), (late, "skinny_pair_late"), (early, "skinny_pair_early")]:
                kernels.append(mma_variant(body, name+f"_mma{count}", count))

    generated = out/"experiment.metal"
    generated.write_text(source + "\n" + "\n".join(kernels))
    (out/"generation.json").write_text(json.dumps(dict(baseline_sha256=evidence["source_sha256"],
        mma_sweep=args.mma_sweep,
        prior_sources=prior_sources, generated_sha256=hashlib.sha256(generated.read_bytes()).hexdigest(),
        kernels=[re.search(r"kernel void (\w+)\(", k).group(1) for k in kernels]), indent=2))
    subprocess.run(["xcrun", "metal", "-fmodules-cache-path=" + str(out/"module-cache"),
                    "-DTURBO_USE_PAIR_LUT=1", "-I", str(ROOT/"ggml/src"), "-I", str(ROOT/"ggml/src/ggml-metal"),
                    "-c", str(generated), "-o", str(out/"experiment.air")], check=True)
    subprocess.run(["xcrun", "metallib", str(out/"experiment.air"), "-o", str(out/"experiment.metallib")], check=True)


if __name__ == "__main__":
    main()
