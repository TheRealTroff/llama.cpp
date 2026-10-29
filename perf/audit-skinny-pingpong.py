#!/usr/bin/env python3
"""Record offline compiler evidence; does not execute Metal kernels."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location("agx_disasm", ROOT/"perf/agx-disasm.py")
    disasm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(disasm)
    baseline = json.loads((ROOT/"build-measurement/code-validation.json").read_text())
    report = {
        "scope": "Offline compiler evidence only; no candidate GPU execution or timing",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "specialization_short": {702: 1, 703: 1, 704: 1, 705: 1, 708: 2, 713: 0, 714: 0},
        "runtime_validation": "pending",
        "builds": {},
    }
    for directory in ("build-pingpong", "build-pingpong-mma"):
        build = ROOT/directory
        generation = json.loads((build/"generation.json").read_text())
        assert generation["generated_sha256"] == sha(build/"experiment.metal")
        spill = {}
        for line in (build/"prescreen.txt").read_text().splitlines()[1:]:
            name, size, count, route = line.split()
            spill[name] = dict(text_bytes=int(size), per_thread_spill_bytes=int(count), route=route)
        result = dict(source_sha256=sha(build/"experiment.metal"),
                      metallib_sha256=sha(build/"experiment.metallib"), kernels={})
        for native in sorted((build/"native").glob("*.gpubin")):
            name = native.stem
            data = disasm.text_section(disasm.native_image(str(native)))
            entry = dict(spill[name], text_sha256=hashlib.sha256(data).hexdigest())
            assert entry["text_bytes"] == len(data)
            if name in baseline:
                entry["qualified_baseline_text_identical"] = entry["text_sha256"] == baseline[name]["text_sha256"]
                assert entry["qualified_baseline_text_identical"]
            joined = build/(name+"-joined.json")
            if joined.exists():
                rows = json.loads(joined.read_text())["instructions"]
                mir = build/(name+".mir")
                debug = build/(name+".debug.gpubin")
                entry["debug_native_text_identical"] = data == disasm.text_section(disasm.native_image(str(debug)))
                assert entry["debug_native_text_identical"]
                entry.update(body_instructions=len(rows),
                             mir_register_span=1+max(map(int, re.findall(r"(?<![A-Za-z])r(\d+)", mir.read_text()))),
                             register_measure="highest physical r index in final MIR plus one; runtime allocation unverified",
                             mir_sha256=sha(mir), joined_sha256=sha(joined),
                             block_instructions=dict(collections.Counter(r["bb"] for r in rows)))
            result["kernels"][name] = entry
        report["builds"][directory] = result
    path = ROOT/"perf/skinny-pingpong-offline.json"
    encoded = json.dumps(report, indent=2, sort_keys=True)+"\n"
    if path.exists():
        assert path.read_text() == encoded, "Offline evidence changed; retain the old report before revising"
    else:
        path.write_text(encoded)
    print(path)


if __name__ == "__main__":
    main()
