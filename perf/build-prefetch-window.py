#!/usr/bin/env python3
"""Build the prefetch footprint study and its original-kernel bridge controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"build-prefetch-window"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location("builder", ROOT/"perf/build-skinny-pingpong.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    OUT.mkdir(exist_ok=False)
    baseline = ROOT/"build-measurement"
    evidence = json.loads((baseline/"code-validation.json").read_text())
    assert sha(baseline/"experiment.metal") == evidence["source_sha256"]
    source = (baseline/"experiment.metal").read_text()
    inputs = {str(baseline/"experiment.metal"): sha(baseline/"experiment.metal")}
    archive = ROOT.parent/"kvquant-experiments/results"
    for folder, name in [("m4-prefetch-candidate-oct29", "skinny_prefetch2"),
                         ("m4-prefetch-early-candidate-oct29", "skinny_prefetch_early")]:
        path = archive/folder/"artifacts/experiment.metal"
        text = path.read_text()
        start = text.index("kernel void "+name+"(")
        opening = text.index("{", start)
        body = text[start:builder.matching_brace(text, opening)+1]
        source += "\n"+body+"\n"+builder.window_kernel(body, name+"_window")+"\n"
        inputs[str(path)] = sha(path)
    generated = OUT/"experiment.metal"
    generated.write_text(source)
    subprocess.run(["xcrun", "metal", "-fmodules-cache-path="+str(OUT/"module-cache"),
                    "-DTURBO_USE_PAIR_LUT=1", "-I", str(ROOT/"ggml/src"), "-I", str(ROOT/"ggml/src/ggml-metal"),
                    "-c", str(generated), "-o", str(OUT/"experiment.air")], check=True)
    subprocess.run(["xcrun", "metallib", str(OUT/"experiment.air"), "-o", str(OUT/"experiment.metallib")], check=True)
    for name in ["metal-measurement", "measurement_alu.mir", "alu-joined.json", "alu-stats.txt"]:
        shutil.copy2(baseline/name, OUT/name)
    (OUT/"generation.json").write_text(json.dumps(dict(inputs=inputs, source_sha256=sha(generated),
        metallib_sha256=sha(OUT/"experiment.metallib"), host_sha256=sha(OUT/"metal-measurement")), indent=2)+"\n")


if __name__ == "__main__":
    main()
