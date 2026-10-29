#!/usr/bin/env python3
"""Verify profile structure and full/small executed-count agreement."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("study", ROOT/"perf/freeze-prefetch-window.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    stats = study.module("stats", ROOT/"perf/gpuprofiler-stats.py")
    out = study.STUDY/"validation"
    assert study.read(out/"correctness.json")["passed"]
    expected = {"skinny_window": (54, 376), "skinny_prefetch2_window": (59, 406), "skinny_prefetch_early_window": (55, 386)}
    result = dict(passed=True, metallib_sha256=study.sha(study.BUILD/"experiment.metallib"),
                  runtime_native_bytes_extracted=False, captures={}, full_small_execution_vectors_equal={})
    vectors = {}
    for capture in study.read(study.STUDY/"prediction.json")["captures"]:
        root, dec = stats.load(str(out/(capture+"-profile")/"streamData"))
        fields = {x["Compile Performance"]["Function Name"]: x
                  for x in dec(root["pipelinePerformanceStatistics"]).values()
                  if isinstance(x, dict) and isinstance(x.get("Compile Performance"), dict)}
        summary = {}
        for arm in study.read(out/(capture+".json"))["arms"]:
            kernel = arm["kernel"]
            regs, count = expected[kernel]
            f = fields[kernel]
            assert f["Temporary register count"] == regs, (kernel, f)
            assert f["Instruction count"] == count, (kernel, f)
            assert f["Spilled bytes"] == 0 and f["Thread invariant spilled bytes"] == 32, (kernel, f)
            path = out/(capture+"-"+kernel+"-joined.json")
            rows = study.read(path)["instructions"]
            assert len(rows) == count
            mma = [r for r in rows if r["op"] == 2884]
            assert len(mma) == 16 and {r["executed"] for r in mma} == {160}, (kernel, mma)
            vectors[capture, kernel] = [(r["offset"], r["size"], r["executed"]) for r in rows]
            summary[kernel] = dict(registers=regs, body_instructions=count, per_thread_spill_bytes=0,
                thread_invariant_spill_bytes=32, mma_sites=16, mma_executions_per_site=160,
                joined_sha256=study.sha(path))
        result["captures"][capture] = summary
    for tag, candidate in [("pf2", "skinny_prefetch2_window"), ("early", "skinny_prefetch_early_window")]:
        for kernel in ("skinny_window", candidate):
            assert vectors[f"capture-{tag}-w0",kernel] == vectors[f"capture-{tag}-w2",kernel], (tag,kernel)
            result["full_small_execution_vectors_equal"][tag+":"+kernel] = True
    result["caveat"] = "Runtime offsets, sizes, counts and allocation agree with offline inspection. Issued counts include masked lanes/iterations and are not completed memory transactions."
    study.write(out/"runtime-validation.json", result)
    print("Runtime structure and all full/small execution vectors verified")


if __name__ == "__main__":
    main()
