#!/usr/bin/env python3
"""Seal the footprint hypotheses and all plans before candidate GPU execution."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/"build-prefetch-window"
RESULTS = ROOT.parent/"kvquant-experiments/results"
STUDY = RESULTS/"m4-prefetch-window-study-oct29"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm(kernel, window=0, dispatches=2):
    return dict(kernel=kernel, abi="window" if kernel.endswith("_window") else "skinny",
                window=window, dispatches=dispatches, pad=0)


def main():
    STUDY.mkdir(exist_ok=False)
    measure = module("measure", ROOT/"perf/metal-measurement.py")
    disasm = module("disasm", ROOT/"perf/agx-disasm.py")
    qualified = read(ROOT/"build-measurement/code-validation.json")
    offline = read(ROOT/"perf/skinny-pingpong-offline.json")["builds"]["build-pingpong"]["kernels"]
    prior = ROOT.parent/"llama.cpp-skinny-prefetch"
    evidence = dict(metallib_sha256=sha(BUILD/"experiment.metallib"), source_sha256=sha(BUILD/"experiment.metal"))
    for native in sorted((BUILD/"native").glob("*.gpubin")):
        name = native.stem
        text = disasm.text_section(disasm.native_image(str(native)))
        if name in qualified:
            previous = qualified[name]
        elif name in offline:
            previous = offline[name]
        else:
            directory = "build-prefetch" if name == "skinny_prefetch2" else "build-prefetch-early"
            previous = read(prior/directory/"code-validation.json")[name]
        digest = hashlib.sha256(text).hexdigest()
        assert digest == previous["text_sha256"], name+" changed native text"
        evidence[name] = dict(previous, text_sha256=digest, text_bytes=len(text), native_identity_checked=True,
                             current_library_runtime_validation="pending; prediction frozen before execution")
    write(BUILD/"code-validation.json", evidence)
    for name in ("skinny_window", "skinny_prefetch2_window", "skinny_prefetch_early_window"):
        for suffix in (".mir", "-decode.json", "-joined.json", "-stats.txt"):
            shutil.copy2(ROOT/"build-pingpong"/(name+suffix), BUILD/(name+suffix))

    prediction = read(RESULTS/"m4-prefetch-prediction-oct29/prediction.json")
    models = {
        "footprint-independent-relative-cost": dict(center=1, band=[.985, 1.015],
            assumption="Candidate/base cost ratio does not depend materially on the weight address window"),
        "half-footprint-excess-hidden": dict(prediction["models"]["exposed-delay"],
            assumption="Prefetch halves the baseline footprint excess; multiplicative execution/state cost is independent of window and cancels in the interaction"),
    }
    pairdir = STUDY/"pairs"
    pairdir.mkdir()
    datasets = []
    for name, seed in [("qualification", 291910), ("qualification-backup", 291911)]:
        measure.freeze(STUDY/name, seed, build=BUILD)
    for tag, original, diagnostic in [
        ("base", "kernel_mul_mm_skinny_q4_0_soa_f32", "skinny_window"),
        ("pf2", "skinny_prefetch2", "skinny_prefetch2_window"),
        ("early", "skinny_prefetch_early", "skinny_prefetch_early_window"),
    ]:
        name = "bridge-"+tag
        pair = dict(m=17408, k=5120, arms=[arm(original), arm(diagnostic)])
        write(pairdir/(name+".json"), pair)
        measure.freeze(STUDY/name, 291920+len(datasets), pair, BUILD)
        datasets.append(name)
    order = [("early", 0), ("pf2", 2), ("early", 2), ("pf2", 0)]
    for cohort in (1, 2):
        for tag, window in (order if cohort == 1 else list(reversed(order))):
            name = f"cohort{cohort}-{tag}-w{window}"
            kernel = "skinny_prefetch2_window" if tag == "pf2" else "skinny_prefetch_early_window"
            pair = dict(m=17408, k=5120, arms=[arm("skinny_window", window), arm(kernel, window)])
            write(pairdir/(name+".json"), pair)
            measure.freeze(STUDY/name, 291940+len(datasets), pair, BUILD)
            datasets.append(name)

    validation = STUDY/"validation"
    validation.mkdir()
    correctness = []
    for kernel in ("skinny_window", "skinny_prefetch2_window", "skinny_prefetch_early_window"):
        for m, k in [(32,64), (64,128), (32,192), (256,512), (32,5120), (5120,17408)]:
            name = f"correct-{kernel}-{m}-{k}"
            plan = dict(m=m, k=k, warm_ms=0, arms=[arm(kernel, 0, 1), arm(kernel, 2, 1)],
                packets=[dict(order="ABBA", output_flip=s, conditioning_pairs=0) for s in (0,1)])
            write(validation/(name+".json"), plan)
            correctness.append(name)
    captures = []
    for tag, kernel in [("pf2", "skinny_prefetch2_window"), ("early", "skinny_prefetch_early_window")]:
        for window in (0, 2):
            name = f"capture-{tag}-w{window}"
            plan = dict(m=32, k=5120, warm_ms=0,
                arms=[arm("skinny_window", window, 1), arm(kernel, window, 1)],
                packets=[dict(order="AB", output_flip=0, conditioning_pairs=0)],
                capture=str(validation/(name+".gputrace")))
            write(validation/(name+".json"), plan)
            captures.append(name)
    record = dict(frozen=dt.datetime.now(dt.timezone.utc).isoformat(), candidate_gpu_executions_before_freeze=0,
        observable="I = (candidate/base at full window) / (candidate/base at two-block window)",
        scope=dict(m=17408, k=5120, n=8, threadgroup_memory=5120, command_buffer_dispatches=2),
        models=models, calibration=str(RESULTS/"m4-prefetch-prediction-oct29/prediction.json"),
        calibration_sha256=sha(RESULTS/"m4-prefetch-prediction-oct29/prediction.json"),
        interval="[full.lower/small.upper, full.upper/small.lower] from contemporaneous control-expanded comparison intervals; sensitivity envelope, not a joint 95% confidence interval",
        scoring="Both comparisons must pass controls, correctness and runtime-code checks. Envelope contained in model band: compatible; disjoint: rejected; otherwise inconclusive. Score cohorts separately without refitting.",
        bridge_rule="Report original/diagnostic full-window comparisons. Require equivalence within 2% to transfer the old regression interpretation; a failed bridge does not invalidate a valid new within-diagnostic interaction.",
        qualification_rule="Use first qualification if all gates pass. If it fails, retain it and run the pre-frozen backup once with unchanged limits. If both fail, stop timing; no forecast scores.",
        datasets_in_order=datasets, correctness=correctness, captures=captures,
        builds=evidence, host_sha256=sha(BUILD/"metal-measurement"),
        caveats=["The bands are operational tolerances, not calibrated predictive confidence intervals",
                 "A footprint interaction does not uniquely identify physical load latency or register-limited residency",
                 "Fresh processes and reversed regime order do not guarantee independent machine state"])
    write(STUDY/"prediction.json", record)
    write(STUDY/"sealed.json", {str(p.relative_to(STUDY)): sha(p) for p in [
        STUDY/"prediction.json", *sorted(validation.glob("*.json")), *sorted(pairdir.glob("*.json")),
        *sorted(STUDY.glob("*/manifest.json"))]})
    print("Sealed", STUDY)


if __name__ == "__main__":
    main()
