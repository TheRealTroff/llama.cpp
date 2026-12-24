#!/usr/bin/env python3
"""Run the sealed cohorts serially, retaining every failed control."""
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("study", ROOT/"perf/freeze-prefetch-window.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    out = study.STUDY
    for name, digest in study.read(out/"sealed.json").items():
        assert study.sha(out/name) == digest
    assert study.read(out/"validation/runtime-validation.json")["passed"]
    assert study.read(out/"validation/correctness.json")["passed"]

    def run(name):
        directory = out/name
        with (directory/"runner.log").open("x") as log:
            subprocess.run(["python3", str(directory/"artifacts/metal-measurement.py"), "run", str(directory)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        analysis = study.read(directory/"analysis.json")
        print(name, analysis["verdict"], flush=True)
        return analysis

    qualification = "qualification"
    if not run(qualification)["passed"]:
        qualification = "qualification-backup"
        assert run(qualification)["passed"], "Both frozen qualifications failed; timing stopped"
    study.write(out/"qualification-used.json", dict(dataset=qualification, analysis_sha256=study.sha(out/qualification/"analysis.json")))
    for name in study.read(out/"prediction.json")["datasets_in_order"]:
        run(name)


if __name__ == "__main__":
    main()
