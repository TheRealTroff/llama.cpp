#!/usr/bin/env python3
"""Freeze and run one complete follow-up after the retained failed replication."""
import datetime as dt
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("study", ROOT/"perf/freeze-prefetch-window.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    out = study.STUDY
    measure = study.module("measure", ROOT/"perf/metal-measurement.py")
    assert not (out/"replication3.json").exists()
    score = study.read(out/"score.json")
    assert not score["comparisons"]["cohort2-early-w0"]["passed"]
    datasets = []
    for index, (tag, window) in enumerate([("pf2",2), ("early",0), ("pf2",0), ("early",2)]):
        name = f"cohort3-{tag}-w{window}"
        pair = study.read(out/"pairs"/f"cohort1-{tag}-w{window}.json")
        measure.freeze(out/name, 292100+index, pair, study.BUILD)
        datasets.append(name)
    record = dict(frozen=dt.datetime.now(dt.timezone.utc).isoformat(),
        reason="The last earlier-prefetch case of cohort 2 failed measurement controls; preserve original scores and run one complete additional cohort",
        status="Replication of observed cases, not a new held-out prediction",
        termination="This is the final cohort for this study, regardless of gate outcomes",
        original_score_sha256=study.sha(out/"score.json"), prediction_sha256=study.sha(out/"prediction.json"),
        datasets=datasets, manifests={name:study.sha(out/name/"manifest.json") for name in datasets})
    study.write(out/"replication3.json", record)
    for name in datasets:
        directory = out/name
        with (directory/"runner.log").open("x") as log:
            subprocess.run(["python3", str(directory/"artifacts/metal-measurement.py"), "run", str(directory)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(name, study.read(directory/"analysis.json")["verdict"], flush=True)


if __name__ == "__main__":
    main()
