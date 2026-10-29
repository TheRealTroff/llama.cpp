#!/usr/bin/env python3
"""Run sealed numerical checks and capture the exact footprint pipelines."""
import datetime as dt
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("study", ROOT/"perf/freeze-prefetch-window.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    out = study.STUDY/"validation"
    record = study.read(study.STUDY/"prediction.json")
    for name, digest in study.read(study.STUDY/"sealed.json").items():
        assert study.sha(study.STUDY/name) == digest, name
    assert study.sha(study.BUILD/"metal-measurement") == record["host_sha256"]
    assert study.sha(study.BUILD/"experiment.metallib") == record["builds"]["metallib_sha256"]
    measure = study.module("measure", ROOT/"perf/metal-measurement.py")
    with open("/tmp/llama-latency-experiments.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ps = measure.snapshot(out/"environment-before.json")
        conflicts = {"metal-measurement", "llama-bench", "test-backend-ops", "llama-server", "dependent-loads", "skinny-footprint", "skinny-footprint-queued"}
        assert not any(Path(line.split(maxsplit=1)[1]).name in conflicts for line in ps.splitlines() if len(line.split(maxsplit=1)) == 2)
        study.write(out/"started.json", dict(time=dt.datetime.now(dt.timezone.utc).isoformat(), prediction_sha256=study.sha(study.STUDY/"prediction.json")))
        env = {k:v for k,v in os.environ.items() if not k.startswith(("MTL_", "GGML_", "LLAMA_", "DYLD_"))}
        for name in record["correctness"]+record["captures"]:
            capture = name in record["captures"]
            run_env = dict(env, MTL_CAPTURE_ENABLED="1") if capture else env
            with (out/(name+".jsonl")).open("x") as stdout, (out/(name+".stderr")).open("x") as stderr:
                result = subprocess.run(["caffeinate", "-i", str(study.BUILD/"metal-measurement"),
                    str(study.BUILD/"experiment.metallib"), str(out/(name+".json"))],
                    env=run_env, stdout=stdout, stderr=stderr, timeout=180)
            assert result.returncode == 0, name
            rows = [json.loads(s) for s in (out/(name+".jsonl")).read_text().splitlines()]
            assert rows[-1]["kind"] == "complete" and rows[-1]["captured"] == capture
            assert next(x for x in rows if x["kind"] == "prepared")["preflight_checks"] == 4
            print(name, "passed", flush=True)
        study.write(out/"correctness.json", dict(passed=True, cases=record["correctness"], captures=record["captures"],
            plan_and_output_sha256={p.name:study.sha(p) for p in sorted(out.iterdir()) if p.suffix in (".json", ".jsonl", ".stderr")}))
        for name in record["captures"]:
            profile = out/(name+"-profile")
            with (out/(name+"-replay.log")).open("x") as log:
                subprocess.run(["python3", str(ROOT/"perf/metal-profile-headless.py"),
                    str(out/(name+".gputrace")), str(profile)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
            with (out/(name+"-stats.txt")).open("x") as log:
                subprocess.run(["python3", str(ROOT/"perf/gpuprofiler-stats.py"), str(profile/"streamData")], stdout=log, check=True)
            with (out/(name+"-instructions.log")).open("x") as log:
                subprocess.run(["/Users/troff/play/.venv-convert/bin/python3", str(ROOT/"perf/shaderprof-table.py"),
                    str(profile/"raw"), "--json", str(out/(name+"-instructions.json"))], stdout=log, stderr=subprocess.STDOUT, check=True)
            for arm in study.read(out/(name+".json"))["arms"]:
                kernel = arm["kernel"]
                with (out/(name+"-"+kernel+"-joined.txt")).open("x") as log:
                    subprocess.run(["python3", str(ROOT/"perf/agx-mir-align.py"), str(study.BUILD/(kernel+".mir")),
                        str(study.BUILD/(kernel+"-decode.json")), "--profile", str(out/(name+"-instructions.json")), "--kernel", kernel,
                        "--json", str(out/(name+"-"+kernel+"-joined.json"))], stdout=log, stderr=subprocess.STDOUT, check=True)
            print(name, "profiled and joined", flush=True)
        measure.snapshot(out/"environment-after.json")


if __name__ == "__main__":
    main()
