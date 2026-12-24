#!/usr/bin/env python3
"""Freeze, run, and audit paired M4 Pro measurements. Standard library only."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics as st
import subprocess

ROOT = Path(__file__).resolve().parents[1]
T7 = 2.364624251
METHOD = "shared-output-packets-v2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def interval(values):
    require(len(values) == 8 and all(math.isfinite(v) and v > 0 for v in values), "Need eight finite positive process ratios")
    logs = [math.log(v) for v in values]
    center = st.mean(logs)
    half = T7 * st.stdev(logs) / math.sqrt(8)
    return {"estimate": math.exp(center), "ci95": [math.exp(center-half), math.exp(center+half)], "process_values": values}


def contained(result, bounds):
    lo, hi = result["ci95"]
    return bounds[0] <= lo and hi <= bounds[1]


def comparison_decision(results):
    if not all(r["passed"] for r in results):
        return dict(verdict="invalid-controls-or-diagnostics")
    effect = next(r for r in results if r["name"] == "comparison")["estimate"]
    controls = [r["estimate"] for r in results if r["name"] in ("null-a", "null-b")]
    require(len(controls) == 2, "Both contemporaneous null controls are required")
    guard = max(abs(math.log(v)) for control in controls for v in control["ci95"])
    lo, hi = effect["ci95"]
    lo, hi = lo/math.exp(guard), hi*math.exp(guard)
    verdict = "faster" if hi < .98 else "slower" if lo > 1.02 else "equivalent-within-2pct" if lo >= .98 and hi <= 1.02 else "inconclusive"
    return dict(verdict=verdict, control_log_guard=guard, decision_interval=[lo, hi],
                assumption="Null-control log-bias bound also bounds comparison bias; this sensitivity interval is not a joint 95% confidence interval")


def conditions(pair=None):
    if pair:
        require(len(pair["arms"]) == 2, "Comparison needs two arms")
        base = {"m": pair["m"], "k": pair["k"]}
        a, b = pair["arms"]
        return [dict(base, name="null-a", arms=[a, a], bounds=[.99, 1.01]),
                dict(base, name="null-b", arms=[b, b], bounds=[.99, 1.01]),
                dict(base, name="comparison", arms=[a, b], bounds=None)]
    result = []
    for window, pad in [(0, 0), (0, 16384), (2, 0), (64, 16384)]:
        a = {"kernel": "skinny_window", "window": window, "pad": pad, "dispatches": 2}
        result.append(dict(name=f"null-w{window}-p{pad}", m=17408, k=5120, arms=[a, a], bounds=[.99, 1.01]))
    a = {"kernel": "kernel_mul_mm_skinny_q4_0_soa_f32", "pad": 0, "dispatches": 2}
    result.append(dict(name="null-production", m=17408, k=5120, arms=[a, a], bounds=[.99, 1.01]))
    a = {"kernel": "measurement_alu", "steps": 40000, "dispatches": 2}
    result.append(dict(name="positive-2pct", m=32, k=64, arms=[a, dict(a, steps=40800)], bounds=[1.015, 1.025]))
    a = {"kernel": "skinny_window", "window": 2, "pad": 0, "dispatches": 2}
    result.append(dict(name="positive-double", m=17408, k=5120, arms=[a, dict(a, dispatches=4)], bounds=[1.9, 2.1]))
    return result


def freeze(out, seed, pair=None, build=None):
    build = (build or ROOT/"build-measurement").resolve()
    evidence = read(build/"code-validation.json")
    require(evidence.get("metallib_sha256") == sha(build/"experiment.metallib"), "Native inspection does not identify this metallib")
    require(evidence.get("source_sha256") == sha(build/"experiment.metal"), "Native inspection does not identify this generated source")
    cells = conditions(pair)
    require(all(arm["kernel"] in evidence for cell in cells for arm in cell["arms"]), "Missing kernel-specific native inspection")
    out.mkdir(parents=True, exist_ok=False)
    (out/"plans").mkdir()
    (out/"artifacts").mkdir()
    rng = random.Random(seed)
    jobs = []
    for wave in range(8):
        order = list(range(len(cells)))
        rng.shuffle(order)
        for cell_id in order:
            cell = cells[cell_id]
            slots = [0]*4 + [1]*4
            rng.shuffle(slots)
            packets = []
            for slot in slots:
                prefix = ["AB", "BA"]*2
                pairs = ["AB", "BA"]*14
                rng.shuffle(prefix)
                rng.shuffle(pairs)
                packets.append(dict(order="".join(prefix+pairs), output_flip=slot, conditioning_pairs=4))
            plan = dict(m=cell["m"], k=cell["k"], arms=cell["arms"], warm_ms=250, packets=packets)
            name = f"{len(jobs):03d}-{cell['name']}-r{wave}"
            write(out/"plans"/(name+".json"), plan)
            jobs.append(dict(name=name, condition=cell["name"], wave=wave))
    sources = [build/"metal-measurement", build/"experiment.metallib",
               build/"experiment.metal", ROOT/"perf/metal-measurement.mm",
               ROOT/"perf/metal-measurement.py", ROOT/"perf/build-metal-measurement.py", ROOT/"perf/test-metal-measurement.py",
               build/"code-validation.json", build/"measurement_alu.mir",
               build/"alu-joined.json", build/"alu-stats.txt",
               ROOT/"ggml/src/ggml-metal/ggml-metal-impl.h"]
    for source in sources:
        shutil.copy2(source, out/"artifacts"/source.name)
    protocol = dict(method=METHOD, created=now(), seed=seed, processes_per_condition=8, build_directory=str(build),
                    uncertainty_unit="fresh process; same-session inference, not independent days",
                    primary="geometric mean of process B/A ratios; each ratio uses all measured GPU durations",
                    interval="two-sided Student t, df=7, on log process ratios; no dispatch-level pseudoreplication",
                    diagnostics="order and output-buffer ratio contrasts: entire 95% CI within [0.98,1.02]",
                    comparison_guard="Expand the comparison CI in log space by the largest absolute endpoint of the A/A and B/B log CIs before applying 2% decision limits",
                    minimum_meaningful_change=.02, conditions=cells, jobs=jobs,
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    limitations=["GPU command-buffer elapsed time, not load latency or end-to-end token throughput",
                                 "Shared-output dependency and queued warm work define the measured regime",
                                 "No outlier removal; conditioning prefix fixed before timing",
                                 "Per-condition intervals are not simultaneous familywise intervals",
                                 "Fresh processes can share thermal/frequency state; repeat on another session before promotion"])
    write(out/"protocol.json", protocol)
    paths = [out/"protocol.json", *sorted((out/"plans").glob("*.json")), *sorted((out/"artifacts").iterdir())]
    write(out/"manifest.json", {str(p.relative_to(out)): sha(p) for p in paths})
    print(f"Frozen {len(jobs)} jobs in {out}", flush=True)


def verify_manifest(out):
    manifest = read(out/"manifest.json")
    for relative, digest in manifest.items():
        require(sha(out/relative) == digest, "Changed frozen artifact: " + relative)
    protocol = read(out/"protocol.json")
    require(protocol["method"] == METHOD, "Unsupported measurement method")
    require(protocol["processes_per_condition"] == 8, "Unsupported replication count")
    require(len(protocol["jobs"]) == len(protocol["conditions"])*8, "Incomplete job plan")
    return protocol


def parse_process(plan, rows):
    complete = [r for r in rows if r["kind"] == "complete"]
    prepared = [r for r in rows if r["kind"] == "prepared"]
    pipelines = [r for r in rows if r["kind"] == "pipeline"]
    raw = [r for r in rows if r["kind"] == "measurement"]
    require(len(complete) == len(prepared) == 1 and rows[-1] == complete[0], "Missing completion/preparation")
    require(len(pipelines) == 2 and [r["config"] for r in pipelines] == plan["arms"], "Pipeline/plan mismatch")
    require(all(r["execution_width"] == 32 for r in pipelines), "Unexpected execution width")
    require(prepared[0]["device"] == "Apple M4 Pro" and prepared[0]["preflight_checks"] == 4, "Missing numerical preflight")
    c = complete[0]
    require(not c["captured"] and c["validated_packets"] == len(plan["packets"]), "Capture or incomplete validation")
    require(c["warm_gpu_ms"] >= plan["warm_ms"], "Incomplete warmup")
    require(c["measurements"] == len(raw) == sum(len(p["order"]) for p in plan["packets"]), "Incomplete observations")
    selected = []
    previous = 0
    cursor = 0
    for packet_id, packet in enumerate(plan["packets"]):
        for index, label in enumerate(packet["order"]):
            r = raw[cursor]
            cursor += 1
            expected = (packet_id, index, label, packet["output_flip"], index < 2*packet["conditioning_pairs"])
            actual = tuple(r[k] for k in ("packet", "index", "label", "slot", "conditioning"))
            require(actual == expected, "Observation order/assignment mismatch")
            start, end, duration = r["gpu_start"], r["gpu_end"], r["gpu_ns"]
            require(all(math.isfinite(x) for x in (start, end, duration, r["gap_ns"])), "Nonfinite timestamp")
            require(0 < start < end and duration > 0, "Invalid duration")
            require(abs((end-start)*1e9-duration) < 1, "Inconsistent duration")
            gap = (start-previous)*1e9 if previous else 0
            require(abs(gap-r["gap_ns"]) < 1 and gap >= -1, "Overlapping command-buffer intervals")
            previous = end
            require(r["logical_dispatches"] == plan["arms"][ord(label)-ord('A')].get("dispatches", 1), "Dispatch count mismatch")
            if not r["conditioning"]:
                selected.append(dict(r, pair_order=packet["order"][(index//2)*2:(index//2)*2+2]))

    def ratio(rs):
        a = [r["gpu_ns"] for r in rs if r["label"] == "A"]
        b = [r["gpu_ns"] for r in rs if r["label"] == "B"]
        require(len(a) == len(b) and len(a) > 0, "Unbalanced measured arms")
        return sum(b)/sum(a)

    order = [ratio([r for r in selected if r["pair_order"] == key]) for key in ("AB", "BA")]
    slots = [ratio([r for r in selected if r["slot"] == key]) for key in (0, 1)]
    packets = [ratio([r for r in selected if r["packet"] == key]) for key in range(len(plan["packets"]))]
    return dict(ratio=ratio(selected), order_contrast=order[0]/order[1], slot_contrast=slots[0]/slots[1],
                packet_ratios=packets, measurements=len(selected), raw_measurements=len(raw),
                a_mean_us=st.mean(r["gpu_ns"] for r in selected if r["label"] == "A")/1000,
                b_mean_us=st.mean(r["gpu_ns"] for r in selected if r["label"] == "B")/1000,
                max_gpu_us=max(r["gpu_ns"] for r in selected)/1000,
                min_gap_ns=min(r["gap_ns"] for r in raw), os=prepared[0]["os"])


def analyze(out):
    protocol = verify_manifest(out)
    all_processes = []
    for job in protocol["jobs"]:
        name = job["name"]
        receipt = read(out/(name+".receipt.json"))
        require(receipt["returncode"] == 0 and receipt["manifest_sha256"] == sha(out/"manifest.json"), "Failed run or changed manifest")
        for suffix in ("jsonl", "stderr"):
            require(sha(out/(name+"."+suffix)) == receipt[suffix+"_sha256"], "Changed raw results")
        plan = read(out/"plans"/(name+".json"))
        rows = [json.loads(line) for line in (out/(name+".jsonl")).read_text().splitlines()]
        all_processes.append(dict(job, **parse_process(plan, rows)))
    results = []
    for cell in protocol["conditions"]:
        ps = [p for p in all_processes if p["condition"] == cell["name"]]
        require(sorted(p["wave"] for p in ps) == list(range(8)), "Missing/duplicate repetition")
        estimate = interval([p["ratio"] for p in ps])
        order = interval([p["order_contrast"] for p in ps])
        slot = interval([p["slot_contrast"] for p in ps])
        checks = dict(order=contained(order, [.98, 1.02]), output_slot=contained(slot, [.98, 1.02]))
        if cell["bounds"]:
            checks["expected_effect"] = contained(estimate, cell["bounds"])
        results.append(dict(name=cell["name"], estimate=estimate, order=order, output_slot=slot,
                            expected_bounds=cell["bounds"], checks=checks, passed=all(checks.values()), processes=ps))
    passed = all(r["passed"] for r in results)
    verdict = "qualified" if passed else "not-qualified"
    decision = None
    if any(r["name"] == "comparison" for r in results):
        decision = comparison_decision(results)
        verdict = decision["verdict"]
    result = dict(method=METHOD, analyzed=now(), manifest_sha256=sha(out/"manifest.json"),
                  passed=passed, verdict=verdict, decision=decision, conditions=results, limitations=protocol["limitations"])
    if (out/"analysis.json").exists():
        previous = read(out/"analysis.json")
        expected = dict(result)
        previous.pop("analyzed", None)
        expected.pop("analyzed", None)
        previous.setdefault("decision", None)
        require(previous == expected, "Reanalysis differs; existing evidence retained")
    else:
        write(out/"analysis.json", result)
    lines = [f"Measurement result: {verdict}", "", "B/A GPU command-buffer duration; 95% intervals use eight process estimates.", "",
             "| Condition | Ratio | 95% interval | Gates |", "|---|---:|---:|---|"]
    for r in results:
        e = r["estimate"]
        lines.append(f"| {r['name']} | {e['estimate']:.5f} | {e['ci95'][0]:.5f} - {e['ci95'][1]:.5f} | {'pass' if r['passed'] else 'FAIL'} |")
    if decision and "decision_interval" in decision:
        lo, hi = decision["decision_interval"]
        lines += ["", f"Control-expanded decision interval: {lo:.5f} - {hi:.5f}.", decision["assumption"]+"."]
    lines += ["", *["- "+s for s in protocol["limitations"]], ""]
    if not (out/"report.md").exists():
        (out/"report.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    return result


def snapshot(path):
    commands = [["sw_vers"], ["uname", "-a"], ["pmset", "-g", "batt"], ["pmset", "-g", "therm"], ["ps", "-axo", "pid=,comm="]]
    rows = []
    for command in commands:
        r = subprocess.run(command, text=True, capture_output=True, timeout=20)
        rows.append(dict(command=command, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr))
    write(path, dict(time=now(), observations=rows))
    return rows[-1]["stdout"]


def run(out):
    protocol = verify_manifest(out)
    require(sha(__file__) == sha(out/"artifacts/metal-measurement.py"), "Runner changed since freeze; run the archived artifacts/metal-measurement.py")
    require(not (out/"started.json").exists(), "Run directory already started; retain it and freeze a new one")
    with open("/tmp/llama-latency-experiments.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ps = snapshot(out/"environment-before.json")
        conflicting = {"metal-measurement", "skinny-footprint", "skinny-footprint-queued", "llama-bench", "test-backend-ops", "llama-server", "dependent-loads"}
        require(not any(Path(line.split(maxsplit=1)[1]).name in conflicting for line in ps.splitlines() if len(line.split(maxsplit=1)) == 2), "Another benchmark/server is active")
        write(out/"started.json", dict(time=now(), manifest_sha256=sha(out/"manifest.json")))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MTL_", "GGML_", "LLAMA_", "DYLD_"))}
        for i, job in enumerate(protocol["jobs"]):
            name = job["name"]
            begin = now()
            command = ["caffeinate", "-i", str(out/"artifacts/metal-measurement"), str(out/"artifacts/experiment.metallib"), str(out/"plans"/(name+".json"))]
            with (out/(name+".jsonl")).open("x") as stdout, (out/(name+".stderr")).open("x") as stderr:
                try:
                    code = subprocess.run(command, stdout=stdout, stderr=stderr, env=env, timeout=180).returncode
                except subprocess.TimeoutExpired:
                    code = -999
            write(out/(name+".receipt.json"), dict(start=begin, end=now(), returncode=code,
                  manifest_sha256=sha(out/"manifest.json"), jsonl_sha256=sha(out/(name+".jsonl")), stderr_sha256=sha(out/(name+".stderr"))))
            require(code == 0, "Benchmark failed; raw output retained: " + name)
            print(f"Completed {i+1}/{len(protocol['jobs'])}: {name}", flush=True)
        snapshot(out/"environment-after.json")
        verify_manifest(out)
    analyze(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "analyze"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=281001)
    parser.add_argument("--pair", type=Path, help="JSON m,k,arms for an A/B comparison with concurrent A/A and B/B controls")
    parser.add_argument("--build", type=Path, help="Build artifacts to freeze; default build-measurement")
    args = parser.parse_args()
    out = args.directory.resolve()
    if args.action == "freeze":
        freeze(out, args.seed, read(args.pair) if args.pair else None, args.build)
    elif args.action == "run":
        run(out)
    else:
        analyze(out)


if __name__ == "__main__":
    main()
