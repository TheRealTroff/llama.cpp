#!/usr/bin/env python3
"""Score the frozen footprint interaction without refitting either model."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication3", action="store_true")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("study", ROOT/"perf/freeze-prefetch-window.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    out = study.STUDY
    for name, digest in study.read(out/"sealed.json").items():
        assert study.sha(out/name) == digest, name
    prediction = study.read(out/"prediction.json")
    datasets = prediction["datasets_in_order"]
    cohorts = (1, 2)
    score_name, report_name = "score.json", "report.md"
    replication = None
    if args.replication3:
        replication = study.read(out/"replication3.json")
        assert replication["prediction_sha256"] == study.sha(out/"prediction.json")
        assert replication["original_score_sha256"] == study.sha(out/"score.json")
        for name, digest in replication["manifests"].items():
            assert study.sha(out/name/"manifest.json") == digest
        datasets = ["bridge-base", "bridge-pf2", "bridge-early"]+replication["datasets"]
        cohorts = (3,)
        score_name, report_name = "score-replication3.json", "report-replication3.md"
    qualification = study.read(out/"qualification-used.json")
    assert study.sha(out/qualification["dataset"]/"analysis.json") == qualification["analysis_sha256"]
    assert study.read(out/qualification["dataset"]/"analysis.json")["passed"]
    assert study.read(out/"validation/correctness.json")["passed"]
    assert study.read(out/"validation/runtime-validation.json")["passed"]
    comparisons = {}
    for name in datasets:
        directory = out/name
        subprocess.run(["python3", str(directory/"artifacts/metal-measurement.py"), "analyze", str(directory)], stdout=subprocess.DEVNULL, check=True)
        analysis = study.read(directory/"analysis.json")
        effect = next(c for c in analysis["conditions"] if c["name"] == "comparison")
        comparisons[name] = dict(passed=analysis["passed"], estimate=effect["estimate"]["estimate"],
            raw_ci95=effect["estimate"]["ci95"], decision=analysis["decision"],
            failed_gates={c["name"]:[k for k,v in c["checks"].items() if not v] for c in analysis["conditions"] if not c["passed"]},
            analysis_sha256=study.sha(directory/"analysis.json"))
    interactions = []
    for cohort in cohorts:
        for tag in ("pf2", "early"):
            full = comparisons[f"cohort{cohort}-{tag}-w0"]
            small = comparisons[f"cohort{cohort}-{tag}-w2"]
            row = dict(cohort=cohort, schedule=tag, valid=full["passed"] and small["passed"],
                original_kernel_bridge_equivalent=all(comparisons["bridge-"+key]["decision"]["verdict"] == "equivalent-within-2pct" for key in ("base",tag)))
            if row["valid"]:
                fl, fh = full["decision"]["decision_interval"]
                sl, sh = small["decision"]["decision_interval"]
                lo, hi = fl/sh, fh/sl
                row.update(estimate=full["estimate"]/small["estimate"], sensitivity_interval=[lo,hi], models={})
                for name, model in prediction["models"].items():
                    lower, upper = model["band"]
                    row["models"][name] = "compatible" if lower <= lo and hi <= upper else "rejected" if hi < lower or lo > upper else "inconclusive"
            else:
                row["models"] = {name:"unscored: invalid measurement controls" for name in prediction["models"]}
            interactions.append(row)
    result = dict(prediction_sha256=study.sha(out/"prediction.json"), qualification=qualification,
        correctness_sha256=study.sha(out/"validation/correctness.json"),
        runtime_validation_sha256=study.sha(out/"validation/runtime-validation.json"),
        comparisons=comparisons, interactions=interactions,
        interval_interpretation=prediction["interval"], frozen_bands=prediction["models"])
    if replication:
        result["replication_record_sha256"] = study.sha(out/"replication3.json")
    if (out/score_name).exists():
        assert study.read(out/score_name) == result, "Reanalysis changed; retain original score"
    else:
        study.write(out/score_name, result)
    lines = ["# Prefetch footprint interaction results", "",
             "All ratios use uncaptured GPU command-buffer elapsed time with two dispatches per buffer. Intervals below include contemporaneous null-control guards. Failed gates invalidate comparisons.", "",
             "| Comparison | B/A | Control-expanded interval | Decision |", "|---|---:|---:|---|"]
    for name, item in comparisons.items():
        bounds = item["decision"].get("decision_interval")
        interval = f"{bounds[0]:.6f} - {bounds[1]:.6f}" if bounds else "invalid controls"
        lines.append(f"| {name} | {item['estimate']:.6f} | {interval} | {item['decision']['verdict']} |")
    lines += ["", "I = (candidate/base at full window) / (candidate/base at two-block window).", "",
              "| Cohort | Schedule | I | Sensitivity envelope | Footprint-independent cost | Half footprint excess hidden |", "|---|---|---:|---:|---|---|"]
    for row in interactions:
        interval = row.get("sensitivity_interval")
        bounds = f"{interval[0]:.6f} - {interval[1]:.6f}" if interval else "invalid controls"
        estimate = f"{row['estimate']:.6f}" if row["valid"] else "unscored"
        models = list(row["models"].values())
        lines.append(f"| {row['cohort']} | {row['schedule']} | {estimate} | {bounds} | {models[0]} | {models[1]} |")
    lines += ["", "The frozen bands are 0.985-1.015 for footprint-independent relative cost and 0.946494-0.982304 for hiding half the footprint excess. Model bands are operational tolerances. The interaction envelope divides endpoint bounds from two guarded comparisons; it is not a joint 95% confidence interval.", "",
              "The full/small kernels have matching runtime instruction-execution vectors. An observed interaction still does not uniquely identify load latency, cache traffic or register-limited residency. A failed or non-equivalent diagnostic bridge limits attribution to the older original-kernel results.", "",
              ("The complete third cohort was frozen after the original failed replication, with unchanged limits and model bands. It is a replication of observed cases, not a new held-out prediction. Original scores are retained. No real-model speedup is established." if replication else
               "Both cohorts were frozen before any new kernel execution. Their regime order is reversed; fresh processes remain from one session. No real-model speedup is established."), ""]
    report = "\n".join(lines)
    if (out/report_name).exists():
        assert (out/report_name).read_text() == report
    else:
        (out/report_name).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
