#!/usr/bin/env python3
"""Score the sealed prefetch forecasts without refitting or changing bands."""
import hashlib
import argparse
import json
from pathlib import Path

root = Path("/Users/troff/play/kvquant-experiments/results")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--early", action="store_true")
args = parser.parse_args()
prediction_dir = root / ("m4-prefetch-early-prediction-oct29" if args.early else "m4-prefetch-prediction-oct29")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(prediction_dir/"prediction.json") == (prediction_dir/"prediction.sha256").read_text().strip()
prediction = read(prediction_dir/"prediction.json")
runtime = read(prediction_dir/"runtime-validation.json")
assert runtime["passed"] and runtime["metallib_sha256"] == prediction["metallib_sha256"]
if args.early:
    assert sha(root/"m4-prefetch-prediction-oct29/score.json") == prediction["prior_score_sha256"]
else:
    for path, digest in read(prediction_dir/"calibration-analysis-sha256.json").items():
        assert sha(Path(path)) == digest

results = []
cohorts = ("m4-prefetch-early-candidate-oct29", "m4-prefetch-early-replication-oct29") if args.early else ("m4-prefetch-candidate-oct29", "m4-prefetch-candidate-replication-oct29")
for name in cohorts:
    folder = root/name
    analysis = read(folder/"analysis.json")
    manifest = read(folder/"manifest.json")
    assert analysis["manifest_sha256"] == sha(folder/"manifest.json")
    assert manifest["artifacts/experiment.metallib"] == prediction["metallib_sha256"]
    assert manifest["artifacts/metal-measurement"] == prediction["host_sha256"]
    assert prediction["frozen"] < read(folder/"started.json")["time"]
    comparison = next(c for c in analysis["conditions"] if c["name"] == "comparison")
    interval = analysis["decision"].get("decision_interval")
    scores = {}
    for model, p in prediction["models"].items():
        if not analysis["passed"]:
            scores[model] = "unscored: invalid controls or diagnostics"
            continue
        lo, hi = interval
        pl, ph = p["band"]
        scores[model] = "compatible" if pl <= lo and hi <= ph else "rejected" if hi < pl or lo > ph else "inconclusive"
    results.append(dict(cohort=name, analysis_sha256=sha(folder/"analysis.json"), valid=analysis["passed"],
                        estimate=comparison["estimate"], decision=analysis["decision"], predictions=scores,
                        base_mean_us=[p["a_mean_us"] for p in comparison["processes"]],
                        candidate_mean_us=[p["b_mean_us"] for p in comparison["processes"]]))

result = dict(prediction_sha256=sha(prediction_dir/"prediction.json"), models=prediction["models"],
              runtime_validation_sha256=sha(prediction_dir/"runtime-validation.json"), cohorts=results,
              promote=all(r["valid"] and r["decision"]["verdict"] == "faster" for r in results),
              scope="Warm shared-output two-dispatch command buffers, M17408 K5120 N8. Real-graph transfer is a separate requirement.")
with (prediction_dir/"score.json").open("x") as out:
    json.dump(result, out, indent=2)
    out.write("\n")
models = list(prediction["models"])
lines = ["# Frozen prefetch prediction test", "", "Ratios are candidate/base GPU command-buffer elapsed time.", "",
         f"| Cohort | Estimate | Control-expanded interval | Speed decision | {models[0]} | {models[1]} |",
         "|---|---:|---|---|---|---|"]
for r in results:
    interval = r["decision"].get("decision_interval")
    ci = "invalid controls" if interval is None else f"{interval[0]:.6f} - {interval[1]:.6f}"
    lines.append(f"| {r['cohort']} | {r['estimate']['estimate']:.6f} | {ci} | {r['decision']['verdict']} | {r['predictions'][models[0]]} | {r['predictions'][models[1]]} |")
lines += ["", "Bands were frozen before the first candidate GPU execution. The model tolerance and control-expanded decision intervals are not joint 95% predictive intervals.", "", result["scope"], ""]
(prediction_dir/"report.md").write_text("\n".join(lines))
print("\n".join(lines))
