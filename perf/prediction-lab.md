# A bounded prediction study for the M4 Pro

Branch `exp/m4-prediction-lab`, from prod `22ca4a4db`. The first question is whether caching the weight stream changes the penalty in amortized time per matmul from requesting more threadgroup memory. This is a test of predictions about one operating point. It does not assume that instruction count, profiler issue weights, or allocation size identifies the limiting hardware unit.

The first isolated pilot is complete: see [prediction-pilot-oct27.md](prediction-pilot-oct27.md). Its predictions preceded its held-out measurement. The checked-in protocol now acknowledges that result as prior evidence; another run of the same four arms is replication. Choose a genuinely unobserved intervention or shape and revise the protocol before claiming another new prediction.

## Operating point and prior evidence

- Apple M4 Pro, `kernel_mul_mm_skinny_q4_0_soa_f32`, stored `q4_0_soa`, f32 activations, `GGML_MM_SKINNY_BSPLIT=2`, no register padding.
- The exact test dimensions are `m=17408,n=8,k=5120`: FFN gate/up, weights `[5120,17408]`, activations `[5120,8]`, output `[17408,8]`. Some older notes name the transposed projection incorrectly; the command dimensions define this study.
- One process per observation. The existing `test-backend-ops perf` schedule, including any overlapping repetitions, is part of the operating point. Its thousands of internal iterations are not independent experimental replicates.
- The metric is host-clock elapsed time around synchronous graph execution, divided by the number of matmul repetitions. This shape repeats 71 matmuls per graph and executes graphs for at least one second after warmup. Encoding, submission, execution, and synchronization are included as they occur in the timed calls; initial allocation and initialization are excluded. This does not directly measure memory-access latency or the GPU duration of one isolated dispatch. Earlier pilot wording used "latency" loosely; the archived protocol and report are preserved as recorded.
- `issue-probes.md` supplies prior evidence: the single-factor cache probe and memory-padding ladder have already been observed. Repeating those arms is calibration, never a new successful prediction.
- The cached-plus-padded combination is the holdout. Do not time or capture it before freezing predictions, including a discarded warmup.

| Arm | Probe | Extra threadgroup memory | Output |
|---|---:|---:|---|
| base | 0 | 0 | Correct |
| cached | 2 | 0 | Incorrect; synthetic diagnostic |
| padded | 0 | 8192 B | Correct |
| joint | 2 | 8192 B | Incorrect; held-out diagnostic |

The cached probe changes addresses and values and may change generated code; it is not a measurement of DRAM traffic. Padding changes the host allocation request from 5120 to 13312 bytes without changing the pipeline or dispatch dimensions. Actual residency remains an inference. Increased sensitivity to padding does not establish the benefit from decreasing the baseline allocation.

## Competing predictions

For each calibration block, let `c = cached/base` and `p = padded/base`. The runner freezes these predictions for `j = joint/base`:

| Model | Prediction | Meaning of failure |
|---|---|---|
| Additive effects | `j = c + p - 1` | Summing the separately measured absolute effects does not predict this combination. |
| Proportional effects | `j = c * p` | Multiplying the separately measured relative effects does not predict this combination. |
| Cache relieves padding | `c <= j <= c + 0.5*(p - 1)` | Caching does not remove at least half the added-memory penalty under this probe. |

These are empirical response models with different predictions, not mutually exclusive hardware theories. The third is a deliberately strong interaction hypothesis. Success would motivate tests of dependencies, caching, and residency; it would not prove which mechanism caused the interaction.

The acceptance band is the envelope over four calibration blocks, expanded by a prespecified 0.03 in the time-per-matmul ratio. This is an operational tolerance, not a 95% confidence interval. The holdout reports its block range and median. A model is compatible when the whole observed range is inside its band, rejected when the ranges are disjoint, and inconclusive otherwise. Overlapping bands may leave multiple models compatible. Preserve all three verdicts.

Within-block control drift above 3%, control spread above 6%, or a calibration-to-holdout control shift above 5% invalidates the comparison. These limits live in `prediction-study.json` and are frozen before the first measurement. Changing limits requires a new study whose provenance acknowledges the previous observations.

## Run it

Build in this worktree:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF
cmake --build build --target test-backend-ops llama-server -j 8
python3 perf/test-prediction-lab.py
```

Use a fresh results directory. Every command below accepts its absolute path as the final positional argument; no shell environment setup is needed. GPU commands require normal Metal device access (the filesystem sandbox may hide it).

```sh
python3 perf/prediction-lab.py init ../kvquant-experiments/results/prediction-m4-v1
python3 perf/prediction-lab.py calibrate ../kvquant-experiments/results/prediction-m4-v1
python3 perf/prediction-lab.py freeze ../kvquant-experiments/results/prediction-m4-v1
python3 perf/prediction-lab.py holdout ../kvquant-experiments/results/prediction-m4-v1
python3 perf/prediction-lab.py report ../kvquant-experiments/results/prediction-m4-v1
```

Initialization records the source revision, dirty state, compiler/OS, runner and protocol hashes, and hashes of the binaries, dynamic libraries, metallibs, and graph harness. All experiment-related environment prefixes are cleared before each child process; only the recorded flags are reapplied. Do not rebuild or edit the runner during a study.

Each new run also saves `runner.py`, the exact runner source. Use that archived runner to read a completed study after the development copy changes. Completed studies remain immutable; code corrections start a new study instead of modifying their provenance.

Calibration checks base and padded correctness on the existing compact `m=256,n=8,k=512` test, requiring exactly `1/1` and the expected pipeline. It then discards one warmup for each calibration arm and runs four alternating `base,cached,padded,base` / `base,padded,cached,base` blocks. The held-out stage discards its own warmups only after the prediction file is sealed and runs four `base,joint,joint,base` blocks. Every timing must have exactly one matching pipeline and one timing row.

Raw logs, commands, and individual results are written before aggregate completion. A failed stage is retained and cannot be silently overwritten or resumed with favorable samples. An interrupted study has no complete result. The local hashes prevent accidental edits; they are not an independently timestamped preregistration service.

The runner checks for existing llama benchmarks, servers, or GPU replays and refuses to run alongside them. It owns a lock and an activity assertion, times out child process groups, and never kills an unrelated process. Ordinary desktop activity is not controlled; the repeated controls remain necessary.

## Inspect generated code before making a mechanism claim

Route proof is automatic. It establishes the selected pipeline, not equality of its machine instructions. Use the existing profiling workflow on the **base and cached** calibration arms, in separate captured runs. Set the same flags and exact filter as their saved `.command.json`; additionally set `MTL_CAPTURE_ENABLED=1 GGML_METAL_CAPTURE_COMPUTE=2`. Read the trace path from the log, then:

```sh
python3 perf/metal-profile-headless.py /path/to/the.gputrace /path/to/replay
python3 perf/gpuprofiler-stats.py --all /path/to/replay/streamData
/Users/troff/play/.venv-convert/bin/python3 perf/shaderprof-table.py /path/to/replay/raw --json /path/to/instructions.json
```

Match the full kernel name, normalize executed counts by the correct op-instance count, and record registers, spills, instruction counts, load widths, barriers, and changed dependency chains. Reject a simple cache-only mechanism claim if the probe changes these materially. Keep captured wall times out of the timing dataset. Preserve the initial observations even if the intervention was confounded.

The opcode classifier reviewed on October 27 has an unconstrained spill category and overstated pinning confidence. This study does not use its labels or weighted issue totals as hardware utilization measurements. Prefer compiler-reported spills and inspect the actual memory operands until that classifier is corrected in a separate change.

## Transfer to the llama.cpp graph

The output-preserving `padded` arm tests a separate prediction: does its amortized microbenchmark time ratio transfer to the real concurrency group containing the same FFN gate/up shape? That ratio and its acceptance band are frozen alongside the joint-arm predictions. This is a transfer of sensitivity to a slowdown, not a forecast of an available speedup.

```sh
python3 perf/prediction-lab.py graph-plan ../kvquant-experiments/results/prediction-m4-v1
python3 perf/prediction-lab.py graph ../kvquant-experiments/results/prediction-m4-v1
```

The graph phase reuses `run-w8-decomp.sh` and the checked-in pick: q4, Turbo4 cache, fixed draft depth 7, 300 tokens, the standard chat-rendered prompt, and fresh servers in `base,padded,padded,base` order. Each arm has an uncaptured anchor and a concurrent-group profile. These eight server sessions are substantially more expensive than the isolated study.

The runner requires the expected pipeline, identical output across profiling modes and arms, full token counts, matching group membership and call counts, matching draft counts, no untimed groups, and stable controls. It scores the matching group's wall-time ratio. Unprofiled tokens/second is retained separately; profile timings cannot establish end-to-end throughput. The padding flag affects all skinny dispatches, including neighboring kernels and the drafter, so this phase tests transfer under a global perturbation and cannot attribute all wall-time change to one target dispatch. Wrong-output cached arms are prohibited here because they can change acceptance, graph topology, and numerical behavior.

Model paths, prompt framing, and runtime flags come from the pinned `pick.sh`; generated prompts and logs go under the study's own directory. Ensure the model files and benchmark prompt are unchanged during this phase.

## After the first holdout

Record the frozen prediction, observed range, verdict, and competing explanations still alive. Do not replace a rejected prediction with a retrospective explanation labeled as a prediction. If the models overlap, the next experiment should separate them. If all fail, widen the hypothesis set rather than the old acceptance bands.

Only after an intervention has predictive support should it motivate a useful kernel variant, such as less staging memory or altered prefetch distance. That variant needs its own correctness gate, generated-code inspection, balanced uncaptured timing, and graph validation. A response to extra memory is insufficient evidence that removing the same amount will recover the inverse cost. A successful local model also needs a new, explicitly held-out shape before claiming generality.
