# Paired M4 Pro measurement harness

This harness measures GPU command-buffer elapsed time for queued, warm work. It is intended to reject unreliable kernel comparisons before they become performance claims. It does not measure raw load latency or end-to-end llama.cpp throughput.

The experiment lives on `exp/m4-measurement-harness`, based on prod `22ca4a4db2a9493c4af95caf1a5fb24cd64aa5c8`. Production sources are unchanged. `build-metal-measurement.py` appends a runtime address-window diagnostic and an arithmetic control to the production Metal source.

## Measurement contract

- One fresh process prepares one comparison at one shape. Pipeline creation, tensor construction, and both matrix CPU references finish before warmup. Arithmetic endpoints use an exact closed-form CPU check after packets.
- Both arms are checked against exact CPU results in both output buffers before warmup. Outputs are poisoned before each check. The final writer is checked after every warmup and measurement packet. This does not validate every intermediate dispatch.
- A and B use the same output buffer within a packet. The buffer changes between packets according to a balanced random assignment. Separate outputs permitted overlapping command-buffer intervals in the initial smoke tests.
- Matched A/B work warms the GPU for at least 250 ms of GPU time. This is a fixed preparation rule, not proof of a fixed clock or temperature.
- Each of eight packets contains 32 adjacent pairs. Four pairs are a predetermined conditioning prefix; the remaining 28 have exactly 14 AB and 14 BA orders, shuffled before execution. All observations, including conditioning, are saved.
- All 64 command buffers are encoded before submission. There is no CPU reference construction, readback, validation, or output logging between their submissions. CPU validation happens after the packet completes.
- The qualified v2 measurement unit uses two dispatches per command buffer. The large positive control compares two with four. Durations cover the whole buffer and are not silently divided by dispatch count.
- Eight fresh processes per condition are the uncertainty units. Their order is randomized in eight waves, each containing every condition once. Dispatches within a process are not independent replicates.
- A process estimate is total measured B duration divided by total measured A duration. No outlier removal or median substitution is performed. The reported estimate is the geometric mean of eight process ratios, with a two-sided 95% Student t interval on their logarithms (7 degrees of freedom).

This is a shared-output, repeated-dispatch operating regime. A result is conditional on that regime. Order effects, cross-kernel state changes, and absolute timings can differ in an actual llama.cpp graph.

## Qualification

The acceptance limits are frozen before measurements:

| Control | Required 95% interval |
|---|---|
| Identical A/B arms | Entirely inside 0.99 to 1.01 |
| 40000 versus 40800 dependent arithmetic iterations | Entirely inside 1.015 to 1.025 |
| Two versus four identical matrix dispatches | Entirely inside 1.9 to 2.1 |
| AB/BA ratio contrast | Entirely inside 0.98 to 1.02 |
| Output-buffer ratio contrast | Entirely inside 0.98 to 1.02 |

The matrix controls use M=17408, K=5120, N=8, width-8 q4_0 SoA kernels. Address windows and extra threadgroup memory are: full/0, full/16384, 2/0, and 64/16384. V2 also includes the unchanged production kernel as an identical-arm control.

The arithmetic native loop retains its dependency recurrence, uses three temporary registers, and spills zero bytes. A separate captured 17/21-iteration run reports exactly 38 executions of the recurrence and two stores. Ordinary and debug native bytes match. The production and address-window native text matches the previously inspected binaries byte for byte. See `build-measurement/code-validation.json`, `measurement_alu.mir`, `alu-joined.json`, and `alu-stats.txt`. This is structural/runtime agreement; runtime native bytes were not directly extracted and compared.

The one-dispatch v1 qualification and confirmation both failed an order diagnostic. Their aggregate identical-arm estimates and positive controls passed, but that did not override the failed gates. The short matrix cases show an approximately 2.6 us odd/even command-position difference. V2 amortizes this over two dispatches; it does not widen the limits. Historical results remain unchanged.

## Running

Build and exercise the offline integrity/statistics checks:

```sh
python3 perf/build-metal-measurement.py > build-measurement-build.log 2>&1
python3 perf/test-metal-measurement.py
```

Archive native inspection evidence in `build-measurement` before freezing a study. GPU runs and Apple native inspection tools need access to the Metal device and local helper processes.

Freeze two separate cohorts before running either:

```sh
python3 perf/metal-measurement.py freeze /absolute/path/qualification --seed 1001
python3 perf/metal-measurement.py freeze /absolute/path/confirmation --seed 1002
python3 perf/metal-measurement.py run /absolute/path/qualification
python3 perf/metal-measurement.py run /absolute/path/confirmation
```

Every study archives its plans, runner, host binary, metallib, generated shader, source, code-inspection summary, and SHA-256 manifest. The runner takes an exclusive advisory lock, checks for known benchmark/server processes, records OS/power/process observations, clears Metal/ggml/loader overrides, and runs serially with idle sleep inhibited. Other desktop GPU activity is neither excluded nor inferred absent. The lock only coordinates cooperating harnesses.

The analyzer rejects missing results, incomplete numerical checks, changed artifacts, incorrect assignments, nonfinite/inconsistent timestamps, timestamp overlaps beyond 1 ns of rounding tolerance, captured runs, and incomplete warmup. A failed or interrupted study is retained and cannot be resumed by selectively rerunning jobs. Freeze a new directory for a new cohort.

For a new comparison, supply a JSON file with `m`, `k`, and two `arms`. For example:

```json
{
  "m": 17408,
  "k": 5120,
  "arms": [
    {"kernel": "kernel_mul_mm_skinny_q4_0_soa_f32", "dispatches": 2},
    {"kernel": "candidate_function", "abi": "skinny", "dispatches": 2}
  ]
}
```

The candidate function must exist in the built metallib and preserve the declared ABI and exact mathematical output. Supported ABIs are `skinny` (production arguments), `window` (additional buffer-4 mask), and `arithmetic` (control recurrence). Specialization is fixed at FC702-705=1, FC708=2, FC713-714=0. This is deliberately scoped to these kernels; it is not a generic Metal benchmark framework.

```sh
python3 perf/metal-measurement.py freeze /absolute/path/comparison --seed 1003 --pair pair.json
python3 perf/metal-measurement.py run /absolute/path/comparison
```

Comparison mode includes contemporaneous A/A and B/B controls, each with eight processes. Failed controls or diagnostics invalidate a speed verdict. Before applying the 2% decision limits, the comparison interval is expanded in log space by the largest absolute endpoint of either null-control interval. This prevents a small observed null bias being ignored just because its control passed. The expansion is a sensitivity guard under an explicit bias-transfer assumption, not a joint 95% confidence interval. Uncertainty that crosses the decision limits gives an inconclusive result. Native inspection of a new candidate and real-model route/performance checks remain separate requirements before promotion.

Native inspection evidence must identify the metallib and generated-source SHA-256 values, and contain an entry for every measured kernel. The runner refuses evidence for a different build or a missing kernel. This is an inspection record, not automatic verification that a newly added kernel has the intended dependency graph. Execution also checks that the running script matches the archived script; after changing the runner, use the archived copy to execute an already frozen study. `analyze` rechecks all archived observations and refuses to change an existing analysis if recomputation differs.

## Results from October 28

Both frozen v2 cohorts passed all seven conditions and all order/output-buffer diagnostics: 112 fresh processes and 57344 recorded command-buffer intervals, with no overlapping intervals. Every process performed the numerical preflight and packet checks. The union of the ten matrix null-control intervals was 0.998317 to 1.003344; a small systematic offset remains in some conditions, which is why comparison decisions include a control-bias guard.

| Control | Qualification ratio (95% CI) | Confirmation ratio (95% CI) |
|---|---|---|
| +2% arithmetic work | 1.020002 (1.019916 to 1.020087) | 1.019960 (1.019823 to 1.020096) |
| Twice the matrix work | 1.992215 (1.991614 to 1.992817) | 1.993632 (1.992923 to 1.994341) |

The separate comparison-workflow validation used another 24 processes and +5% arithmetic work. It returned `slower`: ratio 1.049683, ordinary 95% CI 1.049492 to 1.049874, control-expanded decision interval 1.049144 to 1.050222. The +2% and +5% values are changes in loop work, not assumptions that elapsed time must scale exactly; fixed overhead accounts for some deviation.

Seven offline tests cover known effects under common drift, preservation of outliers, incomplete/invalid observations, timestamp overlap, process-level uncertainty, frozen artifact changes, and control-aware decisions. A GPU negative test deliberately mismatched the matrix kernel and reference; it failed the exact numerical check before emitting any measurements.

Evidence is under `/Users/troff/play/kvquant-experiments/results/`:

- `m4-harness-qualification-oct28` and `m4-harness-confirmation-oct28`: preserved failed one-dispatch studies.
- `m4-harness-v2-qualification-oct28` and `m4-harness-v2-confirmation-oct28`: passing two-dispatch studies, each with a report, full observations, frozen artifacts, and environment records.
- `m4-harness-comparison-validation-oct28`: passing comparison-workflow study, negative numerical test, and `measurement-validation.json` binding the successful cohorts to the host/metallib hashes.

The confirmation is a separately randomized cohort in the same session. A different-day replication remains useful; none is claimed here.

## Limits

Qualification supports these workloads, binary hashes, machine, scheduling method, and session. It is not a universal guarantee of 1% accuracy. Fresh processes may share slowly varying machine state; the t intervals assume sufficiently independent process effects and do not establish coverage under every interference pattern. Intervals are per condition, not simultaneous familywise intervals. Repeat on another session before promoting a kernel. AC power and absent recorded thermal warnings do not establish constant frequency or temperature.

Earlier footprint-model results remain provisional. A validated replacement harness does not retroactively validate their measurements.
