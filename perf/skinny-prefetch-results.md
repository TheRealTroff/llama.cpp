# Skinny prefetch prediction results, October 29, 2026

Neither tested prefetch change improves the target kernel. Keep the production implementation. The two-slice variant is about 3.8% slower; earlier single-slice prefetch is about 0.4-0.5% slower and equivalent within the prespecified 2% practical margin. Both variants pass numerical checks and both fresh-process cohorts pass their measurement controls. No real-model speedup is claimed or inferred from these results.

Worktree: `/Users/troff/play/llama.cpp-skinny-prefetch`, branch `exp/m4-skinny-prefetch`, from prod `22ca4a4db`. Target: width-8 q4_0 SoA FFN gate/up, M=17408, K=5120, N=8, B split=2. The production source remains the control; candidates are generated copies appended to a standalone metallib.

## Calibration and its failures

The unchanged qualified harness was requalified in this session: all seven conditions passed. The first five-comparison footprint/padding cohort then failed controls or diagnostics in four comparisons. Early observations included intermittent roughly doubled durations. The cause was not identified; absence of recorded thermal warnings does not establish a constant machine state. Those failed data are retained and were not used to set the candidate's numerical forecast.

One complete reverse-order replication, with new frozen seeds and unchanged limits, passed all five comparisons:

| Paired comparison | Ratio estimate | Control-expanded interval |
|---|---:|---:|
| Full weights / two-block window, unpadded | 1.07668 | 1.06997 - 1.08344 |
| +8 KiB / unpadded, two-block window | 1.13378 | 1.13247 - 1.13508 |
| +16 KiB / unpadded, two-block window | 1.69734 | 1.69312 - 1.70158 |
| +8 KiB / unpadded, full weights | 1.36694 | 1.33683 - 1.39771 |
| +16 KiB / unpadded, full weights | 2.11312 | 2.03102 - 2.19855 |

This supports a footprint/padding interaction under this procedure. It does not identify cache levels, memory transactions, register-limited residency, or the gain obtainable by removing baseline allocation. The old October 28 footprint scores remain provisional; these are new controlled observations.

## What survived compilation

| Variant | Runtime temporary registers | Body instructions | Issued hot-loop instructions per K step | Per-thread spill bytes |
|---|---:|---:|---:|---:|
| Production | 54 | 373 | 228 | 0 |
| Two-slice prefetch | 59 | 401 | 244 | 0 |
| Earlier single-slice prefetch | 55 | 383 | 237 | 0 |

All three report 32 thread-invariant spilled bytes; neither candidate adds spill bytes. Threadgroup allocation remains 5120 bytes. The instruction totals are counts, not cycle costs.

The two-slice version retains a second raw scale/pack bank across iterations. In its final machine IR, the loop load enters r9-r12, moves to r0-r3 at the back edge, then to r5-r8 at the next back edge before dequantization. The scale follows the corresponding half-register chain. Extra state and moves are present; the intervention was not optimized away.

The earlier-prefetch source moves the next slice's fetch before the current slice's first staging barrier. The compiler places it before dequantization/activation loading in the native loop, preserving the current packed values until they are consumed. It adds register copies: source movement alone did not give a free schedule change.

A two-iteration unroll hint was also compiled for both the earlier-prefetch form and a matched production control. Each generated exactly the same native text as its non-hinted counterpart. These duplicate binaries were not timed.

Ordinary and debug offline native text agree for the candidates. Production/control native text remains byte-identical after adding them. Captured runtime instruction boundaries, static totals, register/spill reports and main-loop counts agree with the inspected code. Each of 16 MMA sites executes 160 times for the validation shape: two simdgroups, 80 K steps each. Prefetch issue attribution includes masked tail iterations; it must not be interpreted as completed memory transactions. Runtime native bytes were not directly extracted.

Each candidate passed the exact CPU oracle at (M,K) = (32,64), (64,128), (32,192), (256,512), (32,5120), and (5120,17408), including both output buffers. The timed target shape also passed the harness's preflight and per-packet final-writer checks. This does not claim validation of every intermediate dispatch or all possible floating-point inputs.

## Frozen predictions and results

The original model rules were recorded before calibration. Numerical bands and binary hashes were sealed before the first candidate GPU execution, including correctness runs, warmup and capture. Each candidate had two complete timing cohorts frozen before either was run, each containing eight fresh-process A/A, B/B and A/B repetitions. Observations within one process were not treated as independent replicates.

For two-slice prefetch, the exposed-delay model predicted `0.5 + 0.5/c`, where `c` is the calibrated full/small-footprint ratio. This assumes half of the footprint excess can be hidden with no material resource penalty. Its center was 0.96439 and its frozen band 0.94649-0.98230. An unchanged-throughput alternative used 0.985-1.015.

| Candidate cohort | Candidate/base estimate | Control-expanded interval | Prediction score |
|---|---:|---:|---|
| Two-slice, first | 1.03755 | 1.03197 - 1.04316 | Both models rejected |
| Two-slice, replication | 1.03860 | 1.03468 - 1.04254 | Both models rejected |

The follow-up retained the delay-recovery hypothesis for earlier prefetch, which costs one additional register instead of five. It also tested a new local overhead model: scale the measured two-slice regression by 9/16, the ratio of added hot-loop instructions. That model predicted 1.02142 with band 1.00798-1.03428. This coefficient is calibrated from one intervention; it is not an instruction issue-time measurement and does not distinguish register pressure from copies or scheduling.

| Earlier-prefetch cohort | Candidate/base estimate | Control-expanded interval | Prediction score |
|---|---:|---:|---|
| First | 1.00548 | 1.00126 - 1.00973 | Delay rejected; overhead inconclusive |
| Replication | 1.00415 | 1.00051 - 1.00781 | Delay rejected; overhead rejected |

The second overhead rejection is narrow: its upper observed endpoint is about 0.00017 below the frozen band. Preserve that score, but do not portray it as a broadly decisive rejection of instruction overhead as a mechanism. The clear result is that the fitted 2.1% loss overpredicts the observed 0.4-0.5% loss. Neither a static count nor a register count alone supplies a validated cost law here.

The scoring rule is unchanged: a valid decision interval wholly inside a frozen band is compatible, disjoint is rejected, and partial overlap is inconclusive. The model tolerances and control-expanded intervals are not joint 95% predictive intervals. Both earlier-prefetch runs meet the harness's equivalence-within-2% criterion; neither is a useful optimization to send to real-model promotion tests.

## What this changes in the model

The footprint penalty cannot currently be treated as recoverable load latency. The two-slice experiment includes a substantial execution/state cost, and moving a single-slice fetch earlier also changes register allocation and copies. Their differing results are consistent with several combinations of benefit and cost. They do not identify occupancy as the cause.

The next discriminating measurement is to run these same schedule variants at a tiny address window, checking the compiled diagnostic intervention again. Comparing their overhead in that regime with the full-footprint effects can test whether load hiding helps but is cancelled by execution/state costs. It would still require contemporaneous null controls and a frozen prediction. The unroll hint is already known to be a native no-op; timing it again would add no new intervention.

## Artifacts and reproduction

All evidence is under `/Users/troff/play/kvquant-experiments/results/`:

- `m4-prefetch-qualification-oct29`: fresh-session harness qualification.
- `m4-prefetch-calibration-oct29`: retained first calibration and frozen model rules.
- `m4-prefetch-calibration-replication-oct29`: complete passing replication, plans, raw records and controls.
- `m4-prefetch-prediction-oct29`: sealed two-slice forecasts, code/correctness validation and scores.
- `m4-prefetch-candidate-oct29` and `m4-prefetch-candidate-replication-oct29`: its timing cohorts.
- `m4-prefetch-early-prediction-oct29`: sealed follow-up forecasts, native identity check, code/correctness validation and scores.
- `m4-prefetch-early-candidate-oct29` and `m4-prefetch-early-replication-oct29`: its timing cohorts.

The archived measurement artifacts include the exact executable, metallib, generated shader, host/runner source, plans, and manifests. Candidate prediction directories also retain native binaries and capture/profile evidence. The total campaign used 392 fresh benchmark processes, plus separate correctness/capture runs. No candidate performance data preceded its prediction freeze.

Build generated variants with `python3 perf/build-skinny-prefetch.py`, optionally `--early` or `--early --unroll2`. The builder starts from the preserved baseline `build-measurement/experiment.metal`. The local copy of `metal-measurement.py` adds `--build` so each study freezes the selected library without rebuilding the qualified host. The archived runner remains the authority for each completed study. `analyze-skinny-prefetch.py` scores the sealed forecasts; `--early` selects the follow-up. It refuses to overwrite an existing score.
