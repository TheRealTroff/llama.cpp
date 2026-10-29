# Prefetch footprint results, October 29, 2026

Earlier single-slice prefetch has a reproducible footprint-dependent effect: its roughly 3.3% penalty with a tiny repeated weight window shrinks to 0.6-0.9% with full weights. That is consistent with a memory benefit being offset by execution/state cost. It does not identify raw load latency, and it still produces no useful speedup. Two-slice prefetch shows no corresponding evidence of a benefit and rejects the frozen model that hides half the footprint excess in all three cohorts.

The numerical forecasts remain incomplete. For earlier prefetch, the intervals do not distinguish the frozen footprint-independent-cost tolerance band from the half-excess-hidden band. The original failed qualification and failed replication case are retained and unscored. No production kernel is changed or promoted.

## Operating point and checks

This study uses the existing `exp/m4-skinny-pingpong` worktree, based on prod `22ca4a4db2a9493c4af95caf1a5fb24cd64aa5c8`. The target is width-8 q4_0 SoA FFN gate/up, M=17408, K=5120, N=8, two simdgroups, 5120 bytes of threadgroup memory. Function constants and the qualified two-dispatch command-buffer procedure are unchanged. Timings are uncaptured GPU elapsed time in the repeated-dispatch harness, not raw load latency or end-to-end llama.cpp throughput.

The final library includes original kernels plus runtime-window clones of production, earlier single-slice prefetch, and two-slice prefetch. Every native text matches its previously inspected counterpart. Each window clone uses the same compiled pipeline for full weights and a repeated two-block window.

All 18 numerical cases passed: each of three window kernels was checked at (M,K) = (32,64), (64,128), (32,192), (256,512), (32,5120), and (5120,17408), with full/small windows and both output buffers. Timed target shapes also passed the harness's exact preflight and packet-final-writer oracle. This does not validate every intermediate dispatch or arbitrary floating-point inputs.

Four separate captures checked full and small windows for both prefetch schedules against the baseline. Runtime instruction boundaries, body counts, registers and spills match the offline inspection. The three kernels use 54/55/59 temporary registers and 376/386/406 body instructions respectively, with zero per-thread and 32 thread-invariant spilled bytes. Each has 16 MMA sites executed 160 times at the capture shape: two simdgroups times 80 K steps. Full/small execution vectors match exactly for each schedule. Runtime native bytes were not directly extracted; issued counts are not completed memory transactions.

## Measurement gates and retained failures

The first 56-process qualification failed several null/order/buffer checks. The one backup frozen in advance passed every gate. All three full-window original-to-diagnostic comparisons passed controls and the predefined 2% equivalence criterion:

| Diagnostic/original | Ratio | Control-expanded interval |
|---|---:|---:|
| Baseline | 1.000620 | 0.992135 - 1.009177 |
| Two-slice prefetch | 0.996470 | 0.991088 - 1.001880 |
| Earlier prefetch | 1.000286 | 0.990511 - 1.010156 |

Both initial interaction cohorts were frozen before any new kernel GPU execution, including correctness/capture. The second cohort reversed the order of the four schedule/window comparisons. Its final earlier-prefetch/full-window case failed both null controls and order/buffer checks; its raw ratio is not evidence of a speedup or benefit.

After preserving the original scores, one complete additional four-comparison cohort was frozen with new seeds/order and unchanged limits and model bands. This was explicitly the final cohort regardless of its results. All its controls passed. It is a replication of observed cases, not a new held-out prediction. There were 472 fresh benchmark processes in total, plus 18 numerical-check processes, four captures and four replays. No measured outliers were discarded.

## Schedule effects

Ratios are candidate/baseline using diagnostic kernels in the same address regime. The third cohort's two-slice/small-window speed decision is inconclusive because its lower endpoint narrowly crosses the 2% practical threshold; its controls still pass and its interaction is valid.

| Cohort | Schedule | Full-window ratio and interval | Small-window ratio and interval |
|---|---|---:|---:|
| 1 | Earlier | 1.008642 [0.999010, 1.018367] | 1.033186 [1.027362, 1.039042] |
| 2 | Earlier | Invalid controls | 1.032164 [1.025610, 1.038759] |
| 3 | Earlier | 1.006147 [0.998616, 1.013736] | 1.032679 [1.026993, 1.038397] |
| 1 | Two-slice | 1.039288 [1.028975, 1.049704] | 1.027786 [1.021313, 1.034300] |
| 2 | Two-slice | 1.038208 [1.032155, 1.044296] | 1.029872 [1.021722, 1.038087] |
| 3 | Two-slice | 1.036837 [1.025429, 1.048372] | 1.027643 [1.019502, 1.035848] |

Earlier prefetch is equivalent within 2% at full weights in both valid cohorts and slower at the small window. Two-slice prefetch remains slower at full weights. Neither warrants a real-model promotion test.

## Frozen model scores

The interaction is `I = (candidate/base at full window) / (candidate/base at small window)`. Footprint-independent relative cost predicts 0.985-1.015. Hiding half the baseline footprint excess predicts 0.946494-0.982304, carried forward from the previous calibration. The latter now permits an unknown multiplicative execution/state cost that is assumed independent of window and cancels in I. Both models are empirical hypotheses; neither uniquely specifies a hardware mechanism.

The interaction sensitivity envelope is `[full.lower/small.upper, full.upper/small.lower]`, using the control-expanded intervals from each comparison. It is not a joint 95% confidence interval. A wholly contained envelope is compatible, a disjoint envelope rejected, and partial overlap inconclusive. Failed controls prevent scoring.

| Cohort | Schedule | I | Sensitivity envelope | Independent relative cost | Half excess hidden |
|---|---|---:|---:|---|---|
| 1 | Earlier | 0.976244 | 0.961472 - 0.991244 | Inconclusive | Inconclusive |
| 2 | Earlier | Unscored | Invalid controls | Unscored | Unscored |
| 3 | Earlier | 0.974308 | 0.961690 - 0.987092 | Inconclusive | Inconclusive |
| 1 | Two-slice | 1.011191 | 0.994851 - 1.027799 | Inconclusive | Rejected |
| 2 | Two-slice | 1.008094 | 0.994285 - 1.022095 | Inconclusive | Rejected |
| 3 | Two-slice | 1.008947 | 0.989941 - 1.028317 | Inconclusive | Rejected |

Both valid earlier-prefetch envelopes lie below exactly 1, supporting a directional footprint benefit under the guard assumptions. Their overlap with the operational model bands prevents a stronger quantitative forecast verdict. The roughly 2.4-2.6% reduction in relative penalty is not a direct measurement of hidden load latency. Other footprint-dependent resource effects remain possible.

## Next attempt

Earlier single-slice prefetch is the better mechanism to pursue. Its added copies/live state impose a measurable small-window cost, while its full-window behavior supports a compensating footprint benefit. The next optimization should reduce that cost while retaining the verified earlier load placement. The explicit alternating-bank forms already inspected offline remove the copies but expand register state or address/loop work; they do not yet provide that combination.

Keep both footprint regimes and the original kernel in the next forecast. Do not reuse a static instruction-count coefficient as a cost law, equate the tiny window with zero memory latency, or add the observed percentages as independent hardware costs. The two-slice path is deprioritized. Contemporary controls remain necessary even after a session qualification passes.

## Evidence and reproduction

All frozen plans, source/binary hashes, raw observations, receipts, failed studies, captures/profiles, original scores and the final replication are under `/Users/troff/play/kvquant-experiments/results/m4-prefetch-window-study-oct29/`. `prediction.json` and `sealed.json` retain the original forecasts. `replication3.json` records the later complete replication and its stopping rule. `score.json` and `score-replication3.json` remain separate.

Build with `perf/build-prefetch-window.py`; freeze with `perf/freeze-prefetch-window.py`; validate/capture with `perf/validate-prefetch-window.py`; verify runtime structure with `perf/audit-prefetch-window-runtime.py`; run with `perf/run-prefetch-window.py`. `perf/replicate-prefetch-window.py` creates the single follow-up. These creation/run commands intentionally refuse existing output.

`python3 perf/analyze-prefetch-window.py` recomputes the original score; add `--replication3` for the follow-up. Both revalidate the underlying cohorts and refuse changed scores. The original analysis recomputed identically after adding follow-up support. Seven offline harness tests passed. The measurement host and core timing protocol were unchanged.
