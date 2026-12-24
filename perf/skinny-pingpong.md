# Skinny scheduling: offline preparation, October 29, 2026

This note records the offline preparation before the user released the machine. No GPU kernel, correctness dispatch, capture, replay, or benchmark was run during that preparation. The later [prefetch footprint study](prefetch-window-results.md) now records the GPU checks and measurements. No speedup is claimed.

Worktree: `/Users/troff/play/llama.cpp-skinny-pingpong`, branch `exp/m4-skinny-pingpong`, based on prod `22ca4a4db2a9493c4af95caf1a5fb24cd64aa5c8`. Target remains `kernel_mul_mm_skinny_q4_0_soa_f32`, M=17408, K=5120, N=8, 64 threads, 5120 bytes of threadgroup memory. Function constants, all short-typed: 702-705=1, 708=2, 713-714=0.

## Decision

Do the matched footprint experiment next. The explicit alternating-bank experiment removes pack-bank copies but introduces substantial other compiled costs. Keep it as an inspected candidate, with no commitment to spend GPU time on the whole sweep. First determine whether the previous prefetch schedules provide a footprint-dependent benefit that their execution/state costs conceal.

The source builder, native binaries, final machine IR and boundary joins are retained. `perf/skinny-pingpong-offline.json` binds the evidence to source and metallib hashes. It deliberately reports runtime validation as pending.

## Alternating banks

The previous source unroll hint was a native no-op. This experiment writes two K steps explicitly, loading bank B while consuming A and loading A while consuming B. Both the earlier fetch and original fetch placement have matched two-step versions. This is still one-step lookahead; it does not add a second lookahead slice.

The main loop processes pairs of 64-element slices. Its first refill is unconditional because both steps exist; its second refill checks for a subsequent slice. A separate one-step tail handles odd slice counts. For K=64, the initial A bank feeds only the tail; for K=128, A and B feed one pair without a final refill; for K=192, the pair refills A for the tail. The arithmetic and accumulation order within each output are retained in source. This source inspection is not GPU numerical validation.

| Compiled form | Final MIR register span | Static body instructions | Per-thread spill bytes |
|---|---:|---:|---:|
| Qualified baseline | 54 (previously runtime-verified) | 373 | 0 |
| Two steps, original fetch placement | 91 | 874 | 0 |
| Two steps, earlier fetch | 86 | 873 | 0 |
| Single step, MMA unroll 1 / 2 / 4 | 49 / 50 / 50 | 346 / 363 / 391 | 0 |
| Two steps, original fetch, MMA unroll 1 / 2 / 4 | 59 / 59 / 59 | 738 / 783 / 867 | 0 |
| Two steps, earlier fetch, MMA unroll 1 / 2 / 4 | 64 / 64 / 64 | 738 / 783 / 867 | 0 |

New register values are the highest physical r index in final MIR plus one, not runtime profiler allocation measurements. Body totals include setup, output handling and the paired versions' separate tail. They are not dynamic instruction totals or cycle estimates.

The explicit pair survives compilation. In the original-fetch version, packed weights load into r0-r3 for A and r55-r58 for B; the conditional refill writes A directly back into r0-r3. In the earlier-fetch version, B uses r5-r8 and A still refills r0-r3. Both pair loops retain only three opcode-606 copies for index/pointer bookkeeping, rather than the extra pack-bank copies of the previous earlier-prefetch form.

Removing those copies does not preserve the rest of the schedule. The fully expanded pair keeps many address intermediates live for reuse in its second step. For example, the original-fetch version's r33/r35 address values are used in both expanded MMA sections. The baseline and pair both load 24 matrix operands before the first MMA, so the operand-load count alone does not explain the register increase. The new allocation and live ranges need to be considered together.

Reducing the inner MMA unroll really changes the compiled loop. It trades register span for additional address/loop execution. For the matched single-step controls, the non-tail control-flow path is 376, 340, or 314 instructions per K step at unroll 1, 2, or 4, versus the baseline's previously verified 228. These are offline path sums including 8, 4, or 2 trips through the inner block; new runtime counts remain unverified. None is a cheap way to obtain the desired copy removal while preserving the baseline resource budget. This is a reason to deprioritize them, not evidence that their runtime must be worse.

Ordinary and debug native text match for all 16 MIR-inspected kernels across the two builds. The production and original runtime-window controls remain byte-identical to the qualified baseline in both metallibs. All 19 translated entries across the two builds report zero per-thread spill bytes. Thread-invariant spill and runtime allocation have not been remeasured.

## Matched footprint variants

The builder also takes the exact archived sources of the two previously measured schedules and adds a runtime address mask:

| Kernel | MIR register span | Body instructions | Steady non-tail loop path |
|---|---:|---:|---:|
| `skinny_window` | 54 | 376 | 230 |
| `skinny_prefetch_early_window` | 55 | 386 | 239 |
| `skinny_prefetch2_window` | 59 | 406 | 246 |

Each variant uses one compiled pipeline for both full weights (`window=0`, mask `UINT32_MAX`) and a two-block repeated window (`window=2`, mask 1). The mask changes scale/pack addresses; it does not change the source loop bound, arithmetic, barriers, dispatch or threadgroup allocation. Full/small runtime execution-count agreement remains to be checked for the new variants.

The diagnostic kernels add address-mask work relative to the original kernels. The extra loop-path count is two instructions per K step for all three schedules. Their full-window behavior must be measured and compared with their original counterparts before treating a diagnostic result as an explanation of the old measured regressions. A repeated-address kernel is not a useful replacement for matrix multiplication.

## Next GPU work, after the pause

1. Freeze hypotheses and comparison plans before the first new GPU execution, including correctness and capture. Use the unchanged qualified harness, its exact CPU oracle, two-dispatch command buffers, fresh-process repetitions and contemporaneous null controls. Requalify the measurement session; retain failed studies.
2. Validate both output slots for full and small windows, including K=64/128/192 and the production K values. For paired candidates, include more than one pair with an odd tail, such as K=320. Verify runtime register/spill reports, native boundaries and loop execution counts. Do not use captured times as speed evidence.
3. Measure the full-window diagnostic bridges, then compare each schedule with `skinny_window` at full and small windows. Balance regime order and replicate with the order reversed. A failed control invalidates the corresponding comparison.
4. Use the interaction `I = (candidate/base at full window) / (candidate/base at small window)`. A footprint-independent relative cost predicts I near 1. A useful load-hiding effect cancelled by overhead predicts I below 1, with the small-window comparison exposing the overhead. An interaction can also arise from other footprint-dependent resource effects; it does not alone identify physical memory latency.
5. Numerical bands and the uncertainty rule are still pending. The previously calibrated full/small ratio and rejected delay-recovery model can define an explicit competing forecast, but do not invent a prediction after seeing the new window measurements. Propagated control-expanded intervals are sensitivity bounds, not automatically a joint 95% confidence interval.
6. Send only a candidate that survives numerical, control and practical-speed gates to real-model validation. No production change is made here.

## Reproduction and artifacts

`python3 perf/build-skinny-pingpong.py` creates `build-pingpong`. Add `--mma-sweep` to create the separate `build-pingpong-mma` library containing the matched inner-unroll variants. Both builders preserve the copied qualified baseline input and record its hash plus the archived source hashes in `generation.json`.

`prescreen.txt` records the specialization's native text sizes and per-thread spill results. The build directories contain `native/*.gpubin`, `*.mir`, `*-decode.json`, `*-joined.json`, and `*-stats.txt`. Native translation uses the existing `agx-spill-probe.py`; final machine IR uses `agx-nt-opt.py mir`; decoding/joining uses `agx-disasm.py` and `agx-mir-align.py`. None of those steps executes a GPU workload.

`python3 perf/audit-skinny-pingpong.py` checks baseline identity, debug/ordinary native identity, native sizes and source hashes, and recomputes the offline report. It refuses a changed report rather than silently replacing prior evidence. The host and harness are copied from the previous qualified experiment; no timing protocol was changed for this preparation.
