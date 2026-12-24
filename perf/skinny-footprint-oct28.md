# Skinny-kernel footprint study and measurement audit, October 28

**Status: performance conclusions are provisional. All three randomized
identical-control studies failed at least one prespecified limit. No useful
kernel optimization has been built or promoted.** The compiler checks and
numerical correctness results stand. The original prediction reports are
preserved, with separate interpretation-status records explaining the downgrade.

Worktree `llama.cpp-skinny-footprint`, branch `exp/m4-skinny-footprint`, from
`prod` `22ca4a4db`. Production source is unchanged. Generated standalone shaders
contain the production function plus a diagnostic clone with a runtime address
window. The full production function remains byte-identical offline after the
clone is added.

## What was verified

Actual `test-backend-ops` captures used
`kernel_mul_mm_skinny_q4_0_soa_f32_ne12=1_r2=1_r3=1_bsp=2_probe={0,2}_rp=0`,
with `m=17408,n=8,k=5120`. Their runtime instruction boundaries align with final
machine IR. The original has 373 body instructions; the cached-address variant
has 375. Both use 54 temporary registers and zero spill bytes. The cached
variant changes control flow around the prefetch: it has a distinct 79-step
profile tier inside the 80-step loop. Instruction execution attribution is not
a count of completed memory transactions, so this does not establish an extra
physical load in the original.

The runtime-window clone has 376 body instructions, 54 registers, and zero spills.
Full- and two-block-window captures have exactly equal offsets, sizes, and
per-instruction execution counts. Window size is a runtime uniform, and padding
changes only the host threadgroup allocation. Native debug and ordinary offline
translations match byte-for-byte. Runtime bytes themselves were not extracted;
the runtime comparison is structural.

The synthetic q4_0 SoA inputs have nontrivial row/block-dependent nibbles and
exactly representable scales and activations. Every output is checked against a
CPU integer oracle for the intended address window. Restricted windows are
diagnostics, not correct replacements for an arbitrary model matmul. Fourteen
small correctness cases passed, as did all real-shape observations. The queued
mode additionally passed the same fourteen cases with 64 commands per case;
it checks all final output elements after the batch, while the original mode
checks after every dispatch.

Compiler/capture evidence:
`../../kvquant-experiments/results/m4-skinny-code-oct28/`.

## Original experiment and its downgrade

One command buffer contains one dispatch. The metric is its GPU end timestamp
minus its GPU start timestamp. The host waits, checks the result, then submits
the next dispatch. A case initially consisted of ten dispatches; its median was
the experimental observation. Four mirrored blocks ran within each phase
process, with a separate process for calibration and holdout. Those blocks are
not four independent machine/process replications.

Calibration windows were 2, 8, 32, and all 160 blocks per weight row; windows 16
and 64 were held out. Padding was 0, 8192, or 16384 bytes above the real 5120-byte
allocation. Active payload is `M * window_blocks * 18`; this is not a measurement
of cache footprint or DRAM traffic.

The first campaign used 100 ms of GPU work on disjoint weights plus eight target
primes. Its full-footprint anchor spread was 8.7%, exceeding the 5% limit, so it
was rejected without opening the holdout. One padded arm also contained a large
case-level outlier despite stable surrounding controls.

Separate execution-state controls compared idle, same-data, disjoint-data, and
arithmetic warmup. Arithmetic warmup usually restored fast timings more reliably
than the memory-kernel warmups. This argues against attributing all startup
variation to target-weight cache residency. It does not identify frequency,
temperature, memory-controller state, or scheduling as the cause.

A new sealed campaign used 250 ms of arithmetic work plus eight target primes.
It passed the added median-based drift checks, then froze two models for the
padding ratio: a footprint-independent penalty and interpolation in log window
size. The original scoring gave:

| Held-out window | Padding | Observed padded/unpadded ratio | Original interpolation verdict |
|---:|---:|---:|---|
| 16 blocks | 8 KiB | 1.137-1.141 | compatible |
| 16 blocks | 16 KiB | 1.722-1.726 | compatible |
| 64 blocks | 8 KiB | 1.149-1.162 | inconclusive |
| 64 blocks | 16 KiB | 2.020-2.068 | rejected |

**These are historical scores, not validated model conclusions.** The subsequent
null experiment exposed variability that the original drift checks missed. The
large padding effects are directly observed, but marginal model acceptance or
rejection and small optimization claims need a stronger measurement design.
The approximately 0.7% diagnostic/full-kernel difference in the bridge run is
also below a demonstrated reliable resolution.

Original campaign directories:

- `../../kvquant-experiments/results/m4-skinny-footprint-oct28/`
- `../../kvquant-experiments/results/m4-skinny-footprint-v2-oct28/`

Each retains plans, source/build hashes, original sources, raw observations,
completion hashes, and failure or interpretation-status records. No old
threshold was widened, observation deleted, or rejected prediction rewritten.

## Audit prompted by the user's variability concern

The raw dispatch audit found 31/680 calibration dispatches more than 5% from
their case median in the first procedure, versus 1/680 in the arithmetic-warmed
calibration. The held-out run still had 4/360, including one approximately 2x
outlier. A median suppressed these spikes but did not establish the procedure's
resolution for comparing conditions.

Each null study used the same kernel, inputs, and arguments in A and B. Label
order and condition order were randomized before measurement. There were four
pairs per condition per process, four conditions, and three fresh processes:
48 pairs, 96 cases. Conditions were full window/unpadded, full window/+16 KiB,
two-block window/unpadded, and 64-block window/+16 KiB. All observations were
retained. The original fixed limits were:

- Each process's aggregate apparent effect and each condition's median effect
  within 1%.
- Empirical 95th percentile of absolute pair effects at most 3%; maximum at most 5%.
- Absolute condition medians across processes within 5%.

These are operational qualification limits, not confidence intervals or a claim
that every noisy individual comparison must be small in a valid statistical design.

| Procedure | GPU dispatches | P95 apparent pair difference | Maximum | Passed all limits? |
|---|---:|---:|---:|---|
| Wait/check each dispatch, 10 per case | 960 | 8.34% | 9.71% | No |
| Wait/check each dispatch, 64 per case | 6144 | 3.06% | 4.71% | No |
| Queue 64 commands before waiting | 6144 | 3.70% | 7.90% | No |

The 3.06% result was not rounded down to pass a 3% limit. The queued method
retains a separate GPU timestamp pair for each command buffer and records gaps;
the median gap was 0.75 us, no negative gaps were observed, and the maximum was
20.96 us. It removes inter-command CPU validation as well as wait/submission
gaps, so it changes the execution schedule and is not a re-analysis of the old
operating condition. It did not eliminate the unstable full-footprint, padded
condition. Longer sampling also changed that condition's reported timing;
increasing sample count cannot be treated as merely reducing independent noise.

Despite the pair-level failures, aggregate process effects were all within 1%,
and condition medians across processes were relatively stable. That distinction
is why aggregate controls alone were insufficient. The variability is strongly
condition-dependent; it is not a universal 8-10% GPU noise floor.

Null evidence and analysis:

- `../../kvquant-experiments/results/m4-skinny-null-oct28/`
- `../../kvquant-experiments/results/m4-skinny-null64-oct28/`
- `../../kvquant-experiments/results/m4-skinny-null-queued-oct28/`

The machine was on AC power and `pmset` reported no recorded thermal or
performance warnings. This does not establish fixed clocks or temperature.
Ordinary desktop activity was not eliminated; recognized benchmark/replay
processes were excluded and the experiment lock was held. No unrelated process
was stopped. Captured runs were excluded from timings.

## What changes before an optimization claim

The development runner now refuses to freeze or score performance predictions
without a matching successful null-control record. That record must bind the
host binary, metallib, sample count, warmup, priming, and execution schedule to
the saved null-analysis hash. The archived runners retain the historical method
for auditing old reports. None of today's three null studies qualifies.

The next design must estimate uncertainty from randomized paired blocks across
independent process repetitions, characterize each relevant condition, and
include contemporaneous null comparisons. More dispatches in one process are
not more independent repetitions. The heavy-padding/full-footprint condition
needs particular attention; it must not be silently omitted or used as a
precise calibration point. Future footprint measurements at already observed
windows are replications, not new held-out predictions.
