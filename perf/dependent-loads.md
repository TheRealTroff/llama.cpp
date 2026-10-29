# M4 Pro dependency probes, 2026-10-27

The probe kernels preserve their intended dependency structure after compilation.
Runtime profile boundaries, static counts, register/spill statistics, and exact
dynamic loop counts agree with the inspected final machine IR. This is stronger
than inspecting source or counting native bytes, but it is **not a byte-for-byte
comparison with the runtime binary**.

The experiments also found a substantial startup-state effect. Fixed
preconditioning made the tested conditions repeatable within 5% across two fresh
processes. A subsequent prediction at a previously unmeasured threadgroup count
rejected unlimited inverse scaling and supported a model with a throughput floor.
These results concern the standalone probes; no llama.cpp kernel speedup is claimed.

Worktree: `llama.cpp-latency-probes`, branch `exp/m4-latency-probes`, based on
`prod` commit `22ca4a4db`. Production kernels were not changed.

## Compiler and execution checks

The Metal source instantiates one, two, four, and eight independent pointer chains,
plus corresponding integer recurrence controls. Each chain loads its next address
from a seeded random cyclic permutation. It has one link per 128-byte slot;
128 bytes is a chosen spacing, **not an assertion about hardware cache-line size**.
Different chains start at evenly spaced positions around the cycle.

Inspection used the installed native translator for the running OS and host GPU.
The debug translation used to extract final MIR and the ordinary offline
translation have identical native instruction bytes for all five study kernels.
Each loop retains its back edge without outer-loop unrolling. The destination of
each hot load feeds that same load's next-iteration address; independent chains
have distinct dependency registers. Initial/final vector loads/stores do not
merge the dependent loads inside the loop.

| Pipeline | Body instructions | Loop instructions | Dependent loads/iteration | Runtime temporary registers | Spill bytes |
|---|---:|---:|---:|---:|---:|
| chase1 | 16 | 5 | 1 | 3 | 0 |
| chase2 | 18 | 6 | 2 | 4 | 0 |
| chase4 | 20 | 8 | 4 | 7 | 0 |
| chase8 | 27 | 12 | 8 | 12 | 0 |
| alu1 | 16 | 5 | 0 | 3 | 0 |

Separate captures ran 8,193 iterations with 32 lanes and one group. Every loop
instruction executed exactly 8,193 times in each profile; instruction offsets and
sizes match the offline body, and profiler static counts match the table. Every
chain endpoint matched the CPU oracle. The 32-case smoke matrix additionally
covers zero, one, 17, and 513 iterations for all eight kernels, with 64 threads.
The non-cycle-sized cases matter because full-cycle traversals return to their
starting state. All eight kernels report zero spill bytes offline; the table's
five kernels received the deeper MIR/runtime checks.

`verify-dependent-loads.py` checks these facts and writes the validation record
required by the timing runner. The opcode-class solver is not used to identify
these loads: they are explicit memory operations in the compiler's final MIR.

One diagnostic caution: the chase1 profile attributes approximately 99.99% of its
stall weight to the loop branch. That attribution alone does not establish branch
execution as the bottleneck; the back edge carries the load dependency.

## Timing and interpretation

Each observation is `MTLCommandBuffer.GPUEndTime - GPUStartTime` for a command
buffer containing one dispatch. CPU commit/wait time is recorded separately and
excludes encoding. The reported GPU elapsed time includes fixed command/dispatch
overhead; fitting time against iteration count estimates the per-step component.
Captures are used only for code validation, never for performance claims.

Every observation has a separate, untimed priming dispatch with the same starts.
All final states are checked. The chain-step estimate includes address, dependent
load, loop control, and scheduling effects. It does not identify a cache level,
GPU clock frequency, or raw DRAM latency. GPU frequency was not measured.

### Iteration-count predictions

One active lane and one chain. For each arena span, train on N and 4N, freeze the
model `GPU time = intercept + steps * slope`, then measure 2N and 3N in a separate
process. N is at least one complete cycle. Four observations per condition;
mirrored length/footprint ordering. Tolerance bands interpolate the endpoint
extrema and add 5% of the predicted center, or 2 us, whichever is larger.

| Arena span | Effective slope, ns/step | Held-out lengths within bands |
|---|---:|---:|
| 4 KiB | 42.84 | 2/2 |
| 64 KiB | 42.83 | 2/2 |
| 1 MiB | 96.35 | 2/2 |
| 16 MiB | 347.38 | 2/2 |
| 64 MiB | 362.64 | 2/2 |

All ten predictions were compatible. The 1 MiB calibration was noisier, with a
1.21 ms fitted intercept and a wider band; do not interpret that intercept as
dispatch overhead. The integer recurrence control costs about 12.68 ns/iteration.
Subtracting this control would not isolate pure load latency because its
instructions and dependency path differ.

### Independent chains and startup state

Hold total logical loads and arena span fixed. Calibrate one, two, and four chains;
predict eight. The initial 64 MiB result was compatible, but the 64 KiB result was
inconclusive: first observation 3.325 ms, subsequent observations 1.943-1.949 ms.
Initial threadgroup predictions were too broad to be useful and the 16-group
observations ranged from 841 to 1,124 us.

A separately declared replication added two fixed preconditioning dispatches:
one full 64 MiB traversal with one chain, then one with eight chains. Ordinary
per-case priming remained. It used balanced one/eight-chain comparisons and a
threadgroup sweep. Two fresh processes completed the identical plan. Every
condition's combined max/min was <= 1.05, the criterion declared before running.
No measured observations were excluded; the labeled preconditioning rows are
retained separately. This supports an execution-state explanation, without
identifying its mechanism.

| Arena span | Loads/dispatch | One-chain median | Eight-chain median | Ratio |
|---|---:|---:|---:|---:|
| 64 KiB | 262,144 | 11.325 ms | 1.943 ms | 5.83x |
| 64 MiB | 524,288 | 189.879 ms | 21.671 ms | 8.76x |

The ratio is an empirical time ratio, not an estimate of simultaneous memory
requests. Multiple chains also amortize loop work and change the request stream.

### Threadgroup scaling and a new prediction

The preconditioned sweep used 32 lanes/group, one chain/lane, a 64 MiB arena,
and exactly 524,288 logical loads overall (one total traversal).

| Groups | Median GPU time across two processes, us |
|---:|---:|
| 1 | 5,953.60 |
| 4 | 1,549.06 |
| 16 | 457.46 |
| 64 | 192.83 |
| 256 | 160.77 |

Fit `T = A/groups + B` at groups 4 and 64. Its underprediction at the already
observed 256 groups motivates a second model, `max(A/groups + B, F)`, with F set
to the observed 256-group median. Freeze both predictions with +/-5% tolerance
bands, then test **previously unmeasured** group counts 32 and 128 in a new
preconditioned process, with control groups interleaved.

| Groups | Additive prediction, us | With floor, us | Observed range, us | Decision |
|---:|---:|---:|---:|---|
| 32 | 269.09-297.41 | 269.09-297.41 | 274.13-281.29 | Both compatible |
| 128 | 140.24-155.01 | 152.73-168.81 | 163.67-165.46 | Additive rejected; floor compatible |

The bands are prespecified tolerances, not statistical confidence intervals. The
floor is established for this workload and protocol; it is not a universal M4
bandwidth ceiling. The next bridge is to test whether a comparable parallelism
limit predicts the skinny llama.cpp kernel's footprint/padding interaction.

## Files and reproducibility

- [Compiler/capture evidence](../../kvquant-experiments/results/m4-latency-code-oct27): MIR, native binaries, decoded boundaries, profile joins, stats, captures, and raw profiles.
- [Original frozen campaign](../../kvquant-experiments/results/m4-latency-oct27): source/build hashes, plans, sealed predictions, raw timings, correctness counts, and reports. Contains the exact original v1 runner and sources.
- [Preconditioned replication](../../kvquant-experiments/results/m4-latency-replication-oct27): two complete processes, declared criteria, all observations, and combined report.
- [New group-count prediction](../../kvquant-experiments/results/m4-latency-groups-predict-oct27): frozen competing predictions, controls, observations, and verdicts.

Total: 334 uncaptured measurement records, including 32 smoke cases and six
labeled preconditioning observations, plus five separate code-validation
captures. All output comparisons passed. Untimed per-case primes are additional.

Build with `bash perf/build-dependent-loads.sh`. The runner supports `init`,
`prepare`, `run`, `freeze`, and `report`; e.g. `prepare ROOT lat-cal`,
`run ROOT lat-cal`, `freeze ROOT lat`, followed by the held-out phase. GPU access
and Apple helper sockets require execution outside the filesystem sandbox here.
The runner checks file/plan hashes, a smoke result, code validation for the exact
metallib, the absence of another recognized GPU experiment, and a process lock.

After preserving the v1 campaign, the development runner was updated to protocol
v2: every non-smoke process gets the fixed preconditioning prefix, and labeled
prefix rows are excluded from analysis while retained in raw output. Checks
cover fixed work, unique cases, preconditioning exclusion, the affine fit, and
the prohibition on preparing a holdout before its predictions are frozen.
Old campaigns remain sealed; changed runner hashes require a new campaign.
