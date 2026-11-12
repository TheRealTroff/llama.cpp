# A kernel performance model for the M4 Pro fleet (opened 2026-10-29 as a stub - owner: "we should build a model that can predict with at least some accuracy how a kernel will perform"; BUILT 2026-10-30..11-02, per-kernel layer; op interaction: `op-interaction.md`, 2026-11-10)

**State, 2026-11-10 (read this first; the sections below are the dated record, oldest first, and several of their readings are
superseded further down - the Log at the end is newest first).**

- **What exists:** a latency / unit table measured by micro-kernels (`perf/agx-latency`, every probe body checked against the backend
  MIR with `mir-check.py`), the unit inventory table ("No unknown units", 2026-11-02), and an in-order N-stream simulator over a
  kernel's machine-IR join (`perf/nstream-sim.py`; joins from `kernel-census.py`, `mir2join.py`, `fa-chunk-join.py`). Current rule
  set, no fitted constant: rule N+Q `--mma-unit 11.7 --mma-issue 11.7 --mma-fp32 11.7 --mma-pipe -1 --fp32-queue` plus
  `--data-path 0.45 --store-path 0.32 --tst2-lines 4 --tst16-lines 16 --store-block 4 --xu-tld 0.45`, skinny scored with `--tg 2`.
  Scorers: `skinny-rule-score.py`, `probe-rule-score.py`, `fa-ladder-score.py`.
- **How well it predicts (2026-11-02):** mul_mm tiles at 97-99% of the 7.8 TFLOPS MMA roof (family closed); byte-bound rows at
  1.1-1.3x the byte floor; skinny tiles at 3 simdgroups per port q4_0 -3%, q4_K -6%, q5_K -6%, q3_K -14%, q6_K -17%, iq4_xs -20%
  (mean 11.1%); FA decode at the pick's residency +4.8%; ONE stream per port is poor (skinny +29%, FA nsg 4 +16%). Totals are
  better than deltas: the q4_0 bit-trick dequant was forecast -14% and measured -2%, FORM 3 forecast +46% and measured +8%, two
  skeleton deletion arms are mispriced 4-6x. Every full-tile "within 7-9%" score before 2026-11-01 late night was a cancellation
  (MMA coupling too large x dequant body too cheap) - do not quote those.
- **What it delivered:** `GGML_MM_SKINNY_HALFB=1` + the hazard-interval fix, adopted 2026-10-31 (ud +1.0..1.6% at controller
  rounds). The model priced the kernel; the in-graph outcome was set by concurrency grouping.
- **Op interaction, 2026-11-10 (`perf/op-interaction.md`, merged):** a concurrency group's wall from per-op times - the max of
  the longest member alone and t_dom + the other members' saturated work - within 3-4% per group at width 8, nothing fitted;
  encode order inside a group is start order (`LLAMA_QWEN35_CHAIN_FIRST=1`, picked on ud). Width 4 is not covered.
- **NOT A LEVER - "the small matmuls are under-filled, give them more threadgroups" (`op-interaction.md` section 4c, read it
  before proposing a tile shape for a row that reads low against its ceiling).** A matmul's time is work at about the ceiling
  rate plus a fixed part per dispatch that follows the chain length K; "0.75 of X" is 1 / (1 + fixed / work), not a rate. Every
  ladder below that shows efficiency rising with "threadgroups per core" grew the grid by adding rows: read that axis as WORK
  per core. Re-cutting the same rows into more threadgroups or simdgroups was flat or slower in August (three builds, q4_0) and
  on today's kernels on both lines (2026-11-10, `exp/skinny-r16`: 1.13 q4_0, 1.006 q5_K). What touches the fixed part: shorter
  chains (split-K, a numerics change), another op in the same group, fewer dispatches.
- **Split-K for the single-op 5120-row matmuls, built 2026-11-10 (`splitk-single-op.md`; ~~code on branch `exp/splitk-single-op` only,
  PARKED 2026-11-11 to ride along with the next lineage change~~ MERGED + PICKED on both lines 2026-11-12 (`GGML_MM_SKINNY_KS=8`, mint `prodpick-nov12-dspine-ks8`; one fold/allocation defect found by the multi-slot gate and fixed first, `splitk-single-op.md` section 10)):** K slices as grid threadgroups + a combine dispatch reproduce the constant-bytes
  ladder on every format (per call 0.82-0.88 at 4-8 slices); width-8 round -4.2% q4 / -3.0% ud; +0.8..0.9% at the picks. K
  slices inside one threadgroup are flat or slower on a full grid. A barrier inside an op ends its concurrency group: only for
  rows that run alone. To price a split-K, run the existing kernel on `(m*s, K/s)` (`perf/run-shape-ladder.sh`).
- **Open, in order:** (1) ~~op interaction - nothing built as a model; START HERE for new work~~ width 4 in the group law and
  per-kernel efficiency by grid (`op-interaction.md` section 6). (2) the skinny dequant body at the ceiling (the last
  12-14%, iq4_xs / q6_K), next step = the skeleton deletion ladder; (3) one stream per port; (4) sg -> port placement, and what the fixed part of a
  dispatch physically is (about half to one threadgroup run, follows K; it was listed here as "the small-grid under-fill", a
  name that suggested a fix that does not exist); (5) families never simulated: prefill FA, GDN, small ops.
- **Not on prod:** the runtime-compile probe hook `GGML_METAL_PROBE` / `GGML_METAL_PROBE_RES` / `GGML_METAL_FORM` (the FA deletion
  arms, the stream-resident arm, q4_0 skinny FORM 2 / 3). Owner 2026-11-10: merge the docs, tools and skill ledger, not the hook.
  It stays at `exp/fa-decode-model` eb8495914 (`ggml-metal-device.m` + `ggml-metal.metal`); wherever a section below says a form
  or arm is "kept in the source", that is the branch. `run-fa-probe-ladder.sh`, `run-profile-form.sh`, `run-fa-profile.sh`,
  `run-fa-nsg-timing.sh` require `B=<tree>` and refuse a probe / form arm on a tree without the hook. The
  `GGML_MM_SKINNY_PROBE` function-constant arms (1-11) ARE on prod, inert.

~~Nothing built.~~ (true on 2026-10-29 only.) The stub below fixed the target, the dataset that already exists, the features, the
first held-out split and the scoring rule, so the first session on it started by fitting, not by collecting.

## Target

The in-graph per-op time of a kernel row at the pick's widths (`us_call` in the census, one encoder per op under
`GGML_METAL_PROFILE=1`), and from it the group wall (`census-groups.py` bounds `[lo,hi]`, `GGML_METAL_PROFILE=2`). NOT the
isolated `test-backend-ops perf` number: that is a warm-cache upper bound (`percall-vs-ingraph`, 2026-09-30) and the Oct 27-29
campaign's qualified timer lives on that side. A prediction is a per-op ratio (candidate/incumbent) with a band, frozen before
the candidate's first GPU run, scored compatible / rejected / inconclusive, misses kept.

The fleet is the target, not one tile. The skinny width-8 tiles are the HARD CASE (below), not the prize: the owner's read is
that they may already be the best work in this area, and the ceiling probes agree (`ud-w4-ceiling`, `issue-probes`).

## What already predicts (keep, do not rediscover)

| Regime | Model | Measured accuracy | Where |
|---|---|---|---|
| DRAM-bound rows (width-4 decode mv, big prefill tiles) | bytes / 252 GB/s per concurrency group | rows sit at 1.1-1.3x the floor; a byte-saving form pays in proportion | `census-groups.md`, `byte-floor-per-group` |
| Register cliffs | offline spill bytes (`agx-spill-probe.py`) | 400 B = 5-10% of the kernel, 0 B vs 48 B = a ranking only | `metal-kernel-prescreen` |
| Table / shuffle forms | offline `text` size | the 2x text blowups timed 2x; ranked right every time it was the lever | prescreen ledger (iq4_xs table, shuffle gather) |
| Serialized delta -> wall | in-graph profiled ABAB, ctl-vs-ctl floor | the wall moved by exactly the serialized delta when nothing hid | `skinny-direct-mma.md` |

## What does not predict (measured, do not fit on it)

- Hot-loop instruction count on the width-8 skinny tiles: -46 static / K-step timed +3..+7% (2026-09-30); +9 / +16 timed
  +0.4 / +3.8% and a 9/16 scaling overpredicted (2026-10-29). Half the instructions +2..+6% (`issue-probes`).
- Register count alone: 80 -> 78 registers, +40% time (`m4-width5-crossover`); 54 -> 55 cost 0.4%, 54 -> 59 cost 3.8%.
- Apple's issue weights as a cost table (`issue-probes-state`: refuted 2026-10-26).
- Encoding-size families as opcode identities (prescreen step 4).
- Threadgroups per core, or resident simdgroups per core, as a lever on a small matmul (2026-11-10, `op-interaction.md` section
  4c): they track time only because every ladder moved them by adding work. Same rows in twice the threadgroups: flat or
  slower, nine measurements across August and November, both lines; the August replay raised the counter 1.79 -> 2.11 with the
  time unmoved.

## Dataset (exists)

- `kvquant-experiments/census/census-1024-{q4,ud}-{w8-dec,w4-dec,pre}/snapshot.json` (2026-10-24/25, 16 rows each, 92 joined):
  per row `us_call`, `calls`, `bytes`, `x_floor`, `regs`, `spill`, `hot_instr`, `hot_issue`, `issue`, `stall`, `loads`,
  `load14_per_disp`, `exec_per_disp`, `exec_mem_share`, `opcodes` (-> `agx-opcode-classes.json` class counts), `cls`, `typ`,
  `s0`/`s1`/`dst` shapes, `join` (the `<row>.join.json` with the per-instruction profile). Traces on offload
  (`/Volumes/offload/play-archive/census-1024-traces/`).
- Group walls: `kvquant-experiments/results/cgroups-oct25-{q4,ud}-d7-groups.txt` + `-metalgroups.json`.
- Older snapshots for more rows at other shapes/lengths: `census-ud-96k-sep15*`, `census-ud-w8-sep18`, `fadec200k-oct25-ud`,
  `issue-probes-oct26` (the probe arms = the same kernel with one resource changed: the cleanest calibration pairs we have).
- Every mint adds rows (`run-census-full.sh` after any kernel change, `capture-method-into-skills`).

## Features to add (the two the Oct 29 work found mattered and nothing records)

1. **Load-use distance and dependency-chain depth per hot loop**, read off the final machine IR (the lldb MIR join,
   `metal-gpu-profile`; `agx-backend-access.md`). The Oct 29 prefetch forms differed in exactly this and in copies, and
   nothing else static separated them.
2. **Resident simdgroups per core**, the APS counter (`Compute SIMD Groups Inflight per Core`, `aps-counters.md`,
   `agxps-probe.py`): ~3 across the fleet so far, 1.79 on the grid-starved m=5120 rows. Record it per census row.
3. Threadgroup-memory bytes per threadgroup and threadgroups per core (the `issue-probes` lever that moved the skinny tiles 2x).

## First milestone (one session)

1. Load the 92 rows; features = bytes, class instruction counts (from `opcodes`), `regs`, `spill`, smem, grid; target `us_call`.
2. Fit the floor model alone (`us = max(bytes/BW, a + b * hot_instr * exec)`), then a per-class residual. Report the residual by
   `cls` (mv / mm_skinny / FA / small-op). Expect: DRAM rows inside 30%, skinny rows and FA rows not.
3. Held-out split by KERNEL, not by row: fit on ud, score q4 (same shapes, other quant types), then the reverse. A fit that
   needs the row to be seen is a table, not a model.
4. Add features 1-3 for the skinny and FA rows only (they are ~20 rows, the MIR join is per binary) and report the residual
   change. If it does not move with chain depth and residency, those are not the levers either - that is a result.
5. The first real forecast: pick a kernel change already queued (the w8 FA tier view: 1365/1175 instr per 32-key chunk, ~1 load
   per MMA, `census-oct24-state`), freeze its predicted per-op ratio and band, build, measure in-graph, score.

## Rules carried in

- Freeze before the first GPU run of a candidate; keep the misses in this file (the Oct 29 campaign's one rule worth keeping).
- Price in-graph; isolated numbers are upper bounds.
- A failed control invalidates the measurement, not the model; a passing fit on seen rows is calibration, not prediction.
- A deleted or added claim about the hardware needs a measurement in this file next to it.

## First fit (2026-10-30 night, `exp/kernel-perf-model`, tool `perf/kernel-perf-model.py`, data `kvquant-experiments/results/perfmodel-oct30/`)

Dataset: the six `census-1024-*` snapshots, 92 joined rows (`dataset.json`; bytes recomputed with the post-Oct-26 `work()`,
the Oct 24 snapshots still carried the SoA 2-byte bug). Target `us_call` (in-graph, one encoder per op). Repeatability: the
one row present twice (n=2 mv) agrees to 0.1%; the f32 ops shared by both lines agree to 1-3%. Model error is model error.

**Where each family sits (corrected floors):** mm prefill tiles at 0.93-1.03x the MMA roof (bytes irrelevant, 27-38x the
byte floor); mv decode at 1.04-1.4x the byte floor; skinny width-8 at 1.3-2.7x; FA decode 1.4-2.6x; FA prefill at the roof/1.35;
gdn 2-3.5x; small ops 1.1-10x with a ~10 us in-graph floor per op (add/swiglu at width 4-8 measure 4-6 us isolated, 10-11 in-graph).

**Candidate models, scored leave-one-kernel-out (|log(pred/actual)|, share of rows within 30%):**

| model | mm | mv | fa | skinny | gdn | small | all |
|---|---|---|---|---|---|---|---|
| M0b resource floor max(bytes/252 GB/s, gflop/6.96 TFLOPS) | 95% (med 3%) | 71% (med -20%) | 10% | 5% | 0% | 33% | 46% |
| M1 roofline c + max(floor, exec/K), K fitted | 95% | 83% (med 7%) | 70% | 18% | 50% | 50% | 63% |
| M2 class rates c + max(floor, sum exec_cls p_cls), NNLS | 95% | 62% | 60% | 64% | 50% | 33% | 65% |
| M4 M1 + chain floor L x trips x depth | 95% | 96% | 50% | 45% | 50% | 33% | 68% |
| M5 additive floor + sum exec_cls p_cls (no overlap) | 95% | 50% | 60% | 68% | 0% | 33% | 61% |
| M3 per-family log-linear (the table control) | 90% | 46% | 100% | 27% | 0% | 25% | 52% |

Fit on ud, score q4 (and the reverse): M1's K comes out 0.044 M SIMD-instr/us from q4 and 0.026 from ud - the "issue rate" is
the saturated rate of whichever kernels are in the fit (the census-groups table: q4 skinny groups 39-44 K/us, K-quant groups
22-35), not a chip constant; skinny scored cross-line falls to 0-5% within 30%. M3 fits fa/gdn perfectly in-sample and
collapses held out: a table, as predicted.

**The intervention scorecard (`intervention-scorecard.txt`) is the result.** Every model that fits the static rows mispredicts
the measured interventions on the q4_0 SoA skinny tile (issue-probes, 2026-10-26, isolated):

| intervention (m=17408,k=5120 / m=5120,k=17408) | measured | M1 roofline | M2 class rates | M5 additive |
|---|---|---|---|---|
| half the instructions, same bytes | +2% / +6% | -16% / -36% | -14% / -34% | -2% / -2% |
| same instructions, no DRAM weight stream | -10% / -15% | 0 / 0 | 0 / 0 | -47% / -47% |
| threadgroup-memory pad 8 KB | +31% (in-graph +28..+49%) | no term | no term | no term |
| register pad 16 (+40 regs) | +9% | no term | no term | no term |

A model with 68% of rows within 30% predicts the wrong sign or the wrong size of every lever actually pulled on this tile,
and has no variable for the two levers that moved it most. The floors are mechanism (mm, mv); the instruction terms are
tables. For the skinny class the static census features are the wrong inputs - which is what the stub predicted.

**Residency measured (APS `Compute SIMD Groups Inflight per Core`, read from headless replays; the census pipeline had deleted
`replay/raw`, so this needed the traces):**

- Oct 26 probe arms: base 3.11 simdgroups/core, half-instructions 3.28, no-stream 3.10. **Register pad ladder: skinny 3.12 ->
  2.75-2.79 from the first pad step and flat after (time +4.7 -> +16.5%); w4 kernel 3.11-3.13 FLAT across regpad 0..48 (time
  +6..+20%).** The regpad cost is not residency: time rises with the register count at constant occupancy, so the pad lengthens
  the chain (or perturbs codegen, as the record noted at rp32/48). The "~3 inflight" fleet reading holds on every arm.
- **Threadgroup-memory pad ladder with the counter (`run-smem-pad-aps.sh`, prod binary of Oct 26, m=17408 k=5120 n=8, two
  mirrored timing passes):**

| pad B | us/run (2 reps) | resident sg/core | waves (1088 sg / 20 / R) | t per k-step per sg | core throughput (k-steps/us) |
|---|---|---|---|---|---|
| 0 | 308.3 / 310.7 | 3.119 | 17.4 | 222 ns | 14.1 |
| 4096 | 361.9 / 353.8 | 1.813 | 30.0 | 149 ns | 12.2 |
| 8192 | 386.2 / 392.5 | 1.412 | 38.5 | 126 ns | 11.2 |
| 12288 | 460.2 / 480.3 | 0.991 | 54.9 | 107 ns | 9.3 |
| 16384 | 595.9 / 598.2 | 0.755 | 72.1 | 103 ns | 7.3 |
| 24576 | 863.3 / 837.3 | 0.507 | 107.3 | 99 ns | 5.1 |

  (k-step = one 64-wide K slice of the 32x8 tile per simdgroup: 80 per simdgroup, 544 threadgroups x 2 simdgroups = 87,040
  simdgroup-k-steps, 127 executed instructions each - 11.08 M per dispatch; the 161-instruction hot block is the dequant +
  stage half, run once per threadgroup-k-step.) Residency falls 6x, time rises 2.75x: T is NOT proportional to 1/R. Per-core
  throughput saturates (5 -> 14 k-steps/us) as R rises to ~3, and the uncontended k-step (R = 0.5) is ~99 ns - about 127
  instructions at one issue per clock plus a partly hidden load. **This is the model shape for the latency-bound class: T = waves x k-steps x t_step(R), with t_step rising from
  the chain's own latency toward a shared per-core ceiling as residency grows.** Which resource sets the ceiling is still open:
  the saturated rate is ~2000 SIMD-instr/us/core (15.9 k-steps/us x 127; ~1.35 per clock at 1.5 GHz), yet halving the instructions did not move the time, and caching the stream
  moved it only 10-15%.

**The ladder's calibration transfers (`smem-pad/tstep-fit.txt`, `transfer-q4soa-shapes.txt`).** Fitting t_step(R) on the six pad
points: linear 65 + 49 R ns (max error 9.7%), Little's-law (R + 1.48) x 46 ns (7.0%), hard max(95 ns, R/12.6) (11.6%), and
**smooth-max sqrt(91 ns^2 + (R / 15.9 k-steps/us/core)^2): 2.8%**. Taking that one calibration (one shape, one ladder) and
T = ceil(simdgroups / 20 cores / R) x k-steps x t_step(R) at the measured R = 3.12, with NO refit:

| q4_0 SoA skinny row | waves (ceil) | predicted us | isolated us/run | ratio |
|---|---|---|---|---|
| 5120x6144 | 6.16 -> 7 | 121.1 | 123.3 | 0.98 |
| 6144x5120 | 5.13 -> 6 | 124.6 | 123.5 | 1.01 |
| 5120x10240 | 10.26 -> 11 | 190.3 | 190.1 | 1.00 |
| 5120x12288 | 12.31 -> 13 | 224.9 | 225.7 | 1.00 |
| 5120x17408 (the calibration shape) | 17.44 -> 18 | 311.4 | 310.5 | 1.00 |
| 17408x5120 | 5.13 -> 6 | 352.9 | 356.5 | 0.99 |
| 5120x248320 (lm_head) | 248.8 -> 249 | 4307.6 | 3724.6 | 1.16 |

Five shapes never seen by the fit within 2%, with the wave count quantized (the continuous wave count misses by 6-15% on the
small grids: the last partial wave costs a full one). The lm_head miss (+16%) is the open row: at 7760 threadgroups the core
either keeps more resident or runs the k-step faster - its own counter reading (census replay) decides. The ud skinny kernels
(same tile geometry, 65-69 registers) run 1.24-1.72x what the q4 calibration gives: their own t0 / X, i.e. their chain and
ceiling, not the geometry - and the shape-to-shape spread of that ratio (q4_K 1.24 / 1.43 / 1.48) says their R is not 3.12.

**Register pad on the w4 kernel is an instruction cost law at constant residency**: executed instructions 7.68 -> 8.22 -> 8.70
-> 9.18 M per dispatch (+7 / +13 / +20%) for time +6.4 / +11.7 / +19.6%, R flat at 3.11-3.13 - at 1.1-1.2x the byte floor the
w4 kernel pays one-for-one for an added instruction. The skinny tile does not (+0.5% instr -> +4.7% time at rp8, -28% -> +8.5%
at rp32): registers cost it through the chain, not the count.

**Fleet residency (`census-aps-merge.py`, `census-aps-merge.txt`; every one of the 92 rows now carries `inflight` in
`dataset.json`, read from a fresh headless replay of its Oct 24 census trace).** Family medians (min-max): fa 1.98 (1.88-2.01),
gdn 5.75 (4.45-5.99), mm 3.21 (2.44-3.31), mv 3.19 (0.15-5.25), skinny 2.46 (0.30-3.85), small 8.77 (0.14-10.86). The prefill
mm tiles all sit at 3.1-3.3; FA at 1.9-2.0 on every shape, both lines. Within mv and skinny the spread is shape, not kernel:

| q4_0 SoA skinny row | threadgroups / core | in-graph R | implied t_step (us_call / waves / k-steps) | t_step(R) from the ladder law | T predicted at measured R | us_call | err |
|---|---|---|---|---|---|---|---|
| 6144x5120 | 8.0 | 1.59 | 130 ns | 135 | 143.0 | 136.9 | +4.4% |
| 17408x5120 | 8.0 | 1.75 | 128 | 143 | 389.1 | 349.1 | +11.5% |
| 5120x6144 | 9.6 | 1.80 | 137 | 145 | 127.7 | 120.2 | +6.2% |
| 5120x10240 | 16.0 | 2.72 | 192 | 194 | 185.8 | 184.0 | +1.0% |
| 5120x12288 | 19.2 | 2.82 | 194 | 199 | 223.3 | 217.4 | +2.7% |
| 5120x17408 (calibration shape) | 27.2 | 3.11 | 210 | 216 | 310.5 | 302.8 | +2.5% |
| 5120x248320 (lm_head) | 388 | 3.85 | 232 | 259 | 4179.0 | 3753.7 | +11.3% |

Three things this measures. (a) **R is a function of the grid, saturating near 3-4 simdgroups/core as threadgroups per core
grow** (8/core 1.6-1.8, 16/core 2.7, 27/core 3.1, 388/core 3.85); the same holds for the ud skinny kernels (27/core 2.80-2.92,
8/core 1.71-1.85) and for mv (the M=5120 shapes 2.8-3.0, the M=17408 shapes 4.7-5.2, lm_head mv 1.62 at 1.04x the byte floor).
The isolated ladder's R for the calibration shape (3.119) equals its in-graph reading (3.108): the counter is a property of the
kernel and grid, not of the host. (b) **The transfer table above assumed R = 3.12 for every shape; that assumption is wrong on
four of the seven shapes** (measured 1.6-1.8). With the measured R the same law lands +1..+12%, worse than the assumed-R
version: the 2% transfer was the ceil of the wave count on the wrong R compensating for a t_step 30% too high. The law itself
holds at the measured R on the implied t_step (130-137 ns measured vs 135-145 predicted at R 1.6-1.8, 192-210 vs 194-216 at R
2.7-3.1); the discrete-wave accounting is what breaks at 8 threadgroups per core (10 waves by R, 11 by ceil, +10%). (c) lm_head
runs at 16.5 k-steps/us/core, above the 14.1 the ladder saw at R 3.1 and above the fitted ceiling X = 15.9 - the ceiling is a
fit to six points below R 3.2, and at R 3.85 the chip gives more. Both (b) and (c) say the waves-x-t_step(R) form is right in
kind and wrong in its treatment of R: R has to be predicted from the grid (it is not a constant 3.12), and the counter's
time-average over a 10-wave kernel is not the steady-state concurrency the wave count wants.

**The ud skinny kernels, each on its own pad ladder (`run-smem-pad-aps.sh TYPE=…`, fitter `perf/tstep-fit.py`, dirs
`smem-pad-{q5_K,q4_K,iq4_xs}_soa/`, m=17408 k=5120, ud pick env; each ladder ~2.5 min).** Four kernels, one tile geometry,
four calibrations:

| kernel | regs | executed instr / sg-k-step | pad-0 R (isolated / in-graph) | t0 uncontended k-step | X per-core ceiling | X in SIMD-instr/us/core | smooth-max max err | linear / Little / hard-max |
|---|---|---|---|---|---|---|---|---|
| q4_0 SoA | 54 | 127 | 3.12 / 3.11 | 91 ns | 15.9 k-steps/us | 2020 | 2.9% | 9.7 / 7.0 / 11.6% |
| q4_K SoA | 65 | 95 | 2.91 / 2.92 | 150 ns | 15.4 | 1465 | 3.5% | 7.8 / 6.9 / 8.4% |
| iq4_xs SoA | 65 | 121 | 2.84 / 2.84 | 150 ns | 13.8 | 1660 | 3.8% | 8.0 / 8.0 / 7.6% |
| q5_K SoA | 69 | 122 | 2.81 / 2.80 | 170 ns | 13.1 | 1590 | 2.9% | 6.0 / 6.0 / 8.4% |

- **The padded residencies are identical across the four kernels** (pad 4096: 1.81 / 1.81 / 1.81 / 1.81; 8192: 1.41 / 1.41
  / 1.40 / 1.42; 24576: 0.51 / 0.50 / 0.50 / 0.50): with threadgroup memory padded, occupancy is the smem geometry and nothing
  else. At pad 0 it is not smem (5120 B would allow 6 threadgroups): R falls with the register count, 54 -> 65 -> 69 regs =
  3.12 -> 2.9 / 2.84 -> 2.81, the same step the q4_0 regpad ladder showed (3.12 -> 2.76 at +16 regs). The pad-0 cap is a
  register-file (or launch) effect and it is where every production skinny kernel runs.
- **Neither t0 nor X is shared.** The uncontended k-step is 91 ns on the q4_0 tile and 150-170 ns on the K-quant tiles with
  FEWER instructions per k-step (q4_K: 95 vs 127) - chain latency, not count. The ceiling X is 13.1-15.9 k-steps/us/core and,
  in instructions, 1465-2020 per us per core - so it is not an instruction-issue ceiling either (the half-instruction probe
  said the same). The one feature that separates 91 from 150-170 in the MIR hot loop is the load-use distance: q4_0 SoA
  consumes its device loads 138 instructions after issuing them (the hoisted stream), the K-quant tiles after 3-8
  (`load_use_min` in `dataset.json`; depth 5 vs 7-22 and ILP 32 vs 7-20 do not order the four). Four points, no fit -
  an observation to test with the next kernel.
- **Smooth-max is the form on all four** (max error 2.9-3.8%; linear and Little's law 6-10%, hard max 7.6-11.6%).

**Held-out scoring of the whole thing: every census skinny row of the four kernels, in-graph `us_call`, each at its own
calibration and its measured in-graph R, T = waves x k-steps x t_step(R), no refit (the 5120x17408 rows are the
calibration shapes; the other 13 are held out):**

| kernel: shape | TG/core | R | implied t_step / law | T (ceil waves) | T (fractional waves) | us_call | err ceil / frac |
|---|---|---|---|---|---|---|---|
| q4_0: 5120x6144 | 9.6 | 1.80 | 141 / 145 | 127.4 | 123.8 | 120.2 | +6.0 / +3.0% |
| q4_0: 6144x5120 | 8.0 | 1.59 | 142 / 135 | 142.7 | 130.2 | 136.9 | +4.2 / -4.9% |
| q4_0: 5120x10240 | 16.0 | 2.72 | 195 / 193 | 185.4 | 182.0 | 184.0 | +0.8 / -1.1% |
| q4_0: 5120x12288 | 19.2 | 2.82 | 200 / 199 | 222.7 | 216.6 | 217.4 | +2.5 / -0.4% |
| q4_0: 5120x17408 (cal) | 27.2 | 3.11 | 216 / 215 | 309.7 | 301.1 | 302.8 | +2.3 / -0.5% |
| q4_0: 17408x5120 | 8.0 | 1.75 | 141 / 143 | 388.4 | 354.1 | 349.1 | +11.2 / +1.4% |
| q4_0: 5120x248320 lm_head | 388 | 3.85 | 233 / 258 | 4167.6 | 4159.7 | 3753.7 | +11.0 / +10.8% |
| q4_K: 5120x6144 | 9.6 | 1.95 | 188 / 196 | 156.9 | 154.6 | 147.8 | +6.2 / +4.6% |
| q4_K: 5120x10240 | 16.0 | 2.55 | 231 / 223 | 232.2 | 224.5 | 231.9 | +0.1 / -3.2% |
| q4_K: 5120x17408 (cal) | 27.2 | 2.92 | 241 / 242 | 367.8 | 360.6 | 359.5 | +2.3 / +0.3% |
| q4_K: 17408x5120 | 8.0 | 1.82 | 184 / 191 | 466.7 | 456.9 | 440.2 | +6.0 / +3.8% |
| iq4_xs: 5120x17408 (cal) | 27.2 | 2.84 | 263 / 256 | 408.9 | 391.6 | 402.6 | +1.6 / -2.7% |
| iq4_xs: 17408x5120 | 8.0 | 1.85 | 189 / 202 | 494.4 | 474.6 | 443.9 | +11.4 / +6.9% |
| q5_K: 6144x5120 | 8.0 | 1.71 | 213 / 215 | 206.1 | 192.9 | 191.8 | +7.5 / +0.6% |
| q5_K: 5120x10240 | 16.0 | 2.46 | 261 / 254 | 263.9 | 263.9 | 270.9 | -2.6 / -2.6% |
| q5_K: 5120x17408 (cal) | 27.2 | 2.80 | 274 / 273 | 437.5 | 424.9 | 425.6 | +2.8 / -0.2% |
| q5_K: 17408x5120 | 8.0 | 1.81 | 210 / 219 | 537.1 | 527.9 | 505.0 | +6.4 / +4.5% |

With fractional waves: 13 of 17 rows within 5%, all 16 non-lm_head rows within 7%, the misses all on the 8-threadgroup-per-core
grids (+4..+7%, the law's t_step 4-7% above the implied one at R 1.6-1.9) and lm_head (+11%, the law's t_step 258 vs 233
implied at R 3.85: above the fitted ceiling). The ceil form is worse everywhere the grid is small (+6..+11%): a 10.5-wave
kernel does not cost 11 waves, which is what the time-averaged R was already saying. **The ud kernels, the stub's named
held-out test, land within 0-7% (median 3%) from their own ladders; the q4-calibrated version was 24-72% off.** The model
is: per-kernel (t0, X) from one ladder, R from the grid, geometry from the shapes. What it does not yet do is predict (t0, X)
or R without measuring them.

**Residency against the grid (2026-10-30 morning, owner: "run it"; `run-grid-aps.sh`, `grid-fit.py`, `grid/`; branch build
of test-backend-ops with the `GGML_TEST_MM_SHAPES` hook - the perf list is hard-coded; the branch binary gives 312 us on the
calibration shape vs 308-311 from the prod binary).** 23 shapes at n=8, pad 0: q4_0 SoA at K=5120 with 2, 4, 6, 8, 9, 10, 11, 12,
14, 16, 20, 24, 32, 64, 128 threadgroups per core (M = 640 x n), two unbalanced grids (8.5 and 12.5 per core), a K ladder at 8
per core (K = 1280 .. 20480), and q5_K at 8 and 16 per core. Two mirrored timing passes after a warm-up run, one capture each.

| q4_0 SoA, K=5120: TG/core | 2 | 4 | 6 | 8 | 8.5 | 9 | 10 | 11 | 12 | 12.5 | 14 | 16 | 20 | 24 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 0.43 | 0.89 | 1.13 | 1.55 | 1.59 | 1.59 | 1.76 | 1.91 | 2.15 | 2.19 | 2.36 | 2.71 | 2.85 | 2.94 | 3.18 | 3.53 | 3.71 |
| us/run | 55 | 64 | 89 | 102 | 112 | 123 | 134 | 146 | 150 | 158 | 180 | 195 | 232 | 285 | 350 | 664 | 1283 |
| implied t_step ns | 74 | 88 | 104 | 124 | 131 | 136 | 147 | 158 | 168 | 173 | 189 | 206 | 207 | 218 | 218 | 229 | 232 |
| k-steps/us/core | 5.8 | 10.1 | 10.8 | 12.5 | 12.1 | 11.7 | 12.0 | 12.1 | 12.8 | 12.7 | 12.5 | 13.1 | 13.8 | 13.5 | 14.6 | 15.4 | 16.0 |
| model (own t0/X, R measured, fractional waves) | +28% | +21% | +11% | +8% | +3% | 0% | -3% | -5% | -3% | -5% | -8% | -7% | -3% | -6% | +1% | +5% | +8% |

| K ladder, 8 TG/core | K 1280 | 2560 | 5120 | 10240 | 20480 |
|---|---|---|---|---|---|
| R | 1.38 | 1.47 | 1.55 | 1.68 | 1.69 |
| implied t_step | 129 | 121 | 124 | 147 | 141 |
| model | -3% | +7% | +8% | -6% | -1% |

q5_K: 8 per core R 1.70, 153 us, model +5%; 16 per core R 2.48, 290 us, model -9% (implied t_step 281 vs its ladder law 254).

What the design answered:

- **No staircase.** Time against the grid is a smooth curve; the unbalanced grids (8.5, 12.5 per core) sit between their
  neighbours, not on the next integer. The ceil-of-waves form is dead; the fractional form stands. The per-core counter reads
  the same value on all 20 cores to three digits from 4 threadgroups per core up (at 2 per core it spreads 0.23-0.66): the
  dispatcher spreads work evenly, and nothing in the model needs a max over cores.
- **R is a function of the grid, not of threadgroup lifetime.** K from 1280 to 20480 (time x14) moves R 1.38 -> 1.69 at 8
  per core while the grid moves it 0.43 -> 3.71. A fixed launch rate (Little's law) is refuted: resident threadgroups per
  lifetime would be 0.4-2 per us across the points. `R(n) = 3.89 (1 - exp(-n / 15.9))` fits the 17 q4_0 points within 9% and is
  the grid-to-residency predictor the model lacked.
- **The per-core ceiling is real and is reached only above ~64 threadgroups per core:** throughput rises monotonically to 16.0
  k-steps/us/core at 128 per core, the pad ladder's fitted X = 15.95. Every production shape (8-27 per core) runs at 70-90% of it.
- **The model is a +-8% model on this family at production grids** (17 of 23 points within 8%; all 15 points at 8-64 per core
  within 8%). The misses have a shape: small grids (2-6 per core) are over-predicted 11-28% because their k-step (74-104 ns)
  is below the pad ladder's floor t0 = 91 ns (the pad-24576 point, R 0.51, measured 99 ns; the 2-per-core grid, R 0.43, 74
  ns): **t_step at a given R depends on how that R came about** - fewer threadgroups queued vs less threadgroup-memory room
  differ by up to 9% at equal R (grid n=14-16: implied 189-206 vs law 174-192; pad: within 3%). R is the right first
  variable and not the whole story.
- **CORRECTED 2026-11-10 (`op-interaction.md` section 4c): the x axis of this design is work per core.** M = 640 x n rows, so
  every point with more threadgroups has more work. The us/run row is T = ~40 us + 9.7 us x n from 9 per core up (9.7 = the
  ceiling rate): a fixed part per dispatch plus rows at full speed. "Runs at 70-90% of the ceiling" and "where 10-30% of a
  small-grid kernel's time lives" below are that fixed part as a share, not capacity a finer grid could use.
- **The counter's meaning is now the open question, not the model's form.** At 4 per core every core reads 0.89 simdgroups
  with 4 threadgroups queued on it - under one threadgroup in flight per core. The Oct 26 no-stream arm left the reading
  unchanged (3.10 vs 3.11), so it is not a count that excludes memory-stalled simdgroups; it says the chip keeps a small grid
  under-filled. Time per threadgroup-per-core is 9.7 us (= 160 sg-k-steps / X) from 16 per core up and cheaper below. Why a
  core with four threadgroups queued holds less than one is the mechanism to find; it is where 10-30% of a small-grid
  kernel's time lives, and the small-grid rows (projections at 5120 x 1024 and 5120 x 48, the drafter) are exactly the
  census rows no model has placed.

**Probe arms and five more kernels, each on its own pad ladder (2026-10-30 10:10-10:30, owner: "doing 1 and 2 first seems
obvious"; `smem-pad-q4_0_soa-{probe1,probe2,regpad16}/`, `smem-pad-{q6_K,q3_K,iq4_nl,iq3_s}_soa/`, `smem-pad-q8_0/`; the
probe arms on the prod binary like the baseline ladder, the five kernels on the branch binary via the shape hook).**

The probe arms on the q4_0 SoA tile, against its baseline ladder (t0 91 ns, X 15.95; times per pad step 0 / 4096 / 8192 /
12288 / 16384 / 24576 B):

| arm | pad-0 R | pad-0 time | time vs baseline at the five padded steps (R identical, 1.81 .. 0.51) | t0 | X |
|---|---|---|---|---|---|
| baseline | 3.12 | 309 us | - | 91 ns | 15.95 |
| PROBE=1 half the instructions (no dequant; same loads, same MMA) | 3.27 | 316 (+2%) | +9 / +11 / +21 / +22 / +24% | 114 ns (+25%) | 16.3 (+2%) |
| PROBE=2 no DRAM stream (same instructions, weights re-read from cache) | 3.10 | 283 (-8%) | -19 / -18 / -17 / -21 / -21% | 69 ns (-24%) | 17.15 (+7%) |
| REGPAD=16 (+16 live registers) | 2.75 | 338 (+9%) | -2 / 0 / -2 / -2 / -4% | 85 ns | 14.65 (fit compromise, see below) |

- **Halving the instructions lengthens the uncontended k-step by a quarter and leaves the ceiling where it was.** With the
  dequant ALU work removed, the same loads feed the same MMA 24% slower when nothing else is resident: the ALU instructions
  were filling the load-to-MMA latency, not costing time. At full residency the arm costs +2%: the ceiling (16.3 vs 15.95) does
  not see instruction count. Instruction issue is out as the ceiling, now by a ladder and not a single point.
- **The DRAM stream is 22 ns of the 91 ns chain and 7% of the ceiling.** Cached weights give t0 = 69 ns (the load-to-MMA chain
  through L1/L2) and X = 17.15. At production residency the arm is worth 8%, at low residency 21%: DRAM latency is mostly
  hidden by residency on this tile, and the ceiling is not DRAM.
- **REGPAD at equal residency is not slower - it is 0-4% faster at every padded step.** Its +9% at pad 0 is all residency
  (2.75 vs 3.12). But at R 2.75 it runs a 213 ns k-step where the baseline law gives 195 ns: the same R reached by registers
  instead of threadgroup memory is 9% slower per k-step. The fitted X = 14.65 is the compromise between the padded points (on
  the baseline curve) and that one. Same lesson as the grid: **t_step at a given R depends on how the R arose.**

The (t0, X) table, nine kernels of the one tile geometry (m=17408 k=5120 n=8, pad ladders, smooth-max within 1.6-4.7%):

| kernel | tile | regs | pad-0 R | t0 | X k-steps/us/core | executed instr / sg-k-step | X in instr/us/core | weight B / sg-k-step | X in KB/us/core | MIR load-use min |
|---|---|---|---|---|---|---|---|---|---|---|
| q4_0 SoA | SoA skinny | 54 | 3.12 | 91 | 15.95 | 127 | 2030 | 576 | 9.2 | 138 |
| q4_K SoA | generic | 65 | 2.91 | 150 | 15.35 | 95 | 1464 | 576 | 8.8 | 3 |
| iq4_nl SoA | generic | - | 2.83 | 146 | 13.80 | - | - | 576 | 8.0 | - |
| iq4_xs SoA | generic | 65 | 2.84 | 150 | 13.75 | 121 | 1663 | 544 | 7.5 | 8 |
| q5_K SoA | generic | 69 | 2.81 | 170 | 13.10 | 122 | 1594 | 704 | 9.2 | 6 |
| q3_K SoA | generic | 67 | 2.85 | 142 | 12.80 | 146 | 1871 | 440 | 5.6 | 44 |
| iq3_s SoA | generic | - | 2.78 | 166 | 11.95 | - | - | 440 | 5.3 | - |
| q6_K SoA (lm_head) | generic | 69 | 2.84 | 158 | 11.35 | 161 | 1822 | 840 | 9.5 | 4 |
| q8_0 | generic | 63 | 3.03 | 149 | 7.45 | ~204 (from the 5120x48 row, prologue included) | ~1517 | 1088 | 8.1 | 14 |

- **t0 is two values: 91 ns for the SoA tile, 142-170 ns for every generic-tile kernel**, whatever its instruction count (95-204),
  dependency depth (7-23) or ILP. With PROBE=2 saying the cached chain is 69 ns and DRAM adds 22 ns when the loads are
  consumed 138 instructions after issue, the generic tile's extra 50-80 ns is the DRAM latency it does not hide (load-use
  distance 3-44). **The t0 predictor is: ~70 ns of load-to-MMA chain, plus the fraction of DRAM latency the hot loop exposes,
  which the load-use distance sets.** The direct test is PROBE=2 on a generic-tile kernel (the knob is q4_0-only today).
- **X is not any instruction class.** No class count times X is constant across the seven kernels with MIR (threadgroup
  loads 111-212, other ALU 381-681, device loads 34-268 per us per core). Weight bytes times X is the tightest: 7.5-9.5 KB/us/core
  for seven kernels, but the two 3-bit formats sit at 5.3-5.6 and q8_0's generic tile reaches only 7.45 k-steps/us (its
  2x bytes per k-step, 8.1 KB/us). The ceiling scales with the weight stream through the core's load path at roughly 9 KB/us/core
  (180 GB/s chip-wide at full residency, cached or not), with the 3-bit formats paying more per byte. The load path
  (requests, not bytes: q3_K issues 12 device loads per hot block, iq3_s similar) is the candidate; a ladder on a format with
  the same bytes and a different load count would separate requests from bytes.

**The no-stream probe on the generic tile (2026-10-30 10:54-11:05; `GGML_MM_SKINNY_PROBE=2` ported to `kernel_mul_mm_skinny_t`
on the branch, f866c721e; ladders `smem-pad-{q4_K,q5_K,q3_K}_soa-probe2/`, same-binary control `smem-pad-q4_K_soa-branchbase/`
t0 154 X 15.6 vs the prod-binary 150 / 15.4).** The experiment that was to decide what t0 is a function of:

| kernel | t0 with the DRAM stream | t0 cached (PROBE=2) | exposed DRAM latency | uncontended k-step R=0.5, stream / cached | X stream / cached | pad-0 time |
|---|---|---|---|---|---|---|
| q4_0 SoA | 91 ns | 69 ns | 22 ns | 99 / 78 ns (-21%) | 15.95 / 17.15 | -8% |
| q4_K generic | 150-154 | 112 | 38-42 | 158 / 121 (-24%) | 15.4 / 15.1 | -7% |
| q5_K generic | 170 | 130 | 40 | 178 / 140 (-21%) | 13.1 / 13.6 | -10% |
| q3_K generic | 142 | 110 | 32 | 153 / 121 (-21%) | 12.8 / 12.8 | -6% |

**Outcome two.** The generic tile's cached chain is 110-130 ns, not 70: of the 50-80 ns between the SoA tile and the generic
tiles, 40-60 ns is the chain through the caches and only 10-20 ns is extra exposed DRAM latency. The dequant and staging
sequence of the generic tile is on the critical path. So t0 is NOT predicted by the load-use distance plus a shared chain; it
needs the critical-path latency of the k-step from the machine code, which means per-instruction latencies this tree does not
have (the profiler's stall column is where they would come from). Two facts the probe did settle: the exposed DRAM share is
a fifth of the uncontended k-step on all four kernels (21-24%, 22-42 ns), and the ceiling X does not move when the stream
leaves DRAM on any of them (now four kernels, two tiles). Within the generic cluster the cached chain spreads 110-130 ns and
no static feature in `dataset.json` orders it (q3_K: deepest dependency chain, most loads, fastest).

What this makes the model, honestly: **per kernel (t0, X) is a 2.5-minute ladder, not a formula.** t0 = 1.25 x the cached
chain, the cached chain is a property of the tile and format (69 ns SoA q4_0; 110-130 ns generic), and the ceiling is the
weight-stream load path. For a NEW kernel of a known tile the table gives t0 within +-10% before any measurement; for a new
tile one ladder calibrates it. That is where the first milestone ends.

**The t0 formula (2026-10-30 11:10-12:10; owner: "the t0 formula *is* the model"). Tools: `perf/agx-latency/` (bench.swift +
kernels.metal + latency.json), `perf/kstep-sim.py`, `perf/kstep-validate.py`; results `agx-latency.txt`, `kstep-validate.txt`.**

*Latency table.* Dependent-chain micro-kernels, one simdgroup, clocks warmed, ns per instruction (the chip constants):

| fma/add f32, f16 | int add/xor | int mul | shift / and / bfe | int<->half convert | L1 or threadgroup load | threadgroup store -> dependent load | L2 | DRAM (dependent chase) | MMA 8x8x8 f16->f32 | issue interval, one simdgroup | MMA issue |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.6-1.7 | 1.65 | 3.5 | 2.0 | 2.5 | 37 | 51 | 80-95 | 300 | 11.7 | 0.9 | 3.2 |

The threadgroup barrier costs nothing for one simdgroup beyond the store-to-load it orders. The MIR opcode numbers of each
chain come from translating the micro-kernels with `agx-nt-opt.py mir` (fma.f32 = 2212, add.f32 = 3312, f16 fma/mul = 820 /
884 / 798, cvt = 12107 / 10226, bfe/shift = 17165 / 442 / 443, iadd = 11082, MMA = 2884, barrier = 466; loads and stores by
their memory operand and address space, not by opcode).

*Simulator.* `kstep-sim.py` takes a census MIR join, picks the loop body (basic blocks executed as often as the hottest), builds
register dependencies from the operands (pairs and 16-bit halves), carries uses across iterations, makes threadgroup loads wait
for the iteration's earlier threadgroup stores, and issues one simdgroup in order: an instruction issues at max(previous issue +
its issue interval, operands ready), its result is ready one latency later. Device loads: the activation loads (the two
`<4 x s32>` from a bare 64-bit base, read by every threadgroup) hit L1; of the weight loads the first per iteration pays the
stream latency and the rest (same block) hit L1. Output: the steady-state iteration = one 64-wide k-step of one simdgroup.

*Validation against the single-threadgroup k-step* (the pad-24576 ladder point: one 29.7 KB threadgroup per core, 27.2 of
them per core in sequence, 80 k-steps; `kstep-validate.py`):

| kernel | sim cached | measured cached (PROBE=2) | err | sim stream (L = 200 ns) | measured stream | err | pure issue per k-step |
|---|---|---|---|---|---|---|---|
| q4_0 SoA | ~~337~~ 325 | 307 | ~~+10%~~ +6% | ~~410~~ 398 | 390 | ~~+5%~~ +2% | ~~242~~ 205 ns |
| q4_K | ~~504~~ 493 | 482 | ~~+5%~~ +2% | ~~667~~ 656 | 636 | ~~+5%~~ +3% | ~~254~~ 217 |
| q5_K | ~~599~~ 587 | 560 | ~~+7%~~ +5% | ~~762~~ 750 | 710 | ~~+7%~~ +6% | ~~352~~ 315 |
| q3_K | ~~469~~ 458 | 492 | ~~-5%~~ -7% | ~~632~~ 620 | 626 | ~~+1%~~ -1% | ~~327~~ 290 |
| iq4_xs | ~~423~~ 412 | (485, 12:40) | -15% | ~~586~~ 575 | 650 | ~~-10%~~ -12% | ~~252~~ 215 |
| q6_K | ~~490~~ 478 | (510) | -6% | ~~653~~ 641 | 661 | ~~-1%~~ -3% | ~~323~~ 286 |
| q8_0 (join from the 5120x48 row) | ~~374~~ 362 | (443) | -18% | ~~537~~ 525 | 627 | ~~-14%~~ -16% | ~~218~~ 181 |

(Struck values: the 12:10 table, which priced an MMA at 3.2 ns of issue. The evening's clean MMA probes put the back-to-back MMA
interval at 11.7 ns and showed the 3.2 came from a folded probe; the re-score prices an MMA at one issue slot, which is what
the measured k-steps support - see "Where the mul_mm tile's three quarters went" below, and `kstep-validate.txt` for both rules.)

**The cached chain is predicted from the machine code within 10% on all four probed kernels with nothing fitted**: table
latencies, in-order issue, the dependency graph. The weight stream needs one chip constant, an effective latency of 200 ns
(the dependent chase measures 300; a streaming slice gets some overlap), and with it seven kernels land within 14%, six within
10%. This is t0 as a function of the code. It also says what the chain is made of: pure issue is 60-75% of the k-step (~~the
MMAs at 3.2 ns each are 51 of it~~ the 16 MMAs are 14 of it at one slot each; what the matrix pipe costs the simdgroup beyond
that is the evening's open question), the rest is the load-to-use wait and the store-to-load through threadgroup memory. The
generic tile's 110-130 ns "cached chain" over the SoA tile's 69 is, in these terms, 12-110 more instructions to issue plus
a dequant sequence that waits on its loads instead of hiding them.

*Six cached points (12:40; owner asked whether the simulator's error rose with bits on the first three: q3_K -5%, q4_K +5%,
q5_K +7%).* PROBE=2 ladders added for iq4_xs, q6_K, q8_0 (`smem-pad-{iq4_xs_soa,q6_K_soa,q8_0}-probe2/`; cached t0 / X:
108 / 13.3, 117 / 13.0, 105 / 14.5 - q8_0's ceiling doubles from 7.45 when the stream leaves DRAM, the load-path cap in person).
Cached k-step, simulator vs measured, by bits per weight: q3_K (3.4) -5%, iq4_xs (4.25) -13%, q4_K (4.5) +4%, q5_K (5.5) +7%,
q6_K (6.6) -4%, q8_0 (8.5) -16%. **No trend with bits**; the two ladder repeats agree to 0.1%, so the errors are structural
and kernel-specific. The two misses: iq4_xs under-predicted 13% both cached and streamed - its dequant gathers from a
threadgroup-memory lookup table (32 `s32` loads per iteration, lane-indexed), which the simulator prices as plain 37 ns loads
and which bank conflicts would make slower (a gather micro-kernel would price it); q8_0 under-predicted 16% from a join taken
on the 5120x48 census row (two threadgroups; rejoin at 17408x5120 before reading anything into it). The four other generic
kernels and the SoA tile sit within -5..+10%.

*What the simulator says about the ceiling.* If a core issues from four simdgroups at once (four 32-lane pipes), the per-core
ceiling in k-steps/us is 4 / (issue time per k-step), capped by the load path:

| kernel | issue per k-step | 4 ports / issue | 9 KB/us/core / weight bytes | X predicted | X measured (ladder) | err |
|---|---|---|---|---|---|---|
| q4_0 SoA | 242 ns | 16.5 | 15.6 | 15.6 | 15.95 | -2% |
| q4_K | 254 | 15.8 | 15.6 | 15.6 | 15.35 | +2% |
| q5_K | 352 | 11.4 | 12.8 | 11.4 | 13.10 | -13% |
| q3_K | 327 | 12.2 | 20.5 | 12.2 | 12.80 | -4% |
| iq4_xs | 252 | 15.9 | 16.5 | 15.9 | 13.75 | +15% |
| q6_K | 323 | 12.4 | 10.7 | 10.7 | 11.35 | -6% |
| q8_0 | 218 | 18.4 | 8.3 | 8.3 | 7.45 | +11% |

Two chip constants (four issue ports at 0.9 ns, a load path of ~9 KB/us/core of weight bytes) place the ceiling of seven
kernels within 15%, no per-kernel fit. It also explains the two probe arms that looked contradictory: halving q4_0's
instructions did not move X because q4_0 sits on the load-path cap, not the issue cap; caching the stream raised X 7% because
the load path fills faster from L2. The four-port figure is inferred from the fit, not measured: a micro-kernel with 2, 4, 8
simdgroups per threadgroup would measure it directly.

*Dual issue and the core's ports (13:00, owner: "the dual issue question had some implications, so let's settle that";
`agx-dual-issue.txt`, kernels `ctl_*`, `dual_*`, `mma4_*` in `perf/agx-latency/kernels.metal`).* Throughput-bound chains (4 or
8 independent) of two classes interleaved in ONE simdgroup, against 8 chains of one class:

| one simdgroup | ns per iteration | reading |
|---|---|---|
| 8 x f32 fma (64 ops) | 48.8 | 0.76 ns per instruction |
| 8 x f16 fma (64) | 48.8 | same pipe rate |
| 4 f32 + 4 f16 (32 + 32) | 49.4 | = the 64-op control: **no FP32+FP16 dual issue** |
| 4 f32 + 4 int (32 + 64 int ops) | 41.8 | = 28.5 + 15.8 (each alone): **no FP32+INT dual issue** |
| 4 f16 + 4 int | 42.5 | same |
| ~~32 MMA~~ 8 MMA + 128 f32 fma | 180.0 | vs 105.8 + 89.4 alone: ~~**MMA and ALU do not overlap** (8%)~~ RETRACTED (evening): the "32 MMA" probe held 8 (the compiler folded four identical accumulator chains into one), and its 105.8 is a dependent chain of 8 at 13 ns - see below |

A simdgroup issues one instruction at a time whatever its class, MMA included: the simulator's in-order single-issue assumption
is right. (The int chain, shift+xor, ran at 0.25 ns per op - half the FP rate - so either the pair fused or the integer pipe
issues faster from one simdgroup; unresolved, and immaterial to the loops, whose int work is a minority.)

Then the same kernels with 1, 2, 4, 8, 16, 32 simdgroups in one threadgroup (one core):

| simdgroups per core | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| f32 fma, core throughput (sg-instr/ns) | 1.12 | 2.25 | 4.5 | 5.4 | 5.8 | 6.0 |
| f16 fma | 1.3 | - | 5.2 | 5.8 | 6.05 | - |
| f32 + f16 mixed streams | 1.3 | - | 5.2 | 6.85 | **7.7** | - |
| ~~MMA (8x8x8 half -> float), MMA/ns~~ (folded probe, 4x too high) | ~~0.30~~ | - | ~~1.21~~ | ~~1.41~~ | ~~1.49~~ | - |
| MMA, clean probe (evening: `mma16_regs`, 16 distinct products from operands loaded once) | 0.086 | - | 0.34 | 0.37 | **0.38** | - |
| ~~32 MMA + 128 fma per iteration~~ (folded) | - | - | - | - | ~~0.77 MMA/ns + 3.07 fma/ns~~ | - |

- **Four simdgroups run at full single-simdgroup speed; the core saturates at 6.0 scalar instructions/ns for one class.** At
  1.5 GHz that is four instructions per clock = 128 lanes: the four ports the ceiling fit inferred are real, and a port issues
  one instruction per clock while a single simdgroup manages one per ~1.2 clocks (0.76-0.89 ns). Two simdgroups per port
  saturate it.
- **FP32 and FP16 are separate pipes behind the ports.** Mixed streams from different simdgroups reach 7.7/ns against 6.0 for
  either class alone: the 6.0 is a pipe limit, and the port/issue limit is above 7.7. Dequant-heavy loops that mix FP16
  converts with FP32 accumulation get some of this at residency; the ceiling model does not yet account for it.
- ~~**MMA shares the ports and costs four slots.** 1.49 MMA/ns per core = one 8x8x8 per clock; the mixed stream's shares sum
  to 103% (52% of MMA capacity + 51% of scalar), so the two compete for the same issue resource, one MMA = four scalar slots -
  the 3.2 ns single-simdgroup MMA issue is the port's four clocks.~~ RETRACTED the same day (evening): the MMA probes
  (`mma_f16_indep4_u16`, `mma4_u8`, `mma4_f32x16_u8`) had four accumulator chains with identical inputs and the compiler
  folded them into one - 8 MMAs per iteration where 32 were counted, so every MMA figure above was 4x too good. Measured
  cleanly (operands loaded once before the loop, 16 distinct products): **one MMA costs a port 16 clocks (10.5-10.7 ns), the
  core does 0.38 MMA/ns, and one simdgroup starts back-to-back MMAs 11.7 ns apart.** An 8x8x8 MMA is 512 lane-FMAs = 16 per
  lane: it runs at the FMA lanes' rate, i.e. this GPU has no matrix unit (consistent with Apple first adding one in the M5).
- ~~**The MMA pipe is far above what any tile reaches.** 1.49 MMA/ns/core x 1024 flop x 20 cores = 30 TFLOPS of half->float
  matrix work, against the 7 TFLOPS the mul_mm prefill tiles sit at. The "MMA roof" the mm rows were scored against is the
  best kernel, not the hardware: the prefill tiles are issue-, stage- and load-bound at a quarter of the matrix pipe. That
  reopens the mm family (95% of a roof that is itself 25% of the pipe).~~ RETRACTED: 0.38 MMA/ns/core x 1024 x 20 = 7.8 TFLOPS,
  the same number as the FP32 FMA roof (6.0 instr/ns x 32 lanes x 2 x 20 = 7.7), and the mul_mm acch n64 tile runs at 7.54
  isolated: **the tiles are at 97-98% of the hardware's matrix rate**. The mm family stays closed by the roof. Section below.

For the ceiling model the refinement is: per k-step, slots per pipe (FP32-pipe instructions, FP16-pipe instructions, MMA at
~~four~~ **sixteen** slots on the FP16 pipe, loads on the load path), ceiling = min over the binding pipe of 4 per clock, and the
load path - instead of one undifferentiated issue sum. Not yet done; the one-sum version placed seven kernels within 15%. For
the skinny tiles the MMA term is not binding (16 MMAs x 10.6 ns per simdgroup k-step -> 23.6 k-steps/us/core against the
load path's 15.6); for the mul_mm tiles it is the whole story.

*What R was.* At pad 24576 the core holds exactly one threadgroup (two simdgroups) and the counter reads 0.51: the APS "inflight"
value is about a quarter of the resident simdgroups, so the t0 = 91 ns and X of the earlier sections are the physical 390 ns
per threadgroup k-step and 4 simdgroups per core seen through that proxy. Nothing above changes; the physical model is cleaner:
T = threadgroups per core x k-steps x t_TG(resident) with t_TG(1) from the simulator, and the contention curve from how
several resident simdgroups share four issue ports and the load path - which the same simulator can produce by running N
instruction streams against shared ports.

*Where the mul_mm tile's three quarters went (evening; owner: "now I can't wait to see where the other 3/4 go";
`agx-mm-units.txt`, `mm-isolated.txt`, `perf/agx-latency/agx-mm-*-m4pro-2026-10-30.txt`).* Nowhere: there were no three
quarters. The chase ran like this. The `kernel_mul_mm_acch_n64_q4_0_f16` tile (64x64 output per threadgroup, 32-wide k per
iteration, 4 simdgroups; per simdgroup-iteration 64 MMAs, 32 `simdgroup_load`s of 8x8 half tiles from threadgroup memory,
16 scattered 2-byte staging stores + 2 vector stores, ~100 dequant ALU ops, two threadgroup barriers) runs its census join
through the simulator at 310 ns per simdgroup-iteration - but its MMA is opcode 860 (half accumulate), which the table did not
have, so it was priced as a 1.6 ns FP16 op. Unit costs were then measured one at a time (one simdgroup, then 1-16 simdgroups
per core; ns):

| unit (probe) | one simdgroup | per port at 4 simdgroups per port | note |
|---|---|---|---|
| MMA half->half 860, dependent chain (`mma_h_u16`) | 11.7 latency | | same as half->float |
| MMA, 16 distinct products, operands in registers (`mma16_regs_u16`) | **11.7 per MMA** back-to-back | **10.5** | half->float (`mmaf16_regs`): 11.9 / 10.7 |
| 8 tile loads + 16 MMAs, the tile's 8-wide k sub-step (`substep_h_u16`) | 257 | 191 (= 16 x 11.9) | MMA-bound at 2 simdgroups per port already |
| tile load -> ALU use (`ld1_te1`) / -> MMA use (`ld1_mma1`) | 58 / ~72 latency | | 2-3 ns per extra load; core >= 1.4 tile loads/ns |
| scattered 2-byte staging store, the tile's exact pattern (`tst16_u16`) | 3.3 each | 0.7 each (1.44/ns/core) | a 16-byte vector store: 11.7 / 1.25 |
| threadgroup barrier with 4 simdgroups in lockstep (`barrier_u16` at 128 threads) | +25 per barrier | | +30 at 8, +37 at 16 simdgroups |
| 16 MMAs + 64 FP32 FMAs (`mma16_f32x64`) | 223 = 15 x 11.7 + 64 x 0.76 | 749 vs 675 + 170 apart | at the core 56% of the FMAs hide under the MMAs |
| 16 MMAs + 64 FP16 FMAs | 223 | 833 vs 844 apart | additive: FP16 FMAs and MMAs share a pipe |
| 16 MMAs + 64 INT ops | 200 vs 219 apart | 694 vs 767 apart | INT hides 59% in the simdgroup, 79% at the core |
| 16 MMAs + 32 tile loads | 301 vs 332 apart | 802 vs 1078 apart | loads hide 21% / 68% |

The first probe of the set (`mma_h_indep4_u32`, the half->half copy of the morning's `mma_f16_indep4_u16`) gave the morning's
3.3 ns per MMA again, and `mma4_h_ctl_u4` - four MMAs on one register pair - ran at 25 ns per iteration with ONE MMA in its
machine code: the compiler had folded four accumulators with identical inputs (same a, same b, all zero) into one chain. The
morning's MMA probes have the same shape, and their MIR shows 8 MMAs per iteration where 32 were counted (checked for all four).
With operands loaded once before the loop and 16 distinct products nothing folds, and the number is 11.7 ns between
back-to-back MMAs from one simdgroup, 10.5 ns per MMA per port - **16 clocks at 1.5 GHz, one MMA = 512 lane-FMAs = 16 FMA
slots per lane. The matrix work runs on the FMA lanes; the MMA roof is the FMA roof, 7.7-7.8 TFLOPS.**

The tile against that roof: in the census graph 11994 us per call = 689 ns per threadgroup-iteration per core (isolated:
12107 us, 7.54 TFLOPS; the f32-accumulate n64 tile 7.15, the acch n32 tile 7.35). One threadgroup-iteration is four
simdgroup-iterations on four ports, 64 MMAs each: 64 x 10.5-10.7 = 672-685 ns of the port's MMA capacity against 689 measured.
**The acch n64 tile is at 97-99% of the matrix rate. Everything else in its iteration - the 32 tile loads, 18 stores,
~100 dequant instructions, two barriers - hides under the MMAs at the core level** (the mixed probes above say how: FP32 and
INT work from other simdgroups overlaps the pipe, the dequant is FP32 + bitfield + convert). The single-simdgroup chain (the
simulator says 955 ns per iteration with the 11.7 spacing enforced: 659 of it MMA-to-MMA, the rest the once-per-sub-step tile
load latency of ~60-70 ns exposed because the sub-step's loads sit behind the previous sub-step's MMAs in program order) is
hidden by the 3.3 resident threadgroups per core. So: the mm family is not reopened. Its rows sit on the hardware, the
remaining 1-3% are not worth a tile, and the only lever that could move an mm row is fewer MMAs (a different accumulation
shape or a sparse/skipped block), not a better schedule.

Two things this changes for the model. (a) *The MMA rule in the simulator.* Measured: an MMA holds the simdgroup's matrix pipe
11.7 ns and the FP16 pipe with it; FP32, INT and load instructions issue beside it to a varying degree (26%, 59%, 21% hidden
in one simdgroup when placed after a 16-MMA group - the compiler groups MMAs and drops `simdgroup_barrier(mem_none)` fences,
so an interleaved program order could not be forced). Enforcing the 11.7 spacing in program order over-predicts the skinny
k-steps by 16-27% on q4_0/q4_K/q5_K (their 16 MMAs are grouped at the end of the k-step and the measured k-step, 307 ns for
230 instructions, is below 16 x 11.7 + the rest); pricing an MMA at one issue slot lands within 7% on five of seven (the table
above, re-scored). The one-slot rule is the default (`latency.json` mma_pipe 0, `--mma-pipe 11.7` enforces the spacing;
`kstep-validate.txt` carries both); how a real tile overlaps its MMA group with the next k-step's dequant is the open
mechanism, and it is the next thing a per-instruction probe of a real tile should settle. (b) *The harness has a trap.*
Independent chains must differ in their inputs or the compiler folds them; the dependent-chain latencies and the ALU
dual-issue probes (distinct initial values per chain) were not affected, every MMA throughput number from the morning was.
The folded kernels stay in `kernels.metal` marked as such.

*The class matrix: what runs beside what on a core (night; owner: "it is precisely the kind of mixed execution I was
looking for" / "you have the machine"; `mix-matrix*.txt`, `op-costs*.txt`, `pipe-ceiling.txt`; tools `perf/agx-latency/mix-matrix.py`,
`mir-check.py`, `perf/pipe-ceiling.py`).* Nine instruction classes, each as a loop body on its own simdgroups; pure runs with every
simdgroup of one threadgroup on one class (4, 8, 16 per core), mixed runs with half the simdgroups on class A and half on B.
Two things had to be fixed before the numbers meant anything, and both are now tooling:

- **The port is picked by simdgroup index.** The first split (even simdgroups A, odd B) made every MMA pair come out at the
  16-simdgroup pure-MMA time: 16 MMAs on the even half alone = 673 ns, on the (sg & 4) half = 347. Even/odd lands one class on
  two of the four ports. The matrix uses (sg & 4).
- **Three class bodies were not what their names said** (owner: "are you double checking the compiler output?"). The shift/xor
  integer chain folded algebraically to 21 ops of 128 (the same fold made this morning's "int issues at 0.25 ns" anomaly);
  consuming one half of a tile through `thread_elements()[0]` made the compiler replace the 128-byte tile load with a 2-byte
  load (so the earlier "1.4 tile loads/ns" was a 2-byte-load figure; the MMA-fed tile loads were real); `float(half(v))` became
  one round op, not the dequant's convert. `mir-check.py <kernels.metal> <kernel>...` now prints every loop body's opcode
  histogram from the backend MIR, and every probe below was checked with it before it was timed.

Pure costs (ns of port time per instruction at four simdgroups per port; the single-simdgroup issue interval in brackets):

| class / opcode | port cost | clocks | note |
|---|---|---|---|
| f32 fma (2212), f16 fma (820), f16 mul (884), f32->half (1038) | 0.67 | 1 | |
| int add / and / select (11082, 443, 12300) | 0.72-0.78 | ~1.1 | shl by an immediate folds into the add's operand shifter for free |
| shift, standalone (442, 17168) | ~1.3 | ~2 | inferred from the 96-op int class (0.9 average); not probed alone - the compiler keeps absorbing it |
| **int->float, int->half, half->int, float->int (12104/12107/12108/10226/10225)** | **2.4-2.6** | **3.5-4** | a quarter-rate path; one simdgroup alone issues them at 1.3-1.5 (2 clocks) |
| **bitfield extract (17165/17166)** | **2.33** | **3.5** | same path |
| MMA (860, 2884) | 10.6 | 16 | |
| 8x8 half tile load from threadgroup memory (13201) | 2.6 | 4 | |
| 2-byte threadgroup store (14161) / 16-byte (14245) | 2.8 / 5.0 | 4 / 7.5 | |
| 1-byte table gather, 16-byte table (13519) | 0.8 at the port | 1.2 | 37 ns per step in the chain: iq4 lookups cost latency, not throughput |
| 16-byte coalesced device load | latency-bound | | one core streams 37 KB/us from DRAM alone (26 at 16 simdgroups), 70 from L2, 130-220 from L1 |

The last line relocates a constant: the skinny ceiling's 9 KB/us/core (180 GB/s over 20 cores, 66% of DRAM peak) is the
chip's DRAM share, not a per-core path; a core alone pulls four times that.

Mixed pairs, one simdgroup of each class per port (4 + 4; cell = share of the smaller class's time that disappeared):

| | f32 | f16 | int | round | deq | tile ld | tg st | mma | dev ld |
|---|---|---|---|---|---|---|---|---|---|
| f32 | - | 0.98 | 0.80 | **0.18** | 0.95 | 0.78 | 0.97 | 0.57 | 1.00 |
| f16 | | - | 0.95 | 0.98 | 0.40 | 0.76 | 0.82 | **0.21** | 0.99 |
| int | | | - | 0.98 | **0.15** | 0.78 | 0.95 | 0.97 | 1.01 |
| round-to-half | | | | - | 0.97 | 0.90 | 1.00 | 0.71 | 0.81 |
| deq (cvt, hmul, cvt, and) | | | | | - | 0.68 | 0.99 | 0.90 | 1.00 |
| tile load | | | | | | - | 0.90 | 0.94 | 0.96 |
| tg store | | | | | | | - | 0.97 | 0.94 |
| mma | | | | | | | | - | 1.01 |

So the pipes behind a port are: **FP32** (f32 math and the float->half round), **FP16** (f16 math and the MMA), **INT** (integer
ops, converts and bitfield extracts - deq hides only 15% against int and 95% against f32), tile loads, threadgroup stores, device
loads; classes on different pipes hide 76-100% of each other, the leakage being the port's own issue (which exceeds one per
clock: f32 + f16 from two simdgroups reach 1.75 per clock). f32 against MMA hides only 57%: the MMA takes something from the
FP32 side too. The design rules this gives for a dequant-plus-MMA tile: converts and bit extracts are the expensive instructions
(four clocks each, on the pipe that nothing else needs), FP16 math competes with the MMAs, FP32 and integer work does not.

*Per-pipe ceiling* (`pipe-ceiling.py --skinny`: per simdgroup k-step, port time per pipe from the join with the costs above;
X = min(4 ports / the longest pipe, 9 KB/us/core / weight bytes)):

| kernel | FP32 | FP16+MMA | INT (int / shift / cvt / bfe) | tile ld | tg st | binding | X pred | X meas | err |
|---|---|---|---|---|---|---|---|---|---|
| q4_0 SoA | 5 | 212 | 169 (24 / 12 / 32 / 24) | 62 | 34 | stream | 15.6 | 15.95 | -2% |
| q4_K | 33 | 170 | 158 (66 / 16 / 34 / 2) | 62 | 34 | stream | 15.6 | 15.35 | +2% |
| q5_K | 32 | 170 | 255 (162 / 18 / 34 / 13) | 62 | 34 | stream (INT 15.7) | 12.8 | 13.10 | -2% |
| q3_K | 29 | 170 | 240 (126 / 35 / 36 / 6) | 62 | 34 | INT | 16.7 | 12.80 | **+30%** |
| iq4_xs | 27 | 170 | 149 (85 / 17 / 1 / 27) | 62 | 34 | stream | 16.5 | 13.75 | **+20%** |
| q6_K | 28 | 170 | 301 (101 / 24 / 34 / 48) | 62 | 34 | stream (INT 13.3) | 10.7 | 11.35 | -6% |
| q8_0 | 27 | 170 | 136 (34 / 21 / 32 / 2) | 62 | 34 | stream | 8.3 | 7.45 | +11% |

Five of seven within 6%, with the converts and extracts now the second-largest pipe on every kernel and the binding one on
q5_K/q6_K if the stream were not. The two misses are the kernels whose measured ceiling sits between the longest pipe and the
sum of all pipes (q3_K: pipes 240/170/62/34/29, measured 312 ns of port time per k-step; iq4_xs: 170/149/62/34/27, measured
291): some cross-pipe serialization the pair matrix (76-100% hidden) does not show at this scale, or an opcode still mispriced
(q3_K's 33 standalone shifts are the inferred 1.3; its 32 selects measured one clock, so not those). That is the open item of
this section, and the N-stream simulator with per-pipe occupancy is the tool that would show which.

*The contention curve, first attempt (small hours of 10-31; owner: "do that, since that has direct bearing on our model";
`nstream-sim.txt`, tools `perf/nstream-sim.py`, `perf/agx-pipes.py`).* The pad ladders already hold the target: t_step on the ladder
is a throughput per threadgroup, so t_step x resident threadgroups (4R/2) is each simdgroup's own k-step at 1, 2, 3, 4
simdgroups per port (pad 24576 -> 12288 -> 4096 -> 0 and the ceiling 4000/X):

| per-simdgroup k-step, ns | 1 per port | 2 | 3 | 4 (= ceiling) | binding at 4 |
|---|---|---|---|---|---|
| q4_0 SoA | 396 | 596 | 887 | 1003 | DRAM share |
| q4_K | 633 | 747 | 1000 | 1042 | DRAM share |
| q5_K | 712 | 855 | 1126 | 1221 | DRAM share (INT pipe 15.7 just above) |
| q3_K | 614 | 771 | 1106 | 1250 | **neither: pipes allow 16.7** |
| iq4_xs | 643 | 782 | 1062 | 1164 | **neither: pipes allow 16.5** |
| q6_K | 670 | 880 | 1204 | 1410 | DRAM share |

A lone simdgroup is unaffected by one neighbour on another port; two per port cost 15-50%; four per port cost 1.6-2.1x.
`nstream-sim.py` runs N in-order streams per port on four ports against the per-port pipes, a core-wide convert unit and the
latency table (shape: event-driven, earliest-ready-first, ~150 lines). Base settings reproduce N = 1 within +3..+25% (too slow:
a lone stream should not pay the port's pipe occupancies) and N = 2 within 10%, and for the DRAM-bound kernels the measured
N = 3, 4 points are the stream term, which the simulator does not contain. For q3_K and iq4_xs it predicts 18 and 22
k-steps/us against 12.8 and 13.75: **the real core overlaps about 1.7 pipes where the simulator overlaps 2.4.** One knob
reproduces q3_K's whole curve (a port issue slot of 0.9 ns = one instruction per 1.35 clocks: 734/764/973/1249), but the same
knob breaks q4_0 and the direct probe refutes it: a single stream alternating FP32 and three integer pipes with back-to-back
dependencies (`mixdep_u128`) issues at 1.1 instructions per clock per port at four simdgroups, INT-pipe-bound exactly as the
costs say. Also ruled out along the way, each by a probe: instruction fetch (8-byte FMAs issue at one per clock like 6-byte ones),
register count (FMA streams are flat from 24 to 80 live registers; the compiler spills at 96, and a spilled loop is 2.4x slower
per instruction - the skinny tiles sit at 54-69 registers, no spill), selects (one clock), the lookup gather (one clock at the
port). Two findings that stay: **the convert/bitfield unit is one per core** (the single-opcode probes slow from one simdgroup to
four when each has its own port, no other class does), and the per-port pipe view and the core-wide view give the same
ceiling (4 x 1/2.5 = 1/0.63 ns), so `pipe-ceiling.py` stands.

What is left as the mechanism for q3_K/iq4_xs: the two things the simulator does not model and the probes have not isolated -
threadgroup memory under load (24 tile loads + 12 staging stores per k-step per simdgroup, 16 simdgroups, the load unit's
core capacity measured at 1.23 tile loads/ns with latency growing from 37 to ~130 ns under 16 streams; the stores' bank pattern
on the skinny tile is not the mul_mm one that was probed) and the two per-k-step barriers between a threadgroup's two
simdgroups, which sit on different ports and so wait on each other's port load. Both are probe-able; both are tomorrow's.

*Both probed (owner: "probe away"; `barrier-probe-q3_K.txt`, `op-costs.txt` tldS/tldC/tstA/tstB, `nstream-sim.txt` second block).*
- **Threadgroup memory under the skinny tile's own patterns.** Its A tiles are row-major with a 128-byte row stride, so a tile load
  touches 8 rows in one bank group; its A staging is 8 half4 stores per lane at a 64-byte lane stride. Measured at 16 simdgroups:
  the strided tile loads cost 18% more than contiguous ones (core capacity 1.11 vs 1.32 loads/ns, both slow from 1 to 4
  simdgroups on separate ports - the threadgroup-memory unit is also core-wide), the A stores 3.9 ns each core-wide (2x the
  mul_mm pattern), the scalar B stores 1.2. Per round of 16 k-steps that is ~750 ns of a unit that has 1250 available: 60% busy,
  not binding. With the unit in the simulator (`--tgmem-core`) q3_K at four per port moves from 888 to 883 ns.
- **The two per-k-step barriers.** A probe arm (`GGML_MM_SKINNY_PROBE=3`, function constant, barriers skipped, wrong results,
  valid timing) on the q3_K pad ladder: 421.5 -> 393.9 us at pad 0 (3 per port), 464.4 -> 425.4 at pad 4096, 684.0 -> 646.2 at
  pad 12288. **Barriers cost 5.5-8.5% of the k-step at every residency** - real, part of the model now, and not the gap.

Where the gap stands after both: at three per port (the ladder's pad-0 point, 11.4 resident simdgroups) the simulator with
every measured unit is 6% low on q4_0 SoA and 23-33% low on the four ud tiles (q4_K 1000 vs 768, q5_K 1126 vs 869, q3_K 1106
vs 764, iq4_xs 1062 vs 713); barriers account for ~7 of those points. The ud tiles differ from the q4_0 SoA tile in the ~100
extra dequant instructions and in dequantizing the NEXT k-step into registers before the MMA loop (a long live range); the
mechanism that turns that into 20% more contention than the pipes, the convert unit, the memory unit and the barriers together
is the open item. It is not a per-port issue rate, fetch, registers, selects, gathers, strided loads or the barriers - each of
those now has a number. ~~Next: the per-instruction profiler on a real tile at three per port.~~ DONE below (evening): the
profiler says the simdgroups wait on operands 15% of the time at the ceiling and are ready-not-issued 85%; a deletion ladder
says no single part of the k-step is the bottleneck there (the whole dequant deleted = +6%).

*The per-instruction profiler on the real tiles at four residencies, then a deletion ladder (evening of 10-31; owner: "why not
build the next instrument then?"; tools `perf/run-profile-pads.sh`, `perf/stall-sites.py`, `perf/stall-diff.py`,
`nstream-sim.py` wait split; results `profile-pads-{q3_K_soa,q4_0_soa}/`, `stall-sites-pads.txt`, `stall-diff.txt`,
`q3k-select-ab/`, `del-ladder-q3_K/`, `del-ladder-q3_K-mir.txt`, `op-costs-q3chain.txt`).*

**The instrument.** `run-profile-pads.sh` runs the census row pipeline (capture, headless replay, per-instruction profile,
machine-IR join) on one skinny tile at chosen `GGML_MM_SKINNY_SMEM_PAD` values; the join needed the probe/regpad function
constants added to the translator map (`agx-cost-dataset.py`, the pipeline names carry `_probe=N_rp=N` since Oct 26, and the
offline instantiation without them was a different binary: "profile does not match this binary at 347 offsets").
`stall-sites.py` charges each hot-loop instruction's measured stall (`cost2`) to its pipe and to the pipe of the instruction
that produced its operands; `stall-diff.py` aligns two joins of the same binary by offset and prints what moved. The
simulator now prints, per stream iteration, the time waiting on operands, on its own unit spacing, blocked by a busy port or
pipe, and issuing. Both tiles were profiled at pads 24576 / 12288 / 4096 / 0 (the ladder's four points; the inflight counter
reads 0.49 / 0.98 / 1.81 / 2.85 active simdgroups per core for q3_K and the same within 10% for every skinny kernel, so a pad
is the same residency on every tile).

**What the profiler's split is.** The stall column is the only measured one (`cost` is a static table); at the lone-simdgroup
point the non-stall remainder equals the instruction count times one clock (q3_K 217 ns for 322 instructions = 0.67 ns each;
q4_0 173 ns for 228 = 0.76 = the simulator's issue interval), so stall = the simdgroup waiting on operands, non-stall = ready
or issuing. The split by pad:

| per-sg k-step (ns, the ladder's scaling) | q3_K stall % -> ns | q3_K non-stall ns | q4_0 SoA stall % -> ns | q4_0 non-stall ns |
|---|---|---|---|---|
| pad 24576: 614 / 396 | 64.6% -> 397 | 217 | 56.4% -> 223 | 173 |
| pad 12288: 771 / 596 | 41.6% -> 321 | 450 | 30.8% -> 184 | 412 |
| pad 4096: 1106 / 887 | 21.0% -> 232 | 874 | 12.6% -> 112 | 775 |
| pad 0: 1250 / 1003 | 14.9% -> 186 | 1064 | 8.7% -> 87 | 916 |

The operand wait SHRINKS with residency (397 -> 186 ns: a neighbour's issue hides the latency) while the ready-not-issued time
grows five-fold. The simulator at the lone point matches the split (q3_K operand wait 404 + own-unit 25 vs 397 measured; q4_0
271 + 24 vs 223 - its latencies are ~20% long on q4_0) and at pad 0 it has the stream blocked by a port or pipe for only 212
ns against the ~850 the profiler shows: the real port refuses a ready simdgroup four times more than the modelled pipes do.
The sites that still stall at pad 0 are the load consumers (the f32->half round three instructions after the activation
load, the `and` 44 instructions after a weight gather), the first MMA after the tile loads, and the loop-end branch (1.5%;
10% when alone - the barrier pair); nothing new.

**Opcode 12288 refuted, and a second count-is-free result.** The q3_K hot loop has 32 instructions no probe had priced: the
dequant's bit-test select `(hi >> i) & 1 ? 0 : 4` compiled to opcode 12288 with a uniform-register operand (10 B); the other
three gap tiles have 34-47 uniform-operand instructions per k-step where q4_0 SoA, q6_K and q8_0 have 3-5 (an `and` with a
uniform mask on q4_K, the LUT gather's uniform base on iq4_xs). Standalone probes of the select compile to shifts and adds, not
to 12288 (`op_bsel`, `op_q3chain` in `kernels.metal`: bodies checked, 1.0-1.2 clocks per instruction, uninformative). The
real kernel A/B: the same integer by arithmetic (`+ (bit << 2) - 4`) removes all 32 selects and adds 60 instructions to the
250-instruction dequant block (12591/11079/17165/442; translator-verified); the pad ladder is flat at every point (pad 0 443.8
vs 441.8 us, pad 24576 1466 vs 1468; q3_K mul_mv at widths 1 and 4 within 1.5%). So the select costs nothing special, and
**24% more instructions per k-step cost nothing at the ceiling**: the port is not what saturates (the same reading as the Oct 26
halved-instruction probe).

**The deletion ladder (`GGML_MM_SKINNY_PROBE=4..8` on the generic tile, function-constant arms, wrong results, valid timing;
static deltas translator-verified in `del-ladder-q3_K-mir.txt`).** Arms: 4 no MMA (the loaded tiles consumed by one f16 add
per element: -16 MMA +48 FP16); 5 no tile loads (the first slice's tiles kept in registers; NOT clean: +114 static
instructions of re-materialisation around the branch); 6 no dequant (raw bytes as the half tiles from one 16-B load per
thread per slice pair: -399 instructions, all 70 converts, 61 shifts, 178 int, 70 f32, 12 of 16 device loads; the byte stream
stays ~1 KB per threadgroup k-step vs the real 880 B); 7 no A staging stores (first form dropped 3/4 of the dequant with
them - the compiler only kept what one consumed element needed; fixed form consumes all 32 elements, +32 f16 adds); 8 no B
staging (-8 stores, -2 loads, -8 rounds, -33 int). q3_K at 17408x5120 n=8, 2 interleaved reps:

| arm | pad 0 (ceiling) | pad 4096 | pad 24576 (lone) |
|---|---|---|---|
| full | 412 us | 461 us | 1362 us |
| cached weights (2) | -4.2% | -10.1% | -21.7% |
| no barriers (3) | -5.2% | -7.7% | -13.0% |
| no MMA (4) | -12.1% | -9.3% | -11.5% |
| no tile loads (5) | -5.8% | -2.2% | +4.4% |
| no dequant (6) | **+6.3%** | -5.2% | -36.2% |
| no A stores, dequant kept (7) | **+4.4%** | +2.3% | +2.4% |
| no B staging (8) | -8.2% | -10.0% | -23.4% |
| no A stores + 3/4 of the dequant gone (first 7) | -14.3% | -10.6% | -12.2% |

Reading. At the lone point the ladder is a chain: the dequant is 36% of it, the weight stream 22%, B staging 23%, barriers
13%, MMA 11%. At the ceiling nothing is: deleting the whole dequant (60% of the instructions, every convert, most of the
loads) makes the tile 6% SLOWER; deleting the A stores 4% slower; deleting both at once 14% faster; the MMA, the B staging,
the tile loads, the barriers and the DRAM stream each buy 4-12% and do not add (sum 35%). The skeleton that remains in arm 6
(16 MMAs, 24 tile loads, 12 stores, 2 barriers, the B staging) runs at the same ~1300 ns per simdgroup k-step as the full tile,
40% slower than the whole q4_0 SoA tile with the same skeleton and a similar byte stream (309 us) - and that q4_0 point is the
one the model calls DRAM-bound. Together with the profiler's split (ready-not-issued 85% at the ceiling) and the free +24%
instructions, the ceiling of the generic tile is set by neither a unit's occupancy nor the chain nor the port's count rate;
it behaves like a scheduling limit on how the port serves its ready simdgroups when their k-steps are long and alike (phase
effects: the lockstep pair under the barriers, every simdgroup wanting the same unit at the same time once the dequant no
longer staggers them). The simulator's missing rule is that service rule, not a cost.

The next instrument is the skeleton itself in the probe harness: a kernel of 16 MMAs + 24 tile loads + 8 half4 stores + 8
scalar stores + the two barriers per iteration in 2-simdgroup threadgroups at 1-8 threadgroups per core, checked by
`mir-check.py`, against arm 6's 1300 ns and the q4_0 tile's 1003; then remove one thing at a time until it moves. The
deletion arms stay in the source for the other ud tiles (q4_K/q5_K/iq4_xs run the same loop; arm 6 is q3_K-shaped only in
its byte count).

*The skeleton in the harness, and the dequant's real price (night of 10-31; owner: "do keep going"; `kernels.metal` skel_* /
SKELR / SKELD / SKELD2 families, `bench.swift --smem`, `perf/mir2join.py`, `nstream-sim.py --mma-fp32`; results `skeleton*.txt`,
`skeleton-vs-sim.txt`, `skeleton-mma-fp32-scan.txt`, `real-mma-fp32-scan.txt`, `del-ladder-q3_K/README.txt` arms 6c, `q3k-forms/`).*

**Arm 6 was a DRAM confound, and the dequant is 39-49% of the real tile at every residency.** The first no-dequant arm read its
16 raw bytes at each thread's own row offset: 32 rows per threadgroup, 64 B per row per k-step, twice the real byte count on
32 separate streams - DRAM-bound at ~210 GB/s, which is why it came out "+6%". With a cached address (`PROBE=6` now reads one
line per threadgroup) the no-dequant tile runs 252 / 273 / 702 us against 414 / 460 / 1365 at pads 0 / 4096 / 24576: -39%,
-41%, -49%. The "nothing binds at the ceiling" reading of the previous section is withdrawn with it; the other arms stand.

**The skeleton reproduces the real tile on both sides.** `skel_*` kernels run the generic tile's k-step - 8 half4 A stores
per lane, the split B staging (2 float4 loads, 8 rounds, 8 scalar stores), two barriers, one 16-B weight load, 8 x (3 tile
loads + 2 MMAs) - in 2-simdgroup threadgroups on the real grid (544 x 64 threads) with the real threadgroup memory (`--smem
5184 + pad`), so each pad is the same residency as the ladder's. Footprints had to be the real ones (every threadgroup
reading the same 160 KB of activations, 1 KB contiguous per threadgroup k-step of weights); with a 64-way activation spread
and one cache line per thread the skeleton was 30% slower. In simdgroup k-steps per us per core at pad 0: skeleton 18.1 vs
the real no-dequant tile 17.3; skeleton + the q3_K dequant chain (SKELD: shift, bit-select, sub, int->float, f32 mul to half,
32 elements per lane, next slice after the second barrier as the real tile does) 11.6 vs the real tile 10.6; at pad 4096 11.2
vs 9.4. The harness replica is within 5-10% of the kernel it mirrors, which makes its variants a calibration set the real
kernel cannot give (any part removable, bodies checked by `mir-check.py`).

| harness variant at pad 0 | sg-k-steps/us/core | what it says |
|---|---|---|
| skeleton | 18.1 | the MMA pipe would allow 23.5; MMA + tile loads alone reach 22.1 (94% of it) |
| no MMA / no barriers / no A stores / no B staging | 22.6 / 18.8 / 19.4 / 21.0 | B staging is the costliest non-MMA part of the skeleton |
| +16 / +32 / +48 / +64 live registers | 16.3 / 17.9 / 17.9 / 18.0 | registers do not set the ceiling (the real q4_0 +16 ladder's -10% is this) |
| + q3_K dequant | 11.6 | the dequant is 36% of the k-step at the ceiling |
| dequant, no MMA | 13.7 | |
| dequant, half accumulators (MMA op 860) | 12.9 | the float accumulate costs 11% in the mix (same cost alone) |
| dequant by bit trick (no converts, no f32) | 15.2 | converts + f32 are most of the dequant's price |

**The simulator's error pattern on the replica, and the rule it was missing.** With every measured unit the simulator is
within +-16% on all eight variants WITHOUT the dequant and -12% on the dequant without MMAs, but +27..+30% on dequant + MMA
(skel_deq, _nostream, _nobar) - the same miss as on the real ud tiles. The class matrix had the hint: f32 and MMA hide only
57% of each other where int and MMA hide 91%. Rule: **the half->float-accumulate MMA (op 2884) also holds its port's FP32 pipe
for ~5-6 ns** (`--mma-fp32`; the accumulate runs on the f32 adder). Scan over the fifteen harness variants: mean |error| 16.0%
-> 8.2% at 6 ns (max 30% -> 18%); on the real tiles at three per port the errors move q4_0 -6 -> -3..-8, q4_K -23 -> -11,
q5_K -23 -> -6, q6_K -31 -> -15, q3_K -31 -> -22, iq4_xs -33 -> -21 (`real-mma-fp32-scan.txt`). Half the gap on the K-quants,
a third on q3_K/iq4_xs. Residuals: variants without MMA run 10-16% faster than the sim (its tile-load / tg-memory costs are
high when the FP16 pipe is idle), the half-accumulator variant +14% (op 860 carries some of the same cost), the bit-trick
dequant -18% (16-bit int ops cheaper than the 0.72 table).

**What is left on q3_K.** The replica with its own dequant (bfe-immediate, i2f, f32 mul, f32->half round: 57 + 35 + 34 + 40
instructions) and the real tile with its dequant (16-bit immediate extract 17168 x33, uniform-operand select 12288 x32, i2f
x32, fused f32-mul-to-half 3328 x32) measure the same k-step, but the table sums the real one 60-100 ns cheaper: one of
17168, 12288, 3328 costs ~2.5 ns rather than 0.7-1.3. The select was cleared by the arithmetic A/B (+60 instructions, flat).
Standalone probes cannot emit the other two (the compiler rewrites `h += half(f*s)` into f16 FMAs and a ushort extract into
the 32-bit immediate form, which measures ~1 clock); the in-kernel A/Bs (`q3k-forms/`: half math for 3328, a 32-bit source
for 17168) are the test. RESULT: half math (i2h 12107 + f16 mul 884 replace i2f + 3328, translator-verified) is flat at every
pad (401 vs 406 us at pad 0, 1366 vs 1366 at 24576) - 3328 costs its table price; the 32-bit source did not change the codegen
(17168 x30 stayed, identical ladder, which also shows the A/B harness reproduces to 0.3%). So 12288 and 3328 are cleared and
17168 (the 16-bit immediate extract, 33 per k-step) is the one opcode of the q3_K chain with no price - the compiler emits it
only from the stored-plane ushort read, so the probe must load a ushort from device memory the way the tile does. iq4_xs's
remaining -21% has its own suspect (the 32 uniform-base LUT gathers, 13555). Both are opcode prices, not rules: the
simulator's structure now reproduces every harness variant to within 18% and the K-quant tiles to within 15%.

*Two prices and a classification (later that night; owner: "probe like an alien"; `op_cgather`, `op_x16a/b/c`, `op_bfe16` in
`kernels.metal`; `agx-pipes.py` BFEI/CLD; `nstream-sim.py --mma-fp32 --mma-fp32-h`; results `op-costs-q3chain.txt`,
`mma-fp32-scan2.txt`, `mma-fp32-grid.txt`, `pipe-ceiling2.txt`).*

- **17168, the 16-bit immediate extract (33 per q3_K k-step), costs ~1 clock.** A ushort loaded from device memory and extracted
  at immediate offsets compiles to a mix of 17168 (12 of 32), 17195 and 454; the 32 extracts add 25 ns per port per iteration at
  four per port (op_x16a 178 vs 78.5 ns control at 16 simdgroups) - 0.8-1.0 ns each, so 17168 cannot be above ~1.5. q3_K's chain
  is now fully priced: 12288, 3328, 17168 all at table price. The remaining q3_K miss was not an opcode.
- **17165, the 32-bit immediate extract, was mispriced at 2.33.** That figure is the REGISTER-offset form 17166 (op_bfe). The
  immediate form measures 0.85-0.9 (op_bfe16: 190 vs 95 ns at 16 simdgroups for 24-32 extracts). The harness replica's dequant
  carried 57 of them, so its earlier "fit" at --mma-fp32 5-6 was two errors cancelling.
- **13555, the constant-table float gather (32 per iq4_xs k-step), is one issue slot at the port and ~25 ns of latency.** 32 gathers +
  24 extracts + 32 f32 adds run 217 ns per iteration at 16 simdgroups where the same body with the nibble converted instead runs 340
  (the i2f is the expensive one); alone, 8 chains of 4 gather+add take 109 ns = ~25 ns per gather. The simulator had classed it as
  a 1-clock, 1.8-ns-latency integer op: its text reads `(invariant load ... addrspace 2)` and the memory regex wanted `(load`. Now
  class CLD: cost 0.667 on the load pipe, latency 25.

**With those three in the table, the MMA rule re-fits sharper, and the gap on the ud tiles closes.** Grid over (the 2884 MMA holds
the FP32 pipe X ns, the 860 MMA holds Y ns), scored on the fifteen harness variants at pad 0 and the six real tiles at two and
three per port (`mma-fp32-grid.txt`):

| X / Y (ns) | harness mean err | real 3/port | real 2/port | per tile at 3/port: q4_0 q4_K q5_K q3_K iq4_xs q6_K |
|---|---|---|---|---|
| 6 / 0 | 12.2% | 14.9% | 7.3% | -10 -10 -7 -22 -22 -19 |
| **8 / 6** | **7.6%** | **7.0%** | **6.9%** | **+5 -4 -2 -3 -15 -13** |
| 10.6 / 6 | 9.6% | 7.0% | 6.0% | -5 +6 +3 +6 -17 -4 |

**The half->float-accumulate MMA holds the port's FP32 pipe for ~8 of its 10.6 ns; the half-accumulate form for ~6** (the
half-accumulator harness variant pins Y: +43% without it, +2% at 6). Where the night started with the simulator 23-33% fast on
every ud tile at three per port, it is now within 5% on q4_0, q4_K, q5_K and q3_K and 13-15% fast on iq4_xs and q6_K; mean
7% at both residencies. What is left: iq4_xs (the gather latency under load is probably above the lone 25 ns; a loaded-core
gather probe would say) and q6_K (its 48 extracts are the register form at 2.33 - the one price that came from a single probe
family). The variants without MMA still run 11-16% faster than the simulator (its tile-load and tg-memory costs are high when the
FP16 pipe is idle) and the bit-trick dequant 18% faster (16-bit integer ops below 0.72): both are table items, not rules.
`pipe-ceiling.py` (static max over pipes) cannot carry the MMA hold and keeps its q3_K +35% / iq4_xs +20%; the simulator is the
model from here.

On the owner's question - whether this has to be done by coaxing the compiler from source. Two routes exist below source
(`metal-air-layout-control` skill): the AIR (LLVM IR) round trip through `air-opt -S` / `air-as`, and exact native code through
`metal-tt` into an `MTLBinaryArchive` selected with fail-on-miss. The IR route controls unrolling, block shape and register
budget but not instruction selection - the AGX translator is statically linked and owns it, so an IR probe would still get the
translator's choice of 17165 vs 17168. The archive route gives exact bytes (one could patch a probe's native stream with the
real kernel's encodings and run it uncaptured), at the price of no replay profile of what ran. Tonight neither was needed:
every opcode of the q3_K chain was reached from source within three forms once the source types matched the kernel's (a device
ushort for 17168, a `constant` table indexed by a register for 13555), and the one that could not be reached (12288) was priced
by the in-kernel A/B instead. The archive route is the tool to keep for an opcode none of those three ways produces.

*Three levers the model names, priced as probe arms (2026-10-31 (mis-dated 11-01 in the commits); owner: "want to take a stab at improving a kernel?";
`GGML_MM_SKINNY_PROBE=9|10|11` on the generic tile, translator-verified; `lever-probes.txt`).* Arm 9: the B staging reads a HALF
activation buffer (the f32 buffer read as half here: the lever's instruction mix and byte count - 8 rounds gone from the FP32
pipe the MMA holds, half the activation bytes; the real lever would read the Y16 half copy the mul_mv path already makes -
byte-identical since every form already rounds the activations through half). Arm 10: half accumulators (MMA op 860: the
smaller FP32 hold; a numerics change on the ud line). Arm 11: the q3_K dequant straight to half by bit trick (no int->float, no
f32 multiply; the harness variant ran +31% - double rounding, a numerics change). Two reps, interleaved:

| arm | q3_K pad 0 | q3_K pad 4096 | q4_K pad 0 | q4_K pad 4096 |
|---|---|---|---|---|
| full | 414 us | 460 us | 373 us | 453 us |
| B staging from a half copy (byte-identical) | -3.4% | -3.3% | -3.5% | -2.3% |
| half accumulators (numerics) | -5.1% | -2.8% | -3.7% | +1.7% |
| bit-trick q3_K dequant (numerics) | +0.1% | +1.5% | - | - |

Reading. The levers the rule points at are worth 3-5% per call, not the harness's 31%: the real tile's five-instruction
element chain is already as cheap as the bit trick's (the in-kernel form came out 79 instructions longer than the compiler's
compact 16-bit version in the harness, and flat), half accumulation saves the 2 ns of FP32 hold per MMA and little else, and
the half B copy saves exactly its eight rounds and sixteen bytes per thread per k-step. The dequant's 36-49% is structural -
32 elements per lane per k-step at five instructions each - and the only large lever is fewer elements per lane, which is a
layout decision (the -SOA-V3 head file, owner's), not a kernel form. Of the three, the half-B lever is the one worth
building if ~3.5% per skinny call pays for the plumbing (route the width-6..8 skinny op's src1 to the Y16 half copy in
ggml-metal-ops; byte-identical, no gate beyond the sha): at the width-8 round's skinny share that is roughly -1.5% of the round.

*The half-B lever, built (2026-10-31 (mis-dated 11-01 in the commits); owner: "Half B looks like a win anyway?"; `GGML_MM_SKINNY_HALFB=1`, commit b6fecdc19;
results `halfb/gate.txt`, `halfb/w8decomp.log`).* The generic skinny tile's B staging reads the f16 copy of the activations
instead of f32: the dispatcher encodes `kernel_cvt_f32_f16_cont` (the mul_mv f16y copy's kernel) into the scratch after dst,
resets concurrency, and binds the copy with half strides; the kernel takes `FC_mul_mm_sk_halfb` (FC_MUL_MM + 15, pipeline name
`_hb=1`) and reads two half4 per lane per k-step where it read two float4 and rounded. The scratch is reserved by the same
predicate at allocation time (`ggml_metal_mul_mat_skinny_halfb`, a deliberate superset of the encode-time route: contiguous
f32 src1, the generic-skinny format set, ne11 in the GEN range). Byte-identical by construction: every skinny form already
rounds y through half with the same round-to-nearest the cast kernel uses.

Gate so far: `test-backend-ops test -o MUL_MAT`, ud pick env, `GGML_TEST_SEED=7`, dumps off vs on - **12/12 pass, 12/12 dump
files byte-identical** (q4_K / q5_K / iq4_xs stored formats, both FFN orientations, widths 6-8; the q3_K/q6_K stored types
have no test-mode case at these shapes - same code path). Per call at the ceiling (pad 0, 17408x5120 n=8, the cast dispatch and
its barrier included in the perf loop):

| format | off | on | |
|---|---|---|---|
| q3_K | 416.8 us | 401.5 | -3.7% |
| q4_K | 372.7 | 353.5 | -5.2% |
| q5_K | 439.0 | 421.1 | -4.1% |
| iq4_xs | 407.7 | 390.5 | -4.2% |
| q6_K | 466.0 | 448.8 | -3.7% |

**In-graph, the cast form LOSES (`halfb/w8decomp.log`, `halfb/anchors.txt`).** The pinned width-8 ud round (`run-w8-decomp.sh`,
depth 7, 300 tokens, benchprompt), flag off vs on: sha `ce826d8a3cbd` on every run (the ud record - byte-identical in the
graph), the serialized per-op profile shows every skinny bucket 3.3-3.5% faster (iq4_xs 45.50 -> 43.95 ms, q5_K 40.89 -> 39.44,
q4_K 29.69 -> 28.72, +0.30 ms of casts in elementwise/other), and the anchor t/s is **28.2 -> 27.0 (-4.4%) in three
interleaved pairs** (round 155.5 -> 159.6 ms). The concurrency reset the cast needs in front of every skinny op breaks the
concurrency groups those ops live in (`census-groups.md`: the decode matmul groups overlap several ops each); the lost overlap
is bigger than the kernel gain - the same reason the mul_mv path grew `GGML_MV_SOA_Y32` twins to avoid its own cast (3.3-3.5%
of decode GPU time). The per-call measurement was right and beside the point: the graph pays for barriers, not kernels.

**The form that can pay: the f16 twin.** Producers of decode-width activations (the norm chain's MUL, the swiglu) already write
an f16 copy right after their output when `GGML_FUSE_SMALL` carries bit 1 (`ggml_metal_op_extra_f16_twin`, up to [17408, 8]),
and the hazard tracking orders consumers behind the producer's allocation - no cast, no barrier. `GGML_MM_SKINNY_HALFB=1` now
reads that twin when present (`ggml_metal_f16_twin_src`) and does nothing otherwise; `=2` is the cast form, kept for the
record. The pick runs mask 60 (twins off) because of the open drafter-trace divergence under mask 63 (`small-op-fusion.md`:
not a target-side finding; the twins alone were "worth about the noise" for mul_mv). For the skinny tiles they would carry
~4.5 ms serialized per round. The twin is found for every big skinny op in the width-8 graph (ffn up / gate / down, q, k, v,
the delta-net z; only the attention output projection's input has no twin producer; `GGML_MM_SKINNY_HALFB_DEBUG=1`).

**The position-balanced square (`halfb/square.txt`; nine runs, each arm once in each position, 300 tokens, benchprompt):**

| arm | t/s (3 runs) | mean | vs mask 60 | sha |
|---|---|---|---|---|
| mask 60 (the pick) | 28.14 28.21 28.18 | 28.18 | | ce826d8a3cbd x3 |
| mask 63 (twins on) | 26.95 26.93 26.84 | 26.90 | **-4.5%** | ce826d8a3cbd x3 |
| mask 63 + HALFB=1 (twin read) | 27.84 27.82 27.83 | 27.83 | -1.2% (+3.5% over 63) | ce826d8a3cbd x3 |

Three readings. (1) The within-arm spread is 0.05 t/s: the "alternating slow launch" of the first ABAB pairs was the arm, not
the position (mask 63 and the cast form both sat in the second slot) - and the round~= column compared different spec-prof
windows (fast runs were killed before the final summary; parser fixed to take the fullest window). (2) **Mask 63 costs 4.5%
on the width-8 ud round**, a number nobody had: the twins were priced at widths 4-5 and on the controller as "about the
noise"; at width 8 nothing read them and their producers' cost stood alone. (3) The lever does what the per-call numbers
said - +3.5% when its input exists for free - and no form of it beats the pick as it stands: cast -4.3%, twin -1.2% net.
Where the 4.5% goes is the open question (`halfb/prof63.txt`, metalprof under 63 and 63 + lever): if it is the producers'
twin writes, a twin written only for skinny consumers would carry the lever at no cost; if it is the allocation/fusion
structure bit 1 changes, the lever waits for the twins' own fix. **Status: BUILT, byte-identical, not a win under the
current pick; manifest `proposed` with the condition; owner decides with the mask.**

**Where mask 63's 4.5% goes (`halfb/prof63.txt`, `halfb/groups-analysis.txt`).** Serialized per-op GPU time is identical under
60 and 63 (every bucket within 0.1 ms; elementwise +0.3). The group-timed profile (`GGML_METAL_PROFILE=2`, `census-groups.py`):
under mask 60 the skinny matmuls that share one input run two or three to a concurrency group (the q4_K 10240 group: 3 calls,
S/W 1.70; the 5120x17408 ffn ops in pairs, S/W 1.10), summed group walls 161.7 ms/round, hiding 1.12x; under mask 63 **every
skinny matmul runs alone** (S/W 1.00-1.01, 1181 groups per round vs 1116), summed walls 169.1 ms, hiding 1.07x: +7.4 ms of wall
per round = the 4.5%. The twins' producer tail (the f16 range reserved after the norm/swiglu output, which the encode loop's
hazard check treats as part of the producer's write range) serializes the consumers that previously overlapped. That is an
allocation/hazard-tracking item on the fusion branch, not a kernel one; fixed, mask 63 + this lever would stand ~+2.5% over the
pick (the lever's 4.5 ms serialized, with the groups' hiding restored). Until then: lever built, inert under the pick.

*Chased (owner: "do chase it"; `GGML_METAL_GRAPH_DEBUG=3` traces `gdbg60/63-*.server.log`, `halfb/square-fixed.txt`).* The
concurrency trace of one decode graph, mask 60 vs 63: 158 nodes concurrent under 60 and barriered under 63 - 80 of them
MUL_MATs (27 ffn_up, 14 Vcur, 14 Kcur, the z/q projections) - and every one of their printed overlaps has the form
`src [a, b)` against `previous dst [b, c)`: the source's exclusive END equals the destination's START. Adjacent, not
overlapping. The tracker's test in `ggml_mem_ranges_check` was `mr.p0 < cmp.p1 && mr.p1 >= cmp.p0` on half-open ranges: two
allocations that merely abut counted as a hazard. Upstream ggml's own line (it arrived with the fork's import), conservative
and harmless until the twin tails made consumers' inputs abut the previous output exactly; mask 60's layout left gaps there
by luck. **Fix: `>=` -> `>`** (half-open intervals intersect iff p0 < q1 and q0 < p1). The square again, same design:

| arm, interval fix in | t/s (3 runs) | mean | vs the pick before the fix (28.18) |
|---|---|---|---|
| mask 60 | 28.31 28.33 28.21 | 28.28 | +0.4% |
| mask 63 | 28.23 28.28 28.24 | 28.25 | +0.2% (was -4.5%) |
| mask 63 + HALFB=1 | 29.05 29.20 29.12 | **29.12** | **+3.3%** |

Sha `ce826d8a3cbd` on all nine, 0 alias-guard hits. The twins' whole 4.5% was the interval test; with it fixed mask 63 is
free and the half-B lever delivers +3.0% over mask 63, +3.3% over the pick as it stood. What remains for adoption is the
owner's standing question on mask 63 (the drafter-trace divergence of `small-op-fusion.md`), not performance. The interval
fix itself is a code default (both lines): the full `test-backend-ops test -b MTL0` suite under mask 63 + lever passes 14824/14824, and the q4 line's depth-7 anchor with the fixed binary gives sha1=86213d038a29 (the record 86213d038a29 in every prior w8decomp run) at 30.69 t/s.

What this leaves: (1) ~~**the contention curve from the simulator**~~ DONE 10-31 night: `nstream-sim.py --tgmem-core --mma-fp32 8
--mma-fp32-h 6` reproduces the six skinny tiles' ladders within 7% mean at two and three per port (iq4_xs/q6_K -13..-15 the
worst) and fifteen harness replicas within 7.6%; open there: the loaded-core latency of the constant gather (iq4_xs), the
register-form extract's 2.33 (q6_K), 16-bit int op costs, tile-load costs when the FP16 pipe is idle, and the 4-per-port DRAM
share (chip term, not in the sim); (2) **the four ports are measured** (6.0 sg-instr/ns/core, four simdgroups at full speed); ~~still to measure: the
load-path figure (a streaming micro-kernel at 1-6 resident threadgroups), and the per-pipe ceiling (FP32 / FP16 / MMA at
sixteen slots) against the pad ladders~~ MEASURED (night): the per-core load path is 37 KB/us from DRAM (the 9 is a chip share),
the per-pipe ceiling with measured per-opcode port costs places 5 of 7 skinny kernels within 6%; open: q3_K +30% and iq4_xs
+20% sit between longest-pipe and sum-of-pipes; ~~(2b) **the mm family is reopened**: the MMA pipe is ~30 TFLOPS and the prefill tiles
reach 7 - the simulator on a mul_mm tile's loop body says where the other three quarters go~~ (2b) RETRACTED: the MMA rate
is 7.8 TFLOPS and the mm tiles sit at 97-99% of it (evening section); what remains open there is the single-simdgroup
MMA/ALU overlap rule for the simulator; (3) the simulator's misses: iq4_xs -13% (the lookup-table gathers: price them with a gather micro-kernel) and q8_0 -16%
(its join is the 5120x48 row - rejoin at 17408x5120); the loop-body rule and the activation-load heuristic are the fragile parts; (4) the small-grid under-fill (why four queued threadgroups leave a core at a quarter of
the counter) ~~is unchanged~~ has a measured shape since 11-01 (a 20-threadgroup dispatch leaves a core idle in every grid shape but 4x5x1; the FA's 80-threadgroup grid uses all 20 cores in strict rounds), mechanism open; (5) the other latency-bound families get the same treatment: a join, the simulator, a ladder to
check - ~~fa decode first~~ fa decode DONE 10-31 night (section below: the PV MMA opcode 2868 was unpriced, the tile is at 68% of the
MMA roof, stream 13% / barriers 7% / softmax 3.5%; open there: the one-per-port chain; 11-01: the barrier priced at 32 ns, the rest of the 7% is arrival skew, reproduced by random per-stream misses).


## FA decode: the join, the simulator, the ladder (2026-10-31 night, `exp/fa-decode-model`, worktree ~~`llama.cpp-fa-model`~~ `llama.cpp-fa-decode-model`, removed at the 2026-11-10 merge; branch kept)

Owner: "What's up with those FA projections?" / "I think this is very intriguing. Let's do it." The FA family was the one compute
family the model had never forecast (the static fits were tables for it, residency read ~2.0 on every FA row, item 5 of "What this
leaves"). This section gives the Turbo4 24-row decode tile (`kernel_flash_attn_ext_qtl4w24_turbo4_dk256_dv256`, ud line, nsg 8
nwg 20 gqah 6) the skinny treatment: a residency ladder, a chunk-level join, the simulators with threadgroup barriers, a
deletion ladder scored against them, and one frozen forecast.

**The residency ladder is the host's `GGML_FA_Q24_NSG` knob** (8 or 4 simdgroups per threadgroup; the 24-row tile at 26.2 KB of
threadgroup memory is one threadgroup per core either way, so nsg 8 = two simdgroups per port, nsg 4 = one). Isolated
`test-backend-ops perf`, the ud pick env, interleaved reps (`perf/run-fa-nsg-timing.sh`, `fa-model-oct31/nsg-timing-*.txt`):

| kv | nsg 8 us/call | nsg 4 us/call | ratio | per 64-key chunk per threadgroup (4 waves of 20, kv/64/20 chunks each) |
|---|---|---|---|---|
| 8448 | 183.4 | 262.1 | 1.43 | 6.9 us / 9.8 (includes the per-threadgroup prologue and epilogue) |
| 204800 | 3795 | 5458 | 1.44 | **5.93 us / 8.53** |

Halving the simdgroups (each doing twice the work) costs +44%, not +100%: the second simdgroup on a port recovers 60% of the
chain. The counter's "~2.0 inflight" on every FA row is this one-threadgroup-per-core shape read on the same scale as the
skinny ladder's 2 sg/core = 0.49.

**The chunk join.** The census join of an FA row has a loop nest (the QK 64-dim loop is unrolled since fa-decode-200k form 1,
the PV loop runs twice per chunk, the softmax rows once), and `kstep-sim.py` / `nstream-sim.py` took only the hottest block.
`perf/fa-chunk-join.py` expands one chunk in program order from the per-block executed counts (the chunk count = the count of
the blocks holding the chunk barriers; a block at k x that count is repeated k times), so the simulators take the whole chunk:
nsg 8 = 1052 instructions = 189 MMA, 4 barriers (three chunk barriers + the table-staging one), 44 device loads, 193 tile loads,
19 tile stores; nsg 4 = 2139 instructions, 369 MMA, 83 device loads, 148 register-spill fills (496 B spill).
`nstream-sim.py --tg N` adds threadgroup barriers (streams in groups of N sync at op 466; `--tg 8` at 2 sg/port = one 8-simdgroup
threadgroup per core); `--barrier-cost`, `--miss-every`, `--all-miss` are the FA-ladder arms below. Harness:
`perf/run-fa-profile.sh` (capture / replay / profile / join of the FA perf case per env arm, per-arm translator metallib),
`perf/run-fa-probe-ladder.sh`, scorer `perf/fa-ladder-score.py`.

**The model was blind to the PV matmul.** The score x V multiply-accumulate (float score tile loaded from threadgroup memory,
half V pair in registers, float accumulate) compiles to opcode **2868**, which no skinny tile ever emits; the latency table and
`agx-pipes.py` had it as an FP32 op (0.7 ns of port time, 1.7 ns latency), so 96 of the chunk's 189 MMAs were priced as f32 adds.
Micro-probes (`mma_pvf32_*` in `perf/agx-latency/kernels.metal`, `fa-model-oct31/mma2868-bench.txt`): 2868 latency 11.7 ns =
2884, throughput 12.1 ns per MMA = 2884's 11.9, with four tile reloads per 16 MMAs 17.2 (the loads wait in series, ~20 ns each);
**two interleaved dependent chains run at the rate of one** (`mma_qk_chain2`): the matrix pipe is not pipelined, a dependent pair
costs what an independent pair costs. A third variant, 2864, appears when both operands are register pairs (probe arm 4's PV);
all three are now MMA in `latency.json` (`mma_opcodes`), `agx-pipes.py`, `mir-check.py`, `fa-chunk-join.py`. Spill fills
(`%stack` loads, no addrspace in the MIR) are priced as L1 loads.

**With the MMAs priced, the matrix pipe is the floor**: 189 MMAs/sg/chunk x 2 sg/port x 10.6 ns = 4.0 us per chunk against 5.93
measured - the decode tile runs at **68% of its MMA roof** (the nsg 4 kernel: 369 x 10.6 = 3.9 us against 8.53, 46%).

**Simulator vs the ladder (the frozen skinny rules + the MMA pricing; nothing fitted to FA):**

| | sim lone sg | sim at the pick's residency | measured per chunk | err |
|---|---|---|---|---|
| nsg 8 (2/port, `--tg 8`) | 3.36 us | 5.30 | 5.93 | -11% |
| nsg 4 (1/port, `--tg 4`) | 8.36 | 9.15 | 8.53 | +7% |

Before the 2868 pricing these read 4.29 (-28%) and 7.14 (-16%). The deletion ladder (the exp/fa-decode-200k hook re-added on
this branch, arms 1-5 as before plus 6 = no K/V device stream (bytes and norms from the lane id), 7 = no QK MMAs (operands
consumed by f32 adds), 8 = the Q^T tiles loaded once per chunk; `GGML_METAL_PROBE=<n>`, garbage output; timed clean at 204800
interleaved with the real kernel, joined at 8448 with a per-arm translator metallib). Ratio = arm / real kernel:

| arm | deletes | body instr | sim ratio (default rules) | sim (every 4th load misses, 300 ns) | measured | note |
|---|---|---|---|---|---|---|
| 1 | Q^T tile loads (filled tiles) | 886 | 0.728 | 0.782 | **0.772** | the compiler also folds the 93 QK MMAs of constant tiles: this arm deletes loads AND QK MMAs (the pre-unroll -7.2% of Oct 25 was the loads alone) |
| 2 | online softmax | 970 | 0.956 | 0.983 | 0.965 | |
| 3 | the chunk barriers | 1045 | 0.969 | 1.005 | **0.926** | the sim's barrier is a free sync: the real one costs ~7% = ~150 ns each (the drain) |
| 4 | table lookup | 1054 | 1.014 | 0.981 | 0.967 | its MMAs became 2868/2864 |
| 5 | mask staging + add | 997 | 0.978 | 0.932 | 0.966 | |
| 6 | K/V device stream | 857 | 0.978 | **0.872** | **0.871** | the stream costs 13% = 0.77 us per chunk; the skinny rule (one miss per iteration) sees 2% |
| 7 | QK MMAs (f32 adds consume the operands) | 1446 | 1.384 | 2.203 | 1.121 | a replacement-cost arm; the convert unit rule over-prices its 190 extra converts |

Reading: with the matrix pipe priced and a per-tile miss rule the sim lands the pick's residency within 1% (6.06 vs 5.99 us)
and the stream arm exactly; what is left is the barrier drain (~150 ns per barrier, three per chunk: `--barrier-cost 150`
puts arm 3 at 0.923 but lifts the absolute to +5% at 200 ns loads), and the miss rule is a count, not a mechanism: the same
rule puts the nsg 4 kernel (83 device loads per chunk, one stream per port to hide them) at 14.2 us against 8.53 measured, so
which loads miss and what hides them at one per port is the open item (next: arms 3 and 6 on the nsg 4 kernel, then a
per-address rule - the K row is 132 B over two lines, 16 eight-byte loads per lane per chunk, so 1-2 misses per 16, not 4).

**One frozen forecast (owner's rule: before the first GPU run).** The QK loop issues each accumulator's two MMAs (mk[0] then
mk[1]) back to back; form 1 (`GGML_METAL_FORM=1`) issues the three accumulators' mk[0] products, then their mk[1] products
(per-accumulator order unchanged, bitwise identical). `perf/fa-qk-reorder-sim.py` permutes the join's MMAs the same way:
prediction **no gain** (lone chain 3.36 -> 3.51 us, 2/port 5.30 -> 5.67: with the pipe not pipelined a dependent pair costs
what an independent pair costs, and the reorder only moves work later). **Measured: 3770 vs 3781 us at 204800 (-0.3%, three
interleaved reps each), no gain - the forecast held.** Form 1 stays a hook on this branch, not a candidate.

**Probe 8 (the Q^T tiles of dims [64, DK) loaded once per chunk, the MMAs kept)**: 3762 vs 3781 us = 0.981 measured, sim 1.019
(default rules; the body loses 66 tile loads). The Q^T tile loads are not the item any more: the Oct 25 arm's -7.2% was the
pre-unroll kernel's address arithmetic (form 1 of fa-decode-200k took it), and arm 1's -23% above is the folded QK MMAs.

**The nsg 4 kernel's ladder (one simdgroup per port, 204800, 2 reps each):** real 5470 us, no barriers 5043 (**0.922**: the
barriers cost ~8% at one per port as at two), no K/V stream 3336 (**0.610**: the stream costs 39% of the chunk = 3.3 us with
nothing on the port to hide it; at two per port 13%). The no-stream chunk is 5.2 us against a 3.9 us MMA floor (75% of the roof
with 369 MMAs in one in-order stream), and the simulator's lone chain for this body is 8.4 us cached: the sim is 60% too slow
on a one-stream body with 148 spill fills and 369 MMAs - the fill pricing (37 ns each, in order) and the strict in-order MMA
waits are the open items at one per port. At the pick's residency (2/port) the sim is within 1% with the per-tile miss rule.

**What this says about the decode FA tile:** at the pick's shape it is matrix-pipe-bound at 68% of the roof; the three
non-pipe terms that reach the wall are the K/V stream latency (13%), the three barriers per chunk (7%) and the online softmax
(3.5%); the Q^T tile loads, the table lookup and the mask round trip are 2-3% each or less. The matrix pipe is not pipelined
(a dependent pair = an independent pair), so instruction reordering inside QK cannot pay; what can pay is fewer barriers per
MMA (the two-chunks-per-iteration form 2 of fa-decode-200k was refuted on spill, 48 -> 128 B) or hiding the stream (the K
bytes for chunk i+1 fetched during chunk i's PV: a software prefetch of 16 eight-byte loads per lane, register cost 16 regs).
Both are the owner's call; the model now prices either before it is built.

**The two checks (owner: "60% is a lot" / "Do the checks").** (1) The no-stream arm captured and joined ON the nsg 4 kernel
(`nsg4-probe6`): its body is 1460 instructions with **269** MMAs, not the real kernel's 369 - the lane-id K/V bytes let the
compiler fold a hundred of them, so the "sim 8.4 vs measured 5.2" compared the real body against an arm that had lost a
quarter of its matmul (a probe-body mismatch: the deletion priced the deletion, again). On the arm's own body the frozen
table puts one simdgroup per port at **5.28 us against 5.21 measured (+1.4%)**. (2) Spill pricing from a real spill
(`spill160_u1` / `spill112_u1` / `spill64_u1` in kernels.metal: N live accumulators, N fills + N stores per iteration at 160
and 112, none at 64, the FA tile's fill opcode 14982; `fa-model-oct31/spill-bench.txt`): **a fill + store pair costs ~8.5 ns
of the simdgroup's time** (1471 ns per 160 pairs, 1034 per 112), the same at one simdgroup per port, 6.0 ns per pair per
port at two (the unit saturates) - a throughput cost, not a 37 ns exposed latency; a runtime-indexed thread array does not
price it (the compiler emits register indexing, opcode 12946, no stack traffic). Priced into `agx-pipes.py` (SPL_LD /
SPL_ST, 3.0 ns of port time each, fill latency 8.5) and `kstep-sim.py`. The measured per-site stalls of the nsg 4 capture,
normalized per chunk, agree: a fill's consumer stalls ~0; a dependent MMA one slot behind its producer stalls 2 ns (the pipe
occupancy IS the latency - no double count); a tile-load consumer two slots behind stalls ~20 ns (the table's 37 is the
scalar chase: a `simdgroup_load` tile lands in ~22); a device-load consumer at the pick 35-60 ns (hits, not the 300 ns chase).

With the spill pricing and the frozen table the real kernels read: nsg 4 at one per port 8.19 us vs 8.53 (-4%, default load
rule), nsg 8 at two per port 5.30 vs 5.93 (-11%); with the per-tile miss rule (every 4th device load at 300 ns) and the
22 ns tile-load latency, **8.84 (+3.6%) and 6.18 (+4.1%)** - one rule set, both residencies within 4%, and the no-stream
body within 1.4% with no miss rule needed (it has 14 device loads). What remains a count rather than a mechanism is the miss
rule itself; what the table should carry is the 22 ns tile-load latency (left at 37 in `latency.json` until a tile-load
micro-probe measures it alone - the arm's own body prefers 37: 5.28 vs 4.72 at 22).

**The barrier probe (2026-11-01, owner: "barrier [probe] it is then"; `bar_{mma,fma,stld,skew,dld}_b{0,1,2,4}` in
`perf/agx-latency/kernels.metal`, results `fa-model-oct31/barrier-probe.txt`).** The gap list named the port's service rule as
the understanding gap that would move the most rows and the barrier as the one place where every simdgroup on a port is ready at
the same instant. The probe: one threadgroup per core at the FA tile's footprint (26208 B), four segments of work per iteration
with 0 / 1 / 2 / 4 `threadgroup_barrier(mem_threadgroup)` placed evenly, the price of a barrier = the slope over B. Five forms:
32 MMAs on 8 accumulators (pipe-bound), 256 FP32 FMAs on 8 chains (short-latency pipe), tile store -> barrier -> neighbour's tile
load -> MMAs (the real producer/consumer, compiles to the PV opcode 2868 as the FA tile does), the MMA form with simdgroup 0 doing
32 extra MMAs before the last barrier (arrival skew), and the MMA form with a DRAM pointer-chase load issued at the top of every
segment and consumed an iteration later (outstanding device loads at the barrier). Two traps the MIR check caught before any run:
**the compiler merges adjacent barriers with no threadgroup-memory op between them** (the mma/fma/skew bodies kept ONE fence of
four until a scalar threadgroup store per segment was added), and a float accumulator tile cannot be loaded as a half tile.
Forecast frozen first (header of `barrier-probe.txt`): mma 25-40 at 4 sg / 30-50 at 8, fma = mma within 10, stld 60-80, skew =
mma + ~380 at every B, dld = mma (the alternative +110..200 per barrier).

| form, one threadgroup per core (tg 18, see below) | per barrier at 1 sg/port (128 thr) | at 2 sg/port (256 thr) | two 4-sg threadgroups per core (tg 36) |
|---|---|---|---|
| mma (32 MMAs / 8 accumulators per iteration) | **31** | **33** | 29 |
| fma (256 FP32 FMAs) | 33 | 35 | 31 |
| stld (tile store -> barrier -> tile load -> MMAs) | 34 | -29 at B=1, +2 at B=2, +17 at B=4 | the same shape (-30 / 0 / 16) |
| skew (sg 0 does 32 extra MMAs) | 32 (B=0 = mma + 356: sg 0's extra work, as forecast) | 33 (B=0 = mma + 329) | 33 at B=1, then a +230 ns jump at B>=2 (two skewed threadgroups phase-lock on port 0) |
| dld (DRAM chase outstanding at every barrier) | 37 | 38 | 33 |

**A barrier costs 32 ns, at one and at two simdgroups per port, for MMA-bound and FMA-bound work alike (no drain), with a DRAM
load in flight (+5: the barrier does not wait for device loads), and a late simdgroup costs exactly its extra work - the others'
wait is free.** Every forecast line held except stld, which was priced too high: the store -> load latency is paid at B=0 already,
the barrier adds only the sync, and at two per port a barrier makes the store/load form FASTER (the two simdgroups on a port fall
into phase and stop contending for the tile unit). So the FA ladder's ~150 ns per barrier is 32 ns of barrier and ~120 of
arrival skew. The simulator now produces that from the mechanism: `nstream-sim.py --miss-random N` (each stream's device loads
miss with probability 1/N, seeded per stream, instead of `--miss-every N`'s lockstep pattern that gives every simdgroup the same
arrival time) with `--barrier-cost 32` (now the default, applied only under `--tg`):

| rule | arm 3 (no barriers) sim / measured | arm 6 (no stream) sim / measured |
|---|---|---|
| lockstep misses (`--miss-every 4`), barrier 32 | 0.952 / 0.926 | 0.830 / 0.871 |
| random misses (`--miss-random 4`), barrier 0 | 0.948 / 0.926 | 0.868 / 0.871 |
| **random misses, barrier 32** | **0.930 / 0.926** | **0.869 / 0.871** |

With the random-miss rule the eight-arm ladder reads: arms 1, 2, 3, 4, 6 within 2.2% of the measured ratio, arm 5 (mask) now
over-priced (0.889 vs 0.966: the mask's small contiguous loads do not miss at the stream's rate - the rule needs a per-address
term), arm 7 the replacement-cost arm as before. The absolute at 2/port is +7% (6.41 vs 5.99 us; seeds 2-3: 6.36-6.42) and at
1/port +17% (9.96-10.10 vs 8.53): the random rule exposes more latency at one stream per port than the kernel sees, so the
miss RATE at one per port is lower than 1/4 or the hardware hides part of it - the miss rule is still the open mechanism, now
with the skew half of it settled.

**The dispatch finding on the way (and the forecast it refuted).** The first probe runs at 20 threadgroups (one per core, the
chip reports 20) read 4 simdgroups at 1.88x one simdgroup's time, against the Oct 30 record of a 4-simdgroup threadgroup at full
speed. A threadgroup-count ladder: **18 equal threadgroups run at one threadgroup's speed, the 19th doubles the kernel time, steps
again at 37 and 55**; display asleep (`pmset displaysleepnow`) or on, threadgroup memory 16-32 KB alike, MMA and FMA forms alike;
with 2-simdgroup threadgroups the step is at 37 (ports fill by simdgroup), with 1-simdgroup threadgroups at 55 (three per core,
the fourth shares a port). The frozen forecast (`fa-nwg18-forecast.txt`): if a compute dispatch gets 18 cores, the FA decode's 80
threadgroups run in 5 rounds, nwg 18 is -11%, 19 is +5%, 24 and 16 are 0. **Measured (prod build, ud, 204800, two interleaved
reps, `fa-nwg-ladder.txt`): nwg 16 +24.7%, 17 +17.6%, 18 +11.1%, 19 +5.6%, 20 = 3790 us, 24 +4.6%, 27 +9.5% - the 20-core
in-order-rounds model (time = ceil(4 nwg / 20) rounds x 3200 / nwg chunk-units) within 1.6% on every arm, the 18-slot forecast
refuted.** The FA kernel uses all 20 cores (so the 4-round chunk arithmetic of this section stands, 5.93 us at 2/port, 68% of the
MMA roof, and nwg 20 is the best count: a partial last round is paid in full). What the probe saw is **the initial placement of a
small grid**: a one-shot dispatch of 20 threadgroups puts two on one core and leaves a core idle in every grid shape tried
(20x1x1, 1x20x1, 1x1x20, 10x2x1, 5x4x1, 1x4x5, 1x5x4, 2x10x1, 1x2x10) except 4x5x1, which fills all 20; an 80-threadgroup grid
refills cores as they free and the imbalance only touches the last round. This is item (4) of "What this leaves" (the small-grid
under-fill) with a measured shape and still no mechanism; a CPU gap between command buffers cannot test it (the clock drops in the
gap and the slope method assumes a warm clock: +16% at 10 ms, 2.2x at 50). For the model: small grids (<= ~20 threadgroups per
dispatch) are placed, not scheduled, and a per-op forecast at that size needs the placement, not the core count.

What the barrier probe leaves: the miss rule at one per port (the rate, or what hides it); the mask arm's per-address term; the
22 ns tile-load latency still not in the table; the placement mechanism for small grids (the 4x5 exception is the thread to pull:
a grid-shape sweep at 20 threadgroups with the FA's real nwg knob would say whether a kernel can choose its shape).

**The miss rule, reconciled and probed (2026-11-01 afternoon, owner: "I kind of like the stream probe, but if ... the stall-site
reconciliation aids our understanding more, do that instead" - both, in that order; `perf/fa-stall-reconcile.py`,
`nstream-sim.py --dld-tgmem/--dld-cost/--dld-core` + operand-wait attribution by producer pipe, `strm_*` probes in
`perf/agx-latency/kernels.metal`, results `fa-model-oct31/stream-probe.txt`).**

*The reconciliation (no GPU).* The profiler's per-site stall (cost2, share of kernel time; a site's stall per chunk per simdgroup =
share x the chunk's wall time) says the K/V loads' consumers barely wait: **37 ns per chunk per simdgroup at 2/port, 303 at
1/port**, against the stream's measured cost of 770 and 3300 (arm 6). The hot loop's stall is 830 ns per chunk at 2/port (12% of
the kernel) and sits at tile-load consumers (336), integer-chain consumers (208) and operands defined outside the loop (121); at
1/port 3325 ns (33%), tile loads 981, INT 633, outside 490, MMA 387, device loads 303, spill fills 186. The no-stream arm's own
profile (arm 6, 593 ns of stall) loses 152 of the tile-load-consumer stall and 66 of the INT stall, not device-load stall - and its
body is 29 device loads AND 112 integer ops shorter (the pack / lane-variable shift / mask extraction behind every load), 165 -> 159
tile loads. So the stream's cost is not latency exposed at the load consumers, and the miss rule (1/4 at 300 ns) was pricing
something else. A sweep of candidate rules in the simulator found **one knob that fits everything at once: each device load holds
the core-wide tile-traffic unit for 4 ns, no DRAM-miss term** (2/port 5.91 vs 5.99, 1/port 8.36 vs 8.53, arms 1-6 at 0.766 /
0.941 / 0.926 / 0.953 / 0.956 / 0.867 against 0.772 / 0.965 / 0.926 / 0.967 / 0.966 / 0.871; 3 and 5 ns bracket it). The
barrier arm's skew now comes from contention on that unit, with no random misses needed.

*The stream probe (GPU).* Built to measure that 4 ns. Three shapes were needed before the body matched the tile's (ledger): `ulong`
loads merge into 16-byte loads (`packed_ushort4` = the tile's `<4 x s16> align 2`); a runtime modulo for the ring costs ~130 ALU ops
per iteration (power-of-two mask); and the tile's load SHAPE is 8 rows per instruction with four lanes per row reading the same
8-byte slice (`turbo4_chunk_bytes_w`: ~9 lines per instruction), not one row per lane (33 lines: 8.5 ns per load and a same-line
pile-up in a shared ring). With the tile's shape, 16 loads per iteration per simdgroup, per-threadgroup rings (one threadgroup per
core at tg 18), forecast frozen first:

| form (ns per iteration) | 1 sg | 1/port | 2/port | 4/port | reading |
|---|---|---|---|---|---|
| loads only, cache-resident ring (8-128 KB alike) | 111 | 124 | 206 | 420 | **a device load costs ~1.6 ns of a core-wide unit** (64 / 124, 128 / 206, 256 / 420); the 4 ns forecast refuted, 2.5x too dear |
| + 8 tile loads | 181 | 193 | 278 | 494 | +70 at every residency: the tile loads' own chain, no shared-unit signature |
| + 32 MMAs (`ldmma`) | 455 | 459 | 785 | 1454 | the loads cost 41 ns under the MMA pipe at 2/port (743 + 41) |
| + extraction + 32 MMAs (`ldxmma`, the tile's path) | 602 | 613 | 965 | | extraction chain = +147 / +154 / +180 over `ldmma` |
| extraction from register words + MMAs (`xmma`, = arm 6) | 560 | 570 | 851 | | `ldxmma - xmma` = **+42 / +43 / +115**: the stream costs 2.6-7 ns per load when the ring is cached |
| the same from a 2 MB-per-threadgroup ring (36 MB: SLC-level, 400-500 GB/s) | 885 / 560 | 1061 / 570 | 1362 / 850 | | `ldxmma - xmma` = **+325 / +491 / +512 per 16 loads = ~30 ns per load exposed**; loads-only from that ring 452 at 1 sg = the loaded batch latency of 16 loads |

**What the stream costs the tile, then, is exposed latency in the load -> extract -> MMA chain when the bytes come from beyond L2,
~30 ns per load at both residencies in the probe** (the tile: 17 per load at 2/port with the partner hiding half, 40 at 1/port with
83 loads per chunk and nothing to hide them), not the loads' occupancy (1.6 ns) and not the extraction's port time (the +150 of the
chain is the same with cached data). The simulator cannot carry that as a latency: with every load at the loaded 450 ns it reads
8.87 / 15.1 us (2/port / 1/port), +48% / +77%, and at 300 ns 6.95 / 11.5 - its in-order issue exposes what the hardware hides
(the profile's 37 ns at the consumers says the hardware hides nearly all of it; the time still goes somewhere the profiler charges
to tile-load and INT consumers). **So the rule stays `--dld-tgmem 4` (every load 4 ns on the core-wide unit, no misses), labelled
an effective fit: it reproduces both residencies and six arms within 2%, and the probe says the mechanism behind it is latency
exposed through the extract chain, which the in-order simulator over-exposes when given directly.** The next modelling step is
not a knob: it is an issue model in which a simdgroup's loads are in flight together (the batch latency of 16 loads, 450 ns, is
what the probe measured) and the consumer waits once per batch, not per load.

What this leaves for the stream: the loaded-latency batch rule in the simulator; the `-` bucket of the reconciliation (operands
defined outside the hot loop, 490 ns at 1/port: spill fills and hoisted loads, to be joined across blocks); the tile's actual
hit/miss mix (its 57 GB/s DRAM side is small; the probe's 36 MB ring is SLC-bound at 400-500 GB/s, so the ~30 ns per load is the
SLC figure, not DRAM's). The mask arm is within 1% under the unit rule.

**The batch-latency issue model, built (2026-11-01 evening, owner: "Build the batch-latency issue model in the sim";
`nstream-sim.py --batch-lines N` / `--batch-addr` / `--batch-width`).** Two forms. `--batch-lines N` makes every Nth device load
of a stream open lines (pays `--loads`) and the N-1 after it slices of those lines, ready no earlier than the miss returns
(hit-under-miss; `--miss-every` returned them at L1 latency while the line was in flight). Built honestly it reproduces
`--miss-every 4` to the digit (6369 / 9805 at 300 ns: the slices' consumers come after the miss's consumer anyway) and exposes the
real unknown: which load of the four opens the lines moves 2/port by +-6% (`--batch-phase` 0 / 1 / 2 = 6369 / 5655 / 5980). That
phase is not a knob, it is in the join: the chunk's **sixteen K loads share one base register and step their immediate offset 0,
8, ..., 120** (one lane's 128 B of its eight rows: one miss, fifteen slices), the **V loads come in four base registers x two
offsets, twice per chunk** (eight misses), and the norm (`s16`), scale (`<2 x s16>`) and mask (`<4 x s32>`) loads have bases of
their own but are row-header bytes the V miss already fetched or L2-resident mask rows. `--batch-addr` reads that: a load opens
lines when its base register tuple changes or its offset does not advance, `--batch-width '<4 x s16>'` (default) lets only the
quant-slice loads open lines. The FA chunk then has 9 line-opening loads of 44 at 2/port and 36 of 83 at 1/port.

| rule | 2/port (5.99) | 1/port (8.53) | arm 3 (0.926) | arm 5 (0.966) | arm 6 (0.871) | arm 1 (0.772) |
|---|---|---|---|---|---|---|
| `--miss-every 4 --loads 300` (the Oct 31 rule) | 6.37 (+6%) | 9.79 (+15%) | 0.952 | 0.905 | 0.830 | 0.764 |
| `--batch-addr --loads 300` | **6.07 (+1%)** | 9.76 (+14%) | 0.960 | 0.980 | 0.843 | 0.755 |
| `--batch-addr --loads 450` | 6.82 (+14%) | 12.1 (+42%) | 0.945 | 0.975 | 0.750 | 0.781 |
| `--batch-addr`, every load opens (`--batch-width ''`) | 6.92 (+16%) | 11.5 (+35%) | 0.951 | 0.855 | 0.853 | 0.785 |
| `--dld-tgmem 4`, no misses (the effective fit) | 5.91 (-1%) | 8.36 (-2%) | 0.926 | 0.956 | 0.867 | 0.766 |

Reading: with the addresses in, the latency model lands the pick's residency within 1% at the chase latency (300; the probe's
450 ns batch figure is too slow for the tile, whose K rows are consecutive keys the hardware prefetches better than a lane-strided
ring), the mask arm comes right (its loads no longer open lines), and the stream arm is 3% under the measured saving. **What no
latency-shaped rule reaches is one simdgroup per port: +14% here, +15% for the old rule, +35..42% with more latency, against -2%
for the unit rule.** At one per port the sim's single in-order stream exposes ~1.2 us per chunk that the hardware hides, and the
profile agrees with the hardware (303 ns of device-load-consumer stall per chunk at 1/port). Candidates, untested: the hardware
issues past a load's consumer when that consumer is itself an independent chain (register scoreboarding per destination, which
lets the extract chain of row group 2 run while group 1's miss is outstanding - the sim does this already), or the K loads of
chunk i+1 are already in flight during chunk i's PV (the compiler hoists; the join's program order would show the K loads of the
next chunk before the PV block - it does not, so the hardware would have to be doing it: a prefetcher on the sequential K rows).
The unit rule stays the default for forecasts (it is within 2% everywhere and its skew comes out right); the line model is the
mechanism-shaped one and is the one to extend when the one-per-port residual is understood. The sim prints the line count per
iteration (`line model: 9.0 line-opening loads of 44`) so a rule change shows its miss count, not just its time.




**The one-per-port residual taken apart (2026-11-01 evening, owner: "What can we learn from improved hygiene? ... Let's do it";
`exp/fa-decode-model`, worktree `llama.cpp-fa-decode-model`; probes `tll_* tlm_* mmx2_* ulf_* rlf_* stf_* stfc_*` in
`perf/agx-latency/kernels.metal`, results `fa-model-oct31/{tll,tlm,mmx,ulf}-probe.txt`, the arm `GGML_METAL_PROBE_RES=1`,
scorers `perf/probe-rule-score.py` and `perf/skinny-rule-score.py`, sim knobs `--mma-issue --mma-port-hold --store-fwd --tld-lat
--mma-lat --mma-pipe --no-tst-wait --top-waits`).** The question was which mechanism lets one stream per port hide what the in-order
simulator exposes; the answer came in four measured pieces and one that the profile has to settle.

*1. The stream's cost with the body intact.* A new composable arm, `GGML_METAL_PROBE_RES=1`, wraps the K and V row index to a
128-key window (`ic & 127`, 34 KB per KV head, L2-resident) and keeps every instruction (one AND per chunk). Measured at 204800,
interleaved with the real kernel: **the stream costs 5.5% at 2/port (330 ns per chunk) and 12.9% at 1/port (1100 ns)** - 7.5 and
13 ns per device load, not 300 per line-opening load. Every forecast missed: the sim's cached body is 6% too FAST at 2/port (5297
vs 5660) and 10% too SLOW at 1/port (8164 vs 7430), and its stream terms were 2.3x (line model) / 2.4x (unit rule) too big at 2/port.
**The pick's "within 1%" was two errors cancelling.** The deletion ladder re-run with the stream resident (`res-arm*`): at 1/port
the chunk barriers cost 0% (1.009; with the stream they cost 8%: the barrier's price is arrival skew from the stream, not the
barrier), the softmax deletion is 4% SLOWER (a compiler side effect, the arm prices the deletion plus the rebuild), the table
lookup 7%, the Q^T loads with the folded QK MMAs 29%; at 2/port barriers 3.5%, softmax 3.7%, table 2%, Q^T+QK 26%. nsg 8 forecast
(cached rule) scored: arm 1 0.718 vs 0.735, arm 5 0.976 vs 0.982 right; arm 2 0.934 vs 0.963, arm 3 0.947 vs 0.965 over-credited;
arm 4 1.003 vs 0.979 (the table lookup is not free); arm 7 1.245 vs 1.114 (converts over-priced at 2/port).

*2. What one simdgroup does with a tile load (probes at 1 sg, 1/port, 2/port; the compiler's placement checked in the MIR first).*
- `tll_alu` (load, N fp32 fillers, add): 60.5 / 61.1 / 51.6 / 67.8 / 88.1 ns at N = 0/16/32/64/96 = max(L, N x 0.65) + c: the
  fillers hide under the load until ~N 32, **L(tile load -> any consumer) ~ 47 ns**, not the table's 37 (`tg_load`); `ulf`
  (float tile from a uniform address, FP32 consumer: the softmax's read) is the same curve to the ns, a register address +3.
- `tll_mma` (load, MMA, fillers - the compiler put the MMA right after its load in both source orders): 79.5 / 87.8 / 97.9 / 118 /
  139: the MMA consumer blocks the stream until the tile arrives and costs 19 ns of stream time; fillers after it add at 0.52-0.65.
- `tlm_k{1,2,4,8}_m{1,2,4}` (k loads then k x m MMAs, the chunk's pattern): all twelve within 3% of **L + k x m x 11.7 + c** at
  one simdgroup - one exposed latency per group, 11.7 ns per MMA, dependent or not, nothing overlapped; the sim forecast them 4-50%
  fast (an MMA = one 0.33 ns port slot, L 37). At 2/port the per-sg iteration is the two streams' MMAs serialized on the port
  (k8_m4 799 ns = 64 x 12.5) with the loads' latency hidden by the partner (k1_m4 116 at both residencies).
- `mmx2_{f,i,h}{16,32,64}` (four register-operand MMAs + non-foldable fillers): **the stream issues nothing during its own MMA's 16
  clocks** - FP32 fma +0.6 ns each on top of 4 x 11.7, INT 3-op steps +0.66-0.74 per op, FP16 +0.59 per instruction (4-5 ns of
  FP32 hides, no more). At 2/port **the partner's work does not run beside an MMA either**: f0 96.8 = 8 x 11.7 + 3, f64 176 =
  93.6 + 128 x 0.64, i64 394 = 93.6 + 384 x 0.78; FP16 h64 143.8 = 93.6 + 128 x 0.39 (two streams' FP16 instructions issue two
  per clock per port - the separate FP16 pipe; FP32 and INT one per clock, INT ~1.2 clocks). Rule C (the MMA holds only the FP32
  pipe) matched the f-series at 2/port and failed INT (302 vs 394): ~~**an MMA holds the port's issue** (`--mma-port-hold 11.7`)~~
  **REFUTED 2026-11-01 night at 3-4 per port** (the dense INT rows were the INT pipe's own rate, not a hold; rule N below: MMA unit +
  FP32 pipe + own stream, partner INT/FP16/memory free).
- `stf` (load, STORE of it in the next instruction, fillers): 61.1 / 60.5 / 49.8 / 66.5 = max(L, fillers) + c - **store
  forwarding**: a store does not wait for its data at issue, it is queued and completes when the load returns (the sim's rule L +
  fillers forecast 53 at N 32 and measured 49.8 < the N 0 point). The nsg 4 body loads a Q^T tile and spills it in the next
  instruction at 21 sites; the sim exposed 36 ns at each, the profiler charges spill stores 39 ns per chunk in total
  (`--store-fwd`, 770 ns off the 1/port body).
- Ledger (probe construction): a tail that reads a tile the form never loads is UB and the compiler deletes the loop; affine filler
  chains (`fma(h, a, b)`, `(u >> 3) ^ k`) are composed by the compiler into a handful of ops - use `fma(x, x, b)` and
  `(u ^ k) + (u >> 5)`; two alternating filler chains are latency-bound at 2/port (132.8 vs 119.4 for the same body with four) -
  check the register pattern; the compiler hoists an MMA to sit right after its tile load whatever the source order; `thread_elements()[0]`
  alone narrows an 8x8 tile load to a 2-byte load (13189/13237) - the opcode in the MIR is the probe's identity, not the source.

*3. What the rules do to the bodies (every device load cached = the resident-stream bodies, 5660 / 7430 ns per chunk).* The
scorers run one rule set over the 56 probe rows, the two FA bodies and the six skinny ladders at once:

| rule set | probes (tll/tlm 1 sg) | FA 2/port 5660 | FA 1/port 7430 | skinny ladders 1/port, 3/port |
|---|---|---|---|---|
| the 10-31 rules (`--tgmem-core --mma-fp32 8 --mma-fp32-h 6`) | 10 / 24% | -6.4% | +9.9% | 11.2% / 7.0% |
| + `--store-fwd` | same | -8.2% | **-0.4%** | 11.2% / 7.0% |
| `--mma-issue 11.7 --store-fwd` (the MMA holds its own stream) | 8 / 8% | -6.0% | +15.7% | 14.3% / 24% |
| `--mma-port-hold 11.7 --store-fwd` (the MMA holds the port) | 8 / 8% | +26% | +17% | 14.3% / 23.6% |
| `--mma-port-hold 8 --store-fwd` | - | - | - | 12.4% / 6.2% (a fit) |

Reading. The probe-true rule (port hold 11.7 + store forwarding) is not a drop-in: with it the sim's remaining waits no longer hide.
At 2/port the measured body is 378 x 11.7 (the two streams' MMAs, 4423) + 1726 x 0.65 (every other instruction at one per clock,
1122) + 115 = 5660: **the hardware runs the pick's chunk with essentially no exposed wait**, the partner's MMAs cover every
latency; the sim under the same rule reads 7143 because both of its streams wait at the same program points (barrier lockstep,
TLD 37 per group x 43 softmax reads). At 1/port the body is 365 x 11.7 + 1774 x 0.65 = 5420 + **2010 ns of exposed waits**
(27%): tile-load latency at the softmax reads and the Q^T loads, dependent chains, four barriers; the sim under the new rules
exposes 3076 (FP32<-TLD 1547, MMA<-TLD 467, the rest small; the MMA<-MMA 897 is an accounting artifact of the hold). The skinny
ladders at 3/port refuse the 11.7 hold (+24%) because their other unit rules (core-wide convert unit, tile-load costs, the FP32
hold 8) were calibrated against an MMA priced at 10.6 + 8: the hold would have to be re-derived together with them, which is the
fleet-model job, not this one. What stands: the pick's residency is MMA-hold-bound with the stream's 330 ns as its only exposed term;
a half-simdgroup form (nsg 4) converges to the same stream-free chunk (5.20 vs 5.17 us) with 496 B of spill, so it is not a
candidate; the one lever at the pick is the 330 ns of stream latency per chunk (5.5%), and a prefetch of chunk i+1's K slices
during chunk i's PV is priced at that ceiling before it is built.

*4. The profile of the resident-stream bodies (`nsg8res`, `nsg4res` in `profile-kv8448-nb4`; `perf/fa-wait-vs-stall.py` joins the
sim's per-site waits, `nstream-sim --dump-waits`, with the profiler's per-site stall).* Hot-loop stall 769 ns per chunk per
simdgroup at 2/port (13.6% of 5.66 us; hidden by the partner, the wall says) and 2902 at 1/port (39% of 7.43 us: the 2.0 us above
plus the issue-rate difference). **The profiler charges a wait to the instruction AFTER the one that waited**: a float tile load
(13249), its FP32 consumer at distance 1 with 0.0 ns, the next FP32 with 66 ns (@1016-1018), the same at every TLD -> FP32 pair
(@268-270, @1700-1702); `--shift 1` moves each site's stall one instruction back before attributing it to a producer (the 11-01
afternoon reconciliation's "the loads' consumers barely wait" was read without the shift - its device-load figure stands in
magnitude, 220 ns at 1/port here, but every producer split in that section is off by one site). Shifted, at 1/port: waited-on
TLD 808 ns (sim 2041), FP32 225 (126), SPL_LD 313 (120), INT 174 (216), DLD 84 (65); MMA 159 against the sim's 974, which is the
hold's accounting artifact (a dependent MMA's 11.7 is counted as operand wait although the port hold would have held it). Per site
the sim exposes 36 ns at each distance-1 tile-load consumer; the hardware exposes 8-14 ns at most of them and 66 at one. At 2/port
the same: TLD 250 (sim 510), one 83-ns site, the rest ~11. **So the one-per-port residual, after store forwarding and the MMA
hold, is the tile-load latency the simulator exposes at the softmax's reads: ~36 per group in the sim, ~10 in the hardware** -
either the latency to a consumer right behind the load is shorter than the single-chain figure (the tll/ulf curves give L in
26-34 once the loop's own ~26 ns is subtracted, not the 47 read with a 5-ns tail; the table's 37 sits in that range, and the
profile says the exposed part at distance 1 is ~10), or the loads return in the order issued and the eighth of a burst is charged
little. A pointer-chase chain through threadgroup memory (load -> address -> load) measures L directly and is the next probe; the
sim then needs the exposed-at-distance-1 figure, not the chain figure, for tile loads.

What the 1/port residual was, in the end: three mechanisms the simulator lacked (store forwarding ~770 ns; the MMA issue hold,
which also tells where a load gets its cover; tile-load exposure ~1200 ns too high) and two measurement artifacts (the profiler's
one-instruction attribution shift; the pick's "within 1%" from two cancelling errors). None of it is a lever on the pick: the
pick's chunk is MMA-hold-bound with the K/V stream's 330 ns (5.5%) as its one exposed term, and a half-simdgroup form is not a
candidate (same stream-free chunk, more spill).

**The MMA port hold taken apart (2026-11-01 night, owner: "the contradiction sounds intriguing. How *can* we attack it? ... Attack the
ladder"; branch `exp/fa-decode-model`).** The contradiction: the mmx2 probes (above) said an MMA holds its PORT's issue for 16 clocks
(partner FP32 and INT fillers added in full at 2 per port), while the six skinny tiles at 3 per port run faster than that rule allows.
Desk check first - MMA count x 11.7 plus every other instruction at one clock, times three streams, against the measured 3-per-port
k-step: q4_0 1011 vs 887 (1.14), q4_K 1046/1000 (1.05), q5_K 1301/1126 (1.16), q3_K 1237/1106 (1.12), iq4_xs 1035/1062 (0.97),
q6_K 1231/1204 (1.02). Four tiles beat the strict sum, so the contradiction is in the hardware, not the simulator; iq4_xs and q6_K
only match because each carries a known extra cost (gather latency, register bfe). Four-step ladder, forecasts frozen before each run
(results `fa-model-oct31/mmx-resid-probe.txt`, `mmx3-probe.txt`, `mmxh-probe.txt`; probes `mmx3_*`, `mmxh_*`, `mmxo_*` in kernels.metal).

1. **The existing mmx2 probes at 3 and 4 per port.** The hold fails by filler CLASS: ns per filler on top of the MMAs at 1sg/2/3/4
   per port - FP32 fma 0.59/0.62/0.63/0.63 (never hides), INT sparse 0.66/0.36/0.26/0.30 (half-hides from two streams on), INT dense
   0.74/0.77/0.73/0.71 (the INT pipe's own rate, see 3), FP16 0.59/0.37/0.15/0.26 (hides). **Rule N: an MMA holds (a) a per-port MMA
   unit - MMAs of all streams serialize at 11.7 - (b) the port's FP32 pipe for its 16 clocks (the float accumulate) and (c) its own
   stream's issue; partner INT, FP16 and memory work issues meanwhile.** `nstream-sim --mma-unit 11.7 --mma-issue 11.7 --mma-fp32 11.7
   --mma-pipe -1`: 7.6/7.9/9.4/8.7% mean |err| on the mmx2 rows (port hold 7.6/10.6/17.0/15.7). The FP32 hold is the full 16 clocks
   (5.85 breaks the f-rows by 11-24%); the FP16 pipe is NOT held (h64 at 3/port 166.6 measured, 179 sim free, 209 held). Scores with
   rule N and no fitted constant: skinny 3/port 8.0% (the 10-31 fit `--mma-fp32 8 --mma-fp32-h 6` 9.2%), FA nsg8 2/port +3.4% (port
   hold +26%), tll/tlm 8/8/13/12%. Skinny 1/port 17.9% and FA nsg4 +15.7% are the one-stream exposure item: `--tld-lat 20` puts both
   FA bodies within 1% (+0.5/+0.8) but breaks the tll probes (20-23%) whose latency table it contradicts - the pointer-chase L probe stands.
2. **Memory ops under the MMAs (`mmx3_*`: 4 MMAs + N tile loads / tile stores / 2-byte stores / device loads with FP32-add consumers).**
   Per op at 1sg/2/3/4 per port: tile load 3.4-5.1 / 1.7-2.4 / 1.1-1.6 / 1.0-1.6 (at 3-4/port the core-wide tgmem unit is 78-81% busy:
   tile loads cost the unit, 0.9-1.0 each), tile store 2.7-3.5 / 0.8-1.6 / 0.6-0.9 / 0.6-1.0 (one slot, not hidden), 2-byte store
   1.8-1.9 / 0.7-0.8 / 0.5 / 0.4 (below a slot: half-hides), device load ~0.45 after its address add (half-hides). The strong 'memory
   issue is free under the hold' form is refuted. The unit saturates at **0.66 ns per 2-byte store** (s32 at 3-4/port), the sim had 1.2
   (fixed in TGM); TST16 3.9 is also too high (the S rows -8..-19% at 2-4/port).
3. **Heterogeneous streams (`mmxh_X`: (sg & 4) == 0 runs four MMAs, the rest a filler-only loop; `mmxo_X` filler-only everywhere).**
   Two findings. **The simdgroup -> port placement is a per-dispatch state**, not port = sg % 4: single dispatches (`--reps 1`) are
   bimodal, mmxh_H 509 us in 4 of 20 / 806 in 16, the (sg & 2) split 583 in 4 of 20, the (sg & 1) split never fast - under a fixed
   sg % 4 at most one split could be the one-plus-one placement. The slow mode (97-98 ns/iteration) is exactly two MMA streams sharing
   a port. bench's min-of-reps hides this; sample single dispatches for any heterogeneous kernel (the mix matrix's (sg & 4) rule holds
   only often). **The fast modes settle the hold**: MMA stream + INT stream on one port 64 ns (alone 57.7 and 55.6: 83% of the INT
   issue hides under the partner's MMAs), + FP16 stream 62 (90%), + FP32 fma stream 89.5 = 58 + 31 (blocked for the MMAs' 47 ns,
   only the 11 ns loop gap left) - rule N. Filler-only streams at 1/2/3/4 per port: FP32 48.8/88.7/129.3/169.9 and FP16 identical =
   one instruction per 0.63-0.65 ns per port, **FP16 does not dual-issue** (the 10-31 '0.39 ns per FP16 at 2/port' was FP16 hiding
   under MMAs); INT xor/shift/add chains 55.6/96.5/138.6/181.4 = 1.07 -> 0.87 ns per op: **the INT pipe runs one op per ~1.35 clocks
   with four streams**; the sim prices that stream 46/73/107/144 (-20..-25%), `--int-cost 0.87` recovers 15 ns of it.
4. **In situ, from the deletion ladder already measured** (arm 4 = no MMA, +48 FP16 adds, q3_K at the ceiling): hardware -12.1%, sim
   rule N -38.5% (full 1185, MMAs free 698 + 31). **The simulator matches the full skinny tile by two cancelling errors**: the MMAs'
   exposure too large, the dequant body (INT chains, converts) 25% too cheap - the same INT under-pricing as the INT-only stream. Grid
   (mma-issue x mma-fp32 x int-cost x xu, table in mmxh-probe.txt): halving the FP32 hold puts the MMA share right (-14%) but the
   mmx2 f-rows refute it; the skinny tiles' FP32-class ops are OTHER opcodes (q4_K 2276 x32 + 1038 x8 + 3312/3313, q3_K 3328 x32,
   q4_0 FP16 798/884) that were never probed under an MMA.

What this leaves, in order: (i) **FP32-class opcodes under an MMA** - mmx2-style fillers compiled to 2276/3328/1038 (the K-quant scale
arithmetic): if those are not blocked, the skinny MMA share and the full tile both land without a fitted constant; (ii) **INT chain
calibration at 2-4 streams** by opcode (17165/17880/11082 at 0.87-0.93 vs the table's 0.72-0.9), the dequant body's price; (iii) the
pointer-chase L and the one-stream exposure (both FA bodies within 1% with L 20); (iv) the placement mechanism (what decides a
dispatch's sg -> port map; homogeneous kernels are immune, heterogeneous phases inside one kernel are not). Scorers:
`probe-rule-score.py --probes mmx2,mmx3,tll,tlm --fa`, `skinny-rule-score.py`; sim knobs `--mma-unit --mma-pipe -1 --int-cost
--port-slot-fp16`. The pick's FA chunk composition (378 MMAs x 11.7 on the unit + one instruction per clock) is unchanged by all of
this: its MMAs serialize on the unit either way and its non-MMA work is FP32/INT in a two-stream mix the rule N sim prices at +3.4%.

**INT vs float, the core-wide extract unit, and the queued-FP32 rule (2026-11-01 late night, owner: "Probe the skinny, but first: int is
slower than float?"; results `rng-probe.txt`, `mmxq-probe.txt`).** Three results.

1. **INT is not slower than float.** Rings of 8 independent accumulators (one op per chain per step, 128 ops per iteration, `rng_*`): iadd
   0.66-0.71 ns per op at 1-4 per port, fadd/fma/half-add/xor the same - one instruction per clock per port for every class. The slow ops are
   the **immediate bit-field extract 17165 and the int<->float converts 12104/10225: one core-wide unit at one per clock for the whole core**
   (1 sg 214 ns, one per port 358, two 689, four 1339 for 128 extracts per stream: 0.65 ns per extract summed over the core; converts the same
   0.65). Shifts by immediate, the register shift 442 + bfe 17166 (~1.06 per op), adds and xors scale per port. The 'INT pipe at 1.35 clocks'
   reading of the INT-only stream was its one extract in three saturating that unit at 16 streams. `nstream-sim` XU = {CVT, BFEI} (was {CVT, BFE}):
   the INT-only stream 49/80/122/165 vs 55.6/96.5/138.6/181.4 measured. The skinny k-steps carry 34-36 converts plus 2-48 extracts: at 12 streams
   that unit alone is 211-640 ns of the 887-1204 ns ceilings (q6_K 53%, q4_0 49%, q3_K 30%, iq4_xs 20%).
2. **The skinny dequant's FP32-class ops under an MMA (`mmxo_Q*`, `mmxh_Q*`, `mmx2_q*`: the q4_K element expression = 16 x op 2276 + converts, the
   q3_K one = 16 x 3328 + 16 x 1028).** Heterogeneous fast modes: MMA + Q8 stream 72.6 ns against 'blocked like fma' 85.7 and 'free' ~62; in-stream
   at 2-4 per port the stall-form hold gives +14/+25%, moving the ops off the FP32 pipe -17/-23%. **Rule Q: the FP32 pipe is held for the MMA's 16
   clocks, but an FP32 op whose pipe is held is QUEUED - the stream keeps issuing, only a consumer of the result waits** (`--fp32-queue`): mmx2_q16
   +2/-7/-8%, mmx2_q3_16 +1/-2/-3%, the mmx2 fma rows 0-4% at 2-4 per port (dependent chains stall on the result either way), FA nsg8 +2.7%, mmx2
   group 6.6/7.7/7.0/5.6%. The same shape as store forwarding: issue does not wait, the consumer does.
3. **In situ the MMA coupling is now right and the body is exposed.** q3_K at the ceiling, no-MMA arm 4: hardware -12.1%, rule N+Q -15.0% (the stall
   form said -38%). But the full skinny tiles at 3 per port now come out 12-28% too FAST (q3_K 858 vs 1106, q4_0 673 vs 887, q6_K 898 vs 1204):
   **every earlier rule set's full-tile 'match' (8-9%) was the MMA over-coupling cancelling a dequant body priced ~25% too cheap** (the no-MMA body:
   sim 730 vs hardware ~972 for q3_K). The body is the one open skinny item, and it is now cleanly separated from the MMA.

Current rule set with no fitted constant (**rule N+Q**): `--mma-unit 11.7 --mma-issue 11.7 --mma-fp32 11.7 --mma-pipe -1 --fp32-queue`, XU = converts +
immediate extracts at one per clock core-wide, tgmem 2-byte store 0.66. What this leaves: (i) **the dequant body at 3 per port** - 300 instructions
per k-step per stream run at 1.08 ns each on hardware where no single unit the model knows saturates (port issue 60%, INT pipe 45%, tgmem 36%,
convert/extract unit 34% for q3_K): the 10-31 harness skeleton (`skel_*`) and the 8-arm deletion ladder at the ceiling are the targets, and the
shift 17168 (33 per q3_K k-step, class unknown: the probe's shift-by-immediate compiled to a multiply-add) is the first opcode to pin; (ii) the
pointer-chase L for the one-stream rows; (iii) the placement mechanism.

**No unknown units: the memory paths, the extract unit's membership and the skinny body (2026-11-02 small hours, owner: "We cant have unknown
units"; results `mem-probe.txt`, `rng-probe.txt`).** The q3_K body (no MMAs) ran at ~972 ns per k-step at 3 per port where the simulator, with every
unit it knew, said 730. Single-class rings at 1 sg / 1 / 2 / 4 per port (1 sg = one per port means per-port, 4x means core-wide) found the rest of the
unit inventory:

| unit | scope | rate | probe |
|---|---|---|---|
| issue | per port | one instruction per clock (0.63-0.66 ns), every class: iadd, xor, fadd, fma, half add alike | `rng_ia/ix/fa/fm/ha` |
| convert / extract unit | **core-wide** | one op per clock for the whole core: int<->float converts (12104/10225/...), immediate bfe **17165**, bfe from a 16-bit source **17168**, 16-bit shift **17195** | `rng_cv`, `rng_bf`, `rng_f3`, `rng_bf16` |
| register shift 442 + bfe 17166 | per port | ~1.06 ns per op | `rng_sr` |
| load line path | **core-wide** | ~2.2 128-B lines per ns (0.45 ns per line) shared by device L1 loads and threadgroup tile loads; a load costs the lines its 32 lanes touch, not its bytes (the compiler narrowed the uint2/uint4 loads to s32 and the 8/16-B strides still cost 2/4 lines) | `dldw1/2/4`, `tldo16`, `mixo` |
| store pipe | per port | ~2.6 ns per 2-byte store instruction (the table's 2.8) | `tsts2` |
| store line path | **core-wide** | ~3.1 lines per ns (0.32 per line): a 2-byte store at 16-B lane stride = 4 lines, a 16-B store at 64-B lane stride = 16 | `mixS8`, `tstv16` |
| MMA unit + FP32 pipe hold, FP32 ops queued | per port | rule N+Q above | |

Sharing (8 + 8 mixed rings at 4 per port vs the halves): stores + converts = max (separate); stores + tile loads 201 vs max 166 / sum 262 (mostly
separate); **tile loads + converts 159 vs max 96 / sum 188: the tile-load request path and the convert/extract unit share most of a unit**
(`--xu-tld 0.45`). Same-address stores are combined before they cost anything (fixed-address store rings run at 13 ns per 16 stores): store probes
need an address ring. `nstream-sim`: `--data-path 0.45`, `--store-path 0.32 --tst2-lines 4 --tst16-lines 16 --store-block 4`, `--xu-tld 0.45`,
`--xu-ops`, `--free-ops`; agx-pipes classes 17168/17195 as BFEI (core-wide); `skinny-rule-score.py` now passes `--tg 2` (the tile's two barriers
per k-step - every earlier skinny score ran barrier-free).

**Where the q3_K body's missing 25% went** (3 per port, hw body ~972, full 1106, no-MMA arm -12%): the measured units are each 20-45% busy and
move the sim by <3% - the body is not a saturated memory path. The barriers (+48 ns per k-step) and the two extract opcodes on the core-wide unit
(+30) and the tile loads' share of that unit (+26) take the body from 712 to 852 and the full tile from 859 to 947, with the MMA share right
(arm 4 -10% vs -12%); the convert/extract unit is now the sim's busiest at 73%. Skinny 3/port with the full set: q4_0 -3%, q4_K -6%, q5_K -6%,
q3_K -14%, iq4_xs -20%, q6_K -17% (mean 11.1%); FA nsg8 +4.8%; mmx2 6.6/7.7/7.0/5.6%. Skinny 1/port is now 29% too SLOW (the barrier at one
stream per port: the one-stream exposure item, which also holds FA nsg4 at +16%).

What this leaves: (i) the last 12-14% of the K-quant bodies at the ceiling and iq4_xs/q6_K at -17..-20 (the 17166 register bfe is 2.33 in the
table, ~1.06 measured per port; iq4_xs's constant gathers) - the next deletion target is the skeleton ladder, whose full body the sim matches
within 4% while mispricing the no-MMA (hw -19.5%, sim -5%) and no-A-store (hw -6%, sim +36%) arms: the A stores at 64-B lane stride are the 16-line
case; (ii) one stream per port: barriers and tile-load exposure at a single stream (pointer-chase L); (iii) the store-ring joins need
`mir2join --block` (small loops lose the largest-block pick to the prologue) before the store path can be scored on its own probes.

**The q4_0 skinny bit-trick dequant: built, measured, not adopted - the convert/extract unit is busy, not critical (2026-11-02 small hours,
owner: "q4_0 skinny sounds great!"; `GGML_METAL_FORM=2` on `kernel_mul_mm_skinny_q4_0_soa_f32`, results `q4bit-ladder.txt`).** The lever the
unit inventory suggested: the tile's 32 int->half converts and 24 immediate extracts per k-step ride the core-wide unit the simulator had as the
busiest (64%); forecast -14% at the ceiling with the unit freed. Built as a nibble-in-mantissa form (0x6400 | n = 1024 + n, exact; (h - 1032) =
n - 8, (h - 1152) = 16 (n - 8) for the bits-4-7 nibbles with d/16; one half product = the same single rounding as the current form, so the values
are bit-identical by construction; nibble pairs (j, j+4) share one half2 through 0x000F000F / 0x00F000F0, one `>> 8` per pack word).
Translator-checked with the runtime's function constants (`--cv 702=1 --cv 708=2 --cv 713=0 --cv 714=0`): the dequant block 161 -> 130
instructions, converts 32 -> 0, extracts 24 -> 4. **Measured: -2% at the ceiling (311.6/313.9 -> 304.8/308.5 us), flat at pad 4096, +3.5% slower
at the lone pad.** The first ladder edited `kernel_mul_mm_skinny_q4_0_f32`, which this shape does not run (the SoA type routes to the `_soa_`
kernel): check the pipeline name before timing a form.

What it teaches, and it is the hygiene lesson a third time: on the real k-steps (whole-loop joins, dequant block + MMA block) the simulator says
FORM 0 877 (hw 887), FORM 2 783 (hw 869); with the unit at two per clock both forms come out 780-782. In the simulator the unit is the 12% that
separates the forms; on the hardware it is ~2%. Both forms sit at ~870-890 where the MMA + FP32 + store composition gives 781: **the
convert/extract unit is busy but not critical in this tile, and the FORM 0 'match' was an over-critical unit covering the same ~11% body term
that q3_K is missing.** The unit's rate and membership stand (rings); its criticality in a mixed in-order body does not follow from its busy share.
The lone-pad loss is the new form's longer chain (half2 shuffles, the shared shift) where one stream per port is latency-bound. Kept in the source
as FORM 2 for the record; not adopted. Next for the body: the profiler on FORM 0 vs FORM 2 at the ceiling (where do the stalls move when 52
core-wide ops leave and the time does not), and the skeleton ladder's no-MMA / no-A-store arms.

**Profile of the two q4_0 forms and the interleaved schedule (2026-11-02; `perf/run-profile-form.sh`, `profile-q4bit-form{0,2}/`,
`GGML_METAL_FORM=3`).** The per-instruction profiler on FORM 0 and FORM 2 at the ceiling: stall is 8.6 and 10.2 of the kernel's 100 shares, the
issue table sums to 91 and 90. **At three streams per port the k-step equals the sum of the three streams' table issue costs** - the profiler's
view of the ceiling is three in-order streams that never overlap. The 52 core-wide ops FORM 2 removed carried ~10 ns of stall per k-step; the
wall moved 18-28 ns. Stall by class (FORM 0 -> 2, ns per k-step): MMA 16 -> 19, INT 11 -> 16, device load 11 -> 14, tile loads 7 -> 9, FP16 7 -> 8,
extracts 5 -> 2, converts 5 -> 0, FP32 2 -> 7 (the 1038 scale op), top site both times the 16-byte weight load. The convoy reading (the barriers
pull the streams into phase, so dequant phases and MMA phases alternate core-wide) motivated FORM 3: the next slice's dequant spread over the MMA
steps with the weight words fetched two slices ahead (same arithmetic, byte-identical). The compiler kept the 16 MMAs contiguous and put the
dequant after them; measured **+8% at the ceiling, +12% at pad 4096, +15% lone** (sim +46%). Not adopted, kept for the record. The no-barrier
deletion arm (-5.2% at the ceiling) already said barriers are not the convoy's cause; the deletion ladder's resistance (no single arm above 12%)
and the issue-table identity say the ceiling is a composition of the body's own serial structure at three streams, and the skeleton harness (sim
within 4% of its full body, no-MMA and no-A-store arms mispriced 4-6x) is the controlled place to take it apart. Two things stand from tonight
as kernel levers with a priced cap: the pick's FA K-stream prefetch (330 ns per chunk, 5.5% of the FA call at 2 per port, from the RES arm), and
FORM 2 in-graph on the q4 line (-2..-3% per ceiling call, +3.5% on lone-regime calls: net near zero, owner's call).

## Log
- 2026-11-02: profiler on FORM 0 vs 2 at the ceiling: issue table = 90% of the wall, stall 9%; FORM 3 (interleaved dequant) +8% ceiling / +15% lone, not adopted; the ceiling is a composition no single deletion breaks; skeleton ladder next. Section above.
- 2026-11-02 small hours: q4_0 SoA skinny bit-trick dequant (GGML_METAL_FORM=2): converts 32 -> 0, extracts 24 -> 4, k-step 161 -> 130 instr,
  measured -2% at the ceiling, +3.5% at the lone pad, forecast -14%: the convert/extract unit is busy, not critical; the sim's FORM 0 match was
  cancellation over the same ~11% body term as q3_K. Not adopted; profiler FORM 0 vs 2 is the next body probe. Section above.
- 2026-11-02 small hours: no unknown units (exp/fa-decode-model): rings classify every op - per-port issue 1/clock for all classes; the core-wide
  convert/extract unit carries CVT + 17165 + 17168 + 17195 and shares most of itself with tile-load requests; a core-wide load LINE path (2.2 lines/ns,
  device + tile loads, lines not bytes); stores = per-port pipe 2.6 ns + core-wide store line path 3.1 lines/ns (strided lanes = many lines); same-address
  stores are combined. With barriers (--tg 2) and the extracts on the unit the q3_K body closes from -27% to -12%, full -14%, arm 4 -10% vs -12%;
  skinny 3/port 11.1%, FA +4.8%. Section above.
- 2026-11-01 late night: INT is not slower than float (rings: every class one per clock per port); the immediate bfe 17165 and the converts are ONE
  core-wide unit (XU = {CVT, BFEI}); the skinny dequant FP32-class ops (2276/3328) under an MMA -> rule Q: the FP32 pipe is held but FP32 ops queue,
  only consumers wait (--fp32-queue): mmx2 6.6/7.7/7.0/5.6%, FA +2.7%, in-situ arm 4 -15% vs -12% hw; the skinny full tiles now 12-28% too FAST =
  the dequant body ~25% too cheap, exposed (every earlier 8-9% full-tile match was cancellation). Section above.
- 2026-11-01 night: the MMA port hold taken apart (exp/fa-decode-model): the hold is refuted - an MMA holds a per-port MMA unit,
  the FP32 pipe and its own stream (rule N: --mma-unit 11.7 --mma-issue 11.7 --mma-fp32 11.7 --mma-pipe -1), partner INT/FP16/memory
  issue meanwhile; skinny 3/port 8.0% with no fitted constant, FA nsg8 +3.4%; memory ops cost the tgmem unit (2-byte store 0.66);
  sg -> port placement is a per-dispatch state (heterogeneous probes bimodal); FP16 does not dual-issue; INT pipe ~1.35 clocks/op;
  in situ the sim's full-tile match is MMA-exposure-too-large x dequant-too-cheap cancelling (arm 4: -12% hw, -38% sim). Section above.
- 2026-11-01 evening: the one-per-port residual taken apart (exp/fa-decode-model): the stream priced with the body intact
  (GGML_METAL_PROBE_RES=1: 5.5% at 2/port, 12.9% at 1/port = 7.5 / 13 ns per load; the pick's 'within 1%' was two errors
  cancelling); probes: tile-load latency ~47 to any consumer, ~~an MMA holds the PORT's issue for 16 clocks (fillers of either
  stream add)~~ (REFUTED the same night at 3-4 per port: MMA unit + FP32 pipe + own stream), store forwarding (a store does not wait
  for its data at issue), ~~FP16 dual-issues across streams~~ (REFUTED: FP16 hiding under MMAs); the 2/port body
  = MMA holds + one instruction per clock with no exposed wait, the 1/port body carries 2.0 us of exposed waits; store-fwd puts
  the 1/port body within 0.4% under the old MMA pricing; the probe-true hold is not a drop-in (skinny 3/port +24%, the other
  unit rules were calibrated around the old MMA price); barriers cost 0% at 1/port with the stream resident. Profile: the profiler charges a wait to the NEXT instruction (--shift 1); shifted, the hardware exposes
  ~10 ns per tile-load group at the softmax reads where the sim exposes 36 = the residual's last piece; next probe = a tg pointer
  chase for L. Section above.
- 2026-11-01 evening: the batch-latency issue model built (nstream-sim --batch-lines / --batch-addr / --batch-width): the
  address-driven line model (K: one base, offsets 0..120 = one miss + 15 slices; V: four bases x two offsets twice; norms/scales/
  mask never open lines) lands 2/port within 1% at 300 ns and the mask arm right; 1/port stays +14% under every latency-shaped rule
  (the unit rule -2%): the one-per-port residual is the open mechanism; unit rule stays the forecast default. Section above.
- 2026-11-01 afternoon: the miss rule reconciled and probed (exp/fa-decode-model): the K/V loads' consumers stall 37 ns per chunk
  at 2/port (303 at 1/port) against the stream's 770 / 3300 cost - not latency at the consumers; one sim knob fits both residencies
  and six arms within 2% (each device load 4 ns on the core-wide tile unit, no misses: --dld-tgmem 4); the stream probe (tile-shaped
  loads, three body shapes to get there) REFUTED that as a mechanism: a load costs 1.6 ns of the unit, 41 ns per 16 under MMAs; the
  stream's cost is ~30 ns per load of exposed SLC latency in the load->extract->MMA chain (ldxmma - xmma from a 36 MB ring), which the
  in-order sim over-exposes (+48%/+77% at 450 ns). Rule kept as an effective fit; next = a batch-latency issue model. Section above.
- 2026-11-01: the barrier probe (exp/fa-decode-model): a threadgroup barrier = 32 ns at 1 and 2 per port, no drain, no device-load
  wait, a late simdgroup costs only its extra work; the compiler merges barriers with no tg-memory op between them; FA arm 3's
  ~150/barrier = 32 + arrival skew, reproduced by nstream-sim --miss-random (arms 3/6 at 0.930/0.869 vs 0.926/0.871); on the way:
  a 20-threadgroup dispatch fills 18 cores (steps 19/37/55 by threadgroup width), the FA nwg ladder REFUTED the 18-slot forecast
  (the 80-threadgroup FA uses 20 cores in strict rounds, within 1.6%; nwg 20 stays) = the small-grid placement item with a shape,
  no mechanism; stld at 2/port: barriers free. Section "The barrier probe" under FA decode.
- 2026-10-31 night: FA decode (exp/fa-decode-model): residency ladder = GGML_FA_Q24_NSG 8 vs 4 (1.44x both kv); chunk join
  (fa-chunk-join.py) + barrier-synced nstream-sim (--tg); the PV MMA opcode 2868 (and 2864) was unpriced -> sim -28% -> -11%
  at 2/port, +7% at 1/port; bench: 2868 = 2884 in cost, dependent MMA pairs cost nothing extra (pipe not pipelined); the tile at
  68% of the MMA roof; deletion ladder 8 arms (hook re-added + no-stream, no-QK-MMA, hoisted-Q^T arms): stream 13%, barriers 7%,
  softmax 3.5%, Q^T loads/table/mask <= 3%; with a per-tile miss rule the sim lands the pick's residency within 1% and the
  stream arm exactly, barriers under-priced (free sync vs ~150 ns drain); QK reorder forecast 'no gain' held (-0.3%); nsg 4
  ladder: stream 39%, barriers 8%; the '+60% on the no-stream nsg 4 body' was a probe-body mismatch (the arm lost 100 MMAs to
  folding): on its own body +1.4%; spill fill + store pair priced at 8.5 ns (spill probes); one rule set within 4% at both
  residencies; open: the miss rule is a count, tile-load latency ~22 ns not yet in the table. Section above.

- 2026-10-31 small hours: ADOPTED on prod (owner Oct 30 night: "I agree with your recommendation ... pull the brakes if something
  breaks"): hazard-interval fix a2d0c7217 both lines, manifest 424ac6dba = GGML_MM_SKINNY_HALFB=1 + GGML_FUSE_SMALL=63 on ud, q4 at
  60. Mint prodpick-nov01-halfb-{ud,q4}: 22/22 shas = the Oct 26 record, 0 fuse-alias hits, multi-slot + vision PASS both lines;
  ud f16 +1.0..1.6% at the controller rounds (the lever runs at widths 6-8 only), q4 within machine state. Replay gate halfbrg-oct31
  (record under the old flags, x3 under the pick): ud d30a59f643c8 x4 / 375 picks, q4 e3cb684c753a x4 / 309 picks, 0 desync. No
  brakes pulled. What the model did and did not do here: it priced the kernel (per call -3.6..-5.1%, inside the simulator's band)
  and named the lever; it could not price the lever IN THE GRAPH, where the result was set by grouping (mask 63's hazard
  serialization) - the op-interaction model (groups, hazards, exposed time) is the next target, item (3) under 'What this leaves'.
- 2026-10-29: stub opened after the Oct 27-29 prediction campaign (six `exp/m4-*` branches, one commit each; prefetch on the
  skinny tile refuted a third time; no model transferred to llama.cpp). Its timing host (`exp/m4-measurement-harness`
  41d5ffa8b) is a qualified ISOLATED timer; useful for calibration pairs, not for the target.
- 2026-10-30 night: first fit + intervention scorecard + residency ladder, section above. Branch exp/kernel-perf-model.
- 2026-10-31 evening: the per-instruction profiler at four residencies on q3_K and q4_0 SoA (`run-profile-pads.sh`,
  `stall-sites.py`, `stall-diff.py`): operand waits shrink from 65%/56% alone to 15%/9% at the ceiling while ready-not-issued
  time grows 5x; the simulator matches the lone split and has the port refusing ready streams 4x too rarely at the ceiling.
  Opcode 12288 (q3_K's uniform-operand bit-select, 32 per k-step) refuted by an in-kernel A/B: flat ladder with +24%
  instructions (the port's count rate is not the ceiling, second time). Deletion ladder (PROBE=4..8, MIR-verified): at the
  ceiling deleting the whole dequant is +6%, the A stores +4%, MMA -12%, B staging -8%, tile loads -6%, barriers -5%, DRAM -4%
  - not additive, no unit binding; the remaining skeleton runs at the full tile's 1300 ns per sg k-step, 40% slower than the
  q4_0 SoA tile with the same skeleton. Open = the port's service rule for ready simdgroups; next = the skeleton in the probe
  harness. NIGHT: arm 6 was DRAM-bound (fixed: dequant = 39-49% at every pad); the harness skeleton reproduces the real tile
  within 5-10% with and without the dequant; the simulator's miss is dequant x MMA; rule found: the 2884 MMA holds the FP32
  pipe ~5-6 ns (--mma-fp32) - harness error 16 -> 8%, K-quant tiles at 3/port -23..-31 -> -6..-15, q3_K/iq4_xs -22/-21 left;
  the q3_K remainder is one unpriced opcode among 17168 / 3328 (in-kernel A/Bs, `q3k-forms/`). LATER: 17168 ~1 clock, 3328 at table
  price (A/B flat), 17165 immediate-bfe 2.33 -> 0.9 (was the register form's price), 13555 constant gather = one slot + 25 ns (was
  classed as an int op); rule re-fit: 2884 holds FP32 8 ns, 860 6 ns -> sim within 5% on q4_0/q4_K/q5_K/q3_K at 3/port, iq4_xs/q6_K
  -13..-15, mean 7% at 2 and 3 per port, harness 7.6%. Below-source routes answered (AIR cannot pick opcodes; binary archive can).
- 2026-10-31 (mis-dated 11-01 in the commits and the mint TAG): half-B BUILT (GGML_MM_SKINNY_HALFB, b6fecdc19 + twin path): per call -3.6..-5.1%, 12/12 dumps and every graph
  sha canonical; in-graph the cast form (=2, cast + reset per op) is -4.3% t/s (the reset breaks the concurrency groups), the
  twin form (=1) needs GGML_FUSE_SMALL mask 63, which itself costs -4.5% on the width-8 round (new finding), lever +3.5% over 63,
  -1.2% net vs the pick. Not a win as the pick stands. Mask 63's 4.5% located: the twin tail serializes the skinny matmuls that
  shared a concurrency group under 60 (summed group walls 161.7 -> 169.1 ms/round, hiding 1.12 -> 1.07x; kernel time unchanged) -
  a hazard-tracking item on the fusion branch; fixed, 63 + lever ~ +2.5% over the pick. CHASED: the tracker's interval test
  `p1 >= q0` counted ABUTTING allocations as a hazard (upstream line); `>=` -> `>`: mask 63 28.25 (= 60), 63 + HALFB=1 29.12
  = +3.3% over the pick, sha canonical x9, 0 alias hits. ADOPTED on prod 2026-10-31 (manifest 424ac6dba; mint + replay gate clean, README 'The prod pick').
- 2026-10-31 small hours: three levers priced as arms 9/10/11 (lever-probes.txt): half-B-copy staging -3.4% (byte-identical,
  buildable via the Y16 copy), half accumulators -4..-5% (numerics), bit-trick q3_K dequant 0 (refuted in the real kernel: the
  five-op chain is already minimal). The dequant's share is structural; the large lever is fewer elements per lane = a layout decision.
- 2026-10-31 later: both candidate mechanisms probed. Skinny-pattern tg memory: strided tile loads +18%, A staging stores 2x the
  mul_mm pattern, the unit is core-wide, ~60% busy at the ceiling - not binding (sim with it: 883 vs 1250). Barriers (PROBE=3 arm,
  branch only): 5.5-8.5% of the k-step at every residency - real, not the gap. Remaining: ud tiles 23-33% slower at 3 sg/port than
  all measured units allow (q4_0 SoA within 6%); mechanism open.
- 2026-10-31 small hours: contention curve from the pad ladders (t_step x resident TGs = per-sg k-step at 1-4 sg/port: lone sg
  unaffected, 4/port = 1.6-2.1x); nstream-sim.py (N streams x 4 ports, per-port pipes, core-wide convert unit) matches N=1-2 and the
  DRAM-bound kernels, over-predicts q3_K/iq4_xs by 40-60% (real core overlaps ~1.7 pipes, sim 2.4). Refuted as the cause by probes:
  port issue rate (mixed dependent stream issues 1.1/clock), fetch (8-B FMAs at 1/clock), registers (flat to 80; spill cliff at 96:
  2.4x per instruction), selects, gathers. Found: convert/bfe unit is one per core. Open: tg memory under load + the per-k-step
  barrier between a TG's two simdgroups on different ports.
- 2026-10-30 night: the class matrix (owner: "you have the machine"). Port = f(simdgroup index), even/odd splits collide; three
  probe bodies were not what they claimed (folded int chain, 2-byte loads for tile loads, round for convert) -> mir-check.py
  checks every loop body against the backend MIR before timing. Pipes behind a port: FP32, FP16+MMA, INT+converts+bfe, tile
  load, tg store, device load; different pipes hide 76-100% of each other. Converts and bitfield extracts cost 3.5-4 clocks of
  port time (quarter-rate path), selects/adds/f16 mul/f32->half one, MMA 16, tile load 4, 2-byte tg store 4. Per-core load path
  37 KB/us from DRAM (the 9 KB/us/core is the chip share). pipe-ceiling.py: 5 of 7 skinny X within 6%; q3_K +30%, iq4_xs +20% open.
- 2026-10-30 evening: the mul_mm chase. The morning's MMA probes were folded by the compiler (8 MMAs where 32 were counted);
  clean probes: an MMA costs a port 16 clocks (10.5 ns), 0.38 MMA/ns/core = 7.8 TFLOPS = the FMA roof - no matrix unit on this
  GPU. The acch n64 tile is at 97-99% of it; the mm family stays closed. Unit costs for tile loads, staging stores and barriers
  measured; simulator MMA rule = one slot (the 11.7 spacing enforced over-predicts the skinny k-steps), validation re-scored
  (5 of 7 within 7%); the single-simdgroup MMA/ALU overlap is the open mechanism. Section above.
- 2026-10-30 13:00: dual issue settled - one simdgroup never dual-issues (FP32/FP16/INT ~~/MMA~~ all serial), the core has four ports
  at one instruction per clock with separate FP32 and FP16 pipes (mixed 7.7/ns vs 6.0), ~~MMA = four slots; the MMA pipe is ~4x
  what the mul_mm tiles reach - the mm 'roof' was the best kernel, not the hardware~~ (the MMA half RETRACTED the same evening:
  folded probes; MMA = sixteen slots, the tiles are at the roof).
- 2026-10-30 12:40: six cached points - no bits trend, repeats to 0.1%; misses are iq4_xs (LUT gathers) and q8_0 (wrong-shape join).
- 2026-10-30 12:10: THE T0 FORMULA: latency table from micro-kernels (perf/agx-latency), in-order k-step simulator over the
  MIR join (perf/kstep-sim.py); cached chain within 10% on four kernels with nothing fitted, stream within 14% on seven with one
  constant (200 ns); ceiling X = min(4 ports / issue time, 9 KB/us/core / bytes) within 15% on seven. Section above.
- 2026-10-30 11:05: PROBE=2 ported to the generic tile; its cached chain is 110-130 ns (not 70): t0 is a per-tile table,
  the exposed DRAM share a fifth of the k-step on all four kernels, X unmoved by the stream on all four. First milestone ends here.
- 2026-10-30 10:30: probe-arm ladders (half instructions: t0 +25%, X unchanged; no stream: t0 -24%, X +7%; regpad:
  residency only) and five more kernels: t0 is 91 ns (SoA tile) vs 142-170 ns (generic tile) = exposed DRAM latency; X tracks
  the weight stream (~9 KB/us/core), not any instruction class. Nine-kernel table above.
- 2026-10-30 09:12: residency-vs-grid design run (23 shapes): no staircase, R = f(grid) not lifetime, R(n) fitted, model
  +-8% at 8-64 TG/core, small grids over-predicted, the counter's small-grid reading is the open mechanism. Section above.
- 2026-10-30 02:15: fleet residency on all 92 rows (census traces replayed), the ud skinny ladders (own t0/X each), held-out
  scoring 13/17 within 5%; the earlier 'transfers within 2%' row corrected (assumed R was wrong on four shapes). Open items
  rewritten under 'What this leaves'.
