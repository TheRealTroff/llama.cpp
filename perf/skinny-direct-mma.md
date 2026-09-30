# Skinny tile without the A stage: dequantize straight into the simdgroup_matrix registers

Status: **PRICED 2026-09-30, owner decides** (branch `exp/skinny-direct-mma`, worktree removed; resume with
`git worktree add ~/play/llama.cpp-skinnydm exp/skinny-direct-mma` + `cmake -B build` with the prod options).
The idea works and is byte-identical; it is worth **-5.5 / -3.4 / -1.5% per call** on the three width-8 verify shapes
(ffn_down / up-gate / attn) and **~-0.5% on the q4 width-8 round** e2e (sha canonical `86213d038a29` in 4/4 runs). **In-graph profile (later the same day, last section): the per-call gain survives only on the
K=17408 shape (-4%) and is flat to +3% on every K=5120 shape; the round's -0.5..-0.7 ms is exactly the serialized in-graph
delta, nothing is hidden under concurrency - the per-call table is the warm-cache upper bound, not the lever's value.**
Built: `kernel_mul_mm_skinny_q4_0_soa_direct_f32` behind `GGML_MM_SKINNY_DIRECT=11` (q4 line, `FC_MUL_MM + 13`),
manifest entry PROPOSED (BI, q4). Sections below, in order: prescreen, per-call rounds 1-4, the profile, e2e, what is
open (the UD port, sized but not built). Stub text (the brief this session executed) follows unchanged; corrections to
it are marked **[corrected]**.

## The question

The verify-width 6-8 matmuls (`kernel_mul_mm_skinny_q4_0_soa_f32` on the q4 line, `kernel_mul_mm_skinny_t` over the
stored SoA rows on ud, `GGML_MM_SKINNY=6` / `GGML_MM_SKINNY_GEN=6`) run at 1.63-1.95x (q4_0) and 2.0-2.4x (UD formats)
their byte floor with DRAM at ~50% and the matrix unit mostly idle. Two months of levers say the wall is instruction
ISSUE on the one in-order stream per simdgroup, and the largest single line of that stream is the A stage: dequantize a
weight tile into threadgroup memory, barrier, `simdgroup_load` it back. Can the tile be dequantized directly into the
`simdgroup_matrix` A registers through `thread_elements()`, deleting the stores, the loads and the two barriers per
K slice - the form that took the quantized-K/V flash-attention tiles -38..-45% per call on 2026-09-06?

## Why this and not another tuning knob (read these first, in this order)

1. `perf/skinny-stall-attribution.md` (2026-08-27): the width-7 kernel is 77% issue / 23% DIFFUSE stall; the
   `dequant + A stage` block (offsets 0x38e-0x822, 138 static instructions, 8-byte ALU heavy) is 36.9 points of the
   capture, the MMA block 35.5. "There is no hidden memory wall to remove; the only lever of that shape is issuing fewer
   instructions."
2. `perf/skinny-staging-refuted.md` + `perf/skinny-grid-refuted.md` (2026-08-25): B-direct, double-buffered A and a
   doubled grid were all FLAT. They removed the round trip's latency and barriers but kept the instructions. This stub
   removes the instructions. Do not re-run those probes.
3. `perf/skinny-di-attribution.md` (2026-08-27): +15% instructions and 10% faster - per-instruction issue cost is a
   real axis (~25% between layouts of the same math). Prescreen the size histogram of the new loop, not just the count.
4. `perf/w8-decomp-sep18.md` (2026-09-18): the UD generic tile per K-step is 220 (q4_0) / 285 (q4_K) / 280 (iq4_xs) /
   415 (q5_K) instructions of which the MMA block is 61 in every form; the levers that took instructions out
   (B-split, plane fold, header-once) delivered exactly per-call at a constant stall share. Same law.
5. `perf/ext-at-width7-refuted.md`: the register-tile ALTERNATIVE (mul_mv_ext, MLX's 4x4 tile) loses above width ~5
   because its accumulators and shuffle reduction scale with width. This stub keeps the MMA - it changes how A reaches it.
6. `perf/ud-w4-ceiling.md` (2026-09-29): the width-4 scalar kernels sit at the memory/issue crossover; the same
   instruction budget rules the tile, only the tile is far from the memory floor, so removing instructions PAYS there.
7. The precedent: `perf/ud-model.md` step 16 B (search `thread_elements`) and `ggml-metal.metal` around the
   `TR_PAIR_B` / `TR_PAIR` lines in the Turbo4 FA kernel - a byte load + table lookup per tile per lane written into
   `mk[..].thread_elements()`, no scratch, no barrier; -38..-45% per call, byte-identical.

## The lane map (measured, do not assume)

`simdgroup_float8x8` and `simdgroup_half8x8`, M4 Pro (`perf/probe-thread-elements{,-half}.{metal,swift}`, a 30-line
Swift host; pyobjc is not installed): each lane holds two ADJACENT columns of one row,
`row = ((lane >> 1) & 3) + 4*(lane >> 4)`, `col = 2*(lane & 1) + 4*((lane >> 3) & 1)` (+0, +1). Writing via
`thread_elements()` round-trips `simdgroup_store` exactly (verified in both directions, half and float).

For the A operand (weights, rows x k) a lane therefore needs weight elements (row r, k, k+1) per 8x8 tile. In the SoA
planar layout (`[half scale x nblk][uint pack8 x 4*nblk]`, pack p = k 8p..8p+7 of one row) the pair (k, k+1) is two
adjacent nibbles of ONE uint. **[corrected 2026-09-30: a pack8 word holds 8 SEQUENTIAL k of one row, i.e. exactly ONE
8x8 K-tile's k range; the four lanes that share a tile row each take a different nibble pair of the same word, so the
word is loaded once per lane per tile-row and the four words of a 32-k block come as one `uint4` (needs
`ne00 % 256 == 0`, every Qwen3.8 projection). Per lane per 8x8 tile: `(word >> 4*lc) & 0xF`, `(word >> 4*lc+4) & 0xF`,
convert, `fma(nib, d, -8d)` - 6 instructions; not "one uint per 4 tiles".]** One half scale per 32 k per row.
`half2(nib - 8) * d` - roughly the FA case's cost. The stored UD rows (`IQ4_XS_SOA` etc.) have
the same pack shape with a table lookup (iq4_xs) or scale/min planes (q4_K/q5_K) - the width-4 kernels'
`kernel_mul_mv_kq_soa_impl` / `kernel_mul_mv_iq4_xs_soa_impl` show the exact per-format decode to reproduce.

## Byte identity

The skinny tile's arithmetic is `simdgroup_multiply_accumulate` over half A and half B tiles in k order, accumulated in
f32. If the register-dequantized A holds the SAME half values the staged path wrote to `sa` (same expression, same
rounding - the q4_0 `(a_t)(half)` cast, the UD readers' half scale) and the k order of the MMAs is unchanged, the output is
byte-identical by construction, as the FA precedent was. Gate it anyway: fixed-depth-7 shas on BOTH lines (`perf/
run-w8-decomp.sh` anchors; q4 `86213d038a29`-class at depth 3 / the depth-7 records in `w8-decomp-sep18.md`, ud
`ce826d8a3cbd` at depth 3), multi-slot split + long, and the controller arms through the replay gate. If the A tile
has to change its rounding (e.g. a per-block scale folded into the accumulator, the FA step 16 C trick), that is
NUM-TG and priced pairwise (`kld-reference-limits`), a separate step - do the byte-identical form first
(`owner-trajectory-wariness`).

## Plan

1. **Prescreen before any GPU run** (`metal-kernel-prescreen`; the Metal Toolchain must be present -
   `xcodebuild -downloadComponent MetalToolchain` after every Xcode update). Standalone `.metal` with the new loop for
   q4_0 SoA at 32 rows x 8 cols x 64-K slice: spill and text vs `kernel_mul_mm_skinny_q4_0_soa_f32` (0 spill, 52 regs,
   ~438 offline instructions). The register risk is the lane-held A tiles across the slice: 8 k-tiles x 4 row-tiles per
   simdgroup if all are held at once - sweep how many tiles are live (dequantize-and-multiply per k-tile, no more than
   the MMA needs). A form that spills or is not clearly shorter than the staged loop ends here.
2. **Build behind a flag on the q4 line first** (`GGML_MM_SKINNY_DIRECT=1`, pipeline name suffix `_direct`, the
   function-constant pattern of `GGML_MM_SKINNY_BSPLIT`): `test-backend-ops test` for `Q4_0_SOA` at widths 6/7/8 with
   `GGML_MV_REPACK=2` (test buffers; `=1` silently declines - `shortk-head.md`), route read from the run's own stderr.
3. **Per call**: `test-backend-ops perf`, the three round shapes at n=6/7/8, interleaved x2, against the staged tile;
   two arms identical to the microsecond = routing alarm. Then the census (`perf/kernel-census.sh`, PHASE=decode) on a
   profiled run: issue/stall pair and the size histogram - if time drops less than the instruction count, read the
   stall column before iterating.
4. **e2e**: `run-w8-decomp.sh` anchors, `LINES="q4 ud" DEPTHS=7` (every verify at width 8), sha gate as above. Run the
   harness under `bash -c` (`LINES=` on a zsh command line is the terminal-height integer) with `B=` exported to the
   experiment tree (`harness-tree-and-live-edit-traps`).
5. **Then the UD formats** (`kernel_mul_mm_skinny_t` over the stored rows): same body, per-format decode from the
   width-4 readers; the q6_K head tile pair form (`GGML_MM_SKINNY_Q6K`) shows how the K-quant header is decoded once
   per step. Expect the larger win here (2.0-2.4x floor today).
6. **If it pays, the row count per threadgroup is free again** (no shared memory pins 32 rows x 2 simdgroups): sweep it
   last, single digits at best (`skinny-tpr-bsplit.md`: 16 rows per simdgroup was optimal for the STAGED form).

## What would refute it

Spill at any live-tile count that keeps the MMA fed; or a loop whose instruction count is not clearly below the staged
one (the dequant itself is ~60% of the A-stage block - if the stores/loads/barriers were a small share of the 138
instructions, the saving is small; count them in the prescreen first: `agx-spill-probe.py --keep` + `agx-disasm.py
--json`, diff the loop's size sequence against the staged kernel's). Record a refutation with the same care as a win.

## Prescreen results (2026-09-30, `perf/skinny-direct-prescreen.metal`, `metal-kernel-prescreen`)

Standalone file: `skinny_S` = the staged kernel with plain constant args and the pick's bsp=2 B stage, `skinny_D_b*_w*_p*_t*` =
the direct forms (b: 0 B staged / 1 sb double-buffered, one barrier / 2 B direct from src1; w: 1 uint4 / 0 four uint loads;
p: explicit next-block prefetch; t: nibble-pair form). Metal Toolchain 27.1, `applegpu_g16s`, `agx-spill-probe.py` +
`agx-disasm.py --json`. **Every form 0 spill** (the live A tiles per lane are the two the MMA needs; the compiler hoists
the uint4 loads itself). Static counts (whole kernel; the per-slice loop is fully unrolled, so deltas are per K-step):

| form | text | instrs | per-pair unit (between two MMAs) |
|---|--:|--:|---|
| S staged control (bsp=2) | 3096 | 367 | (A stage: ~135 = 8 half4 dequants + 8 `sa` stores + 16 `simdgroup_load` + 2 barriers) |
| D b0 t0 `(half2(nib) - 8) * d` | 2850 | 345 | 8: 2 shift, 2 and, 2 cvt, packed sub, packed mul |
| D b0 t2 `fma(half2(nib), d, -8d)` | 2744 | **317** | **6**: 2 shift, 2 and, 2 (cvt+fma) |
| D b0 t3/t4 exponent-bias trick (`0x6400 | nib`, sub 1032) | 2904 | 344 | 8 - the compiler's re-lowering, no gain |
| D b0 t6/t7 `extract_bits` | 3010/2744 | 361/317 | canonicalized to the same shifts + masks (ushort offsets add converts) |
| D b0 t8/t9 16-bit shift spellings | 2894 | 332 | 9 |
| D b0 t1 `constant half2[256]` by byte | 2432 | **280** | 3-4: bfe, constant load, mul (loads batched ahead of the MMAs) |
| D b0 t5 the same table staged in threadgroup (`sa` is free) | 2562 | 295 | 4 with a threadgroup load |
| D b1 (sb double-buffered, one barrier) | 2870 | 346 | = b0 + 1 |
| D b2 t2 B direct (16 scalar y loads per lane per slice, no shmem, no barrier) | 2578 | 301 | b0 t2 - 16 |
| D b2 t1 | 2270 | 264 | |
| D *_p1 explicit prefetch | +40 | | branches around the conditional loads; the plain form lets the compiler hoist |

Two facts the counts settle: (1) the direct `half2` dequant costs the same per ELEMENT as the staged `half4` one (4/element),
so the plain form saves only the stores/loads/barriers (-22); the fma form is what makes the A side cheaper (-50, i.e. ~-14%
of the K-step); the 4-instruction nibble extraction (two variable shifts + two masks) is the floor from source - no
spelling reached a single bit-field-extract. (2) The table forms are the only way below 6 per pair, at a device (or
threadgroup) load per tile per lane from a 1 KB footprint - `w8-decomp-sep18.md` lever 2 measured exactly this
`constant half2[256]` form at **+2..+4%** on the iq4_xs tile against arithmetic (constant-cache footprint), so the prescreen
ranks it first and the timing pair decides; the fma form is the safe primary.

In-tree (`ggml-metal.metal`, the same constants as the pick, `FC_MUL_MM+8 = 2`): staged 390 instructions (= the Sep 18
record), direct fma (`DIRECT=1`) 344, constant table (2) 307, threadgroup table (3) 322, B direct (11/12/13) 331/294/309,
all 0 spill. `test-backend-ops test` vs CPU at widths 6/7/8 (21 built-in shapes + the 18-case fixture): all forms pass,
pipeline `kernel_mul_mm_skinny_q4_0_soa_direct_f32` read from each run.

## Per-call timing, round 1 (2026-09-30, `perf/run-skinny-direct-percall.sh`, `kvquant-experiments/results/skinny-direct-sep30-percall`)

`test-backend-ops perf`, `GGML_MV_REPACK=2` + the pick's skinny flags, arms interleaved x2, medians, the pipeline name
read from every timing invocation (staged arm `kernel_mul_mm_skinny_q4_0_soa_f32`, every other arm `..._direct_f32`).
`DIRECT=` 1 fma / 2 constant table / 3 threadgroup table, +10 = B direct.

| width, shape (m x k) | staged us | 1 fma, B staged | 2 table | 3 tg table | **11 fma, B direct** | 12 | 13 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 8, 5120 x 17408 (ffn_down) | 360.6 | +7.4% | +13.4% | +11.9% | **-5.7%** | +2.0% | +10.0% |
| 8, 17408 x 5120 (ffn_up/gate) | 311.6 | +3.1% | +10.1% | +8.4% | **-3.5%** | +2.4% | +7.9% |
| 8, 6144 x 5120 (attn) | 123.7 | +5.6% | +11.0% | +6.4% | **-2.2%** | +1.0% | +5.9% |
| 6 and 7 | same pattern within 1 point at every shape | | | | -2..-5% | | |

**The static ranking inverted.** The fma form with the staged B stage has 46 fewer instructions per K-step than the staged
kernel and runs 3-7% SLOWER; the table forms (fewer still) slower again (the constant-footprint effect of
`w8-decomp-sep18.md` lever 2, reproduced: a 1 KB table by runtime byte loses to arithmetic). The only form that pays is
the fully direct one - no threadgroup memory in the loop, no barriers - and it pays 2-6%, a third of its 15% instruction
saving. Reading: with B staged the two barriers per K-step remain, and the direct form issues its `uint4` pack loads AFTER
the barrier (the staged kernel prefetched the next slice's words before its MMAs, so its A stage never waited on DRAM);
the compiler does not hoist device loads across `threadgroup_barrier`. Without barriers the hardware overlaps the loads
across iterations and the instruction saving shows through, partially.

Two source-order probes settled by the offline stream: dequantizing the whole 32-k block (8 A tiles live) or the whole
K-step (16) before the MMAs compiles to the SAME instruction stream as the per-tile form (byte-identical / a register
renaming) - the scheduler already places the dequant where it wants; no "live tiles" lever exists here. Explicit
next-block prefetch of the pack words (`DIRECT=1xxx`) costs +40 instructions per K-step (the conditional loads).

## Per-call timing, round 2 (2026-09-30, `skinny-direct-sep30-percall-r2`; digits as the kernel decoded them at that build:
ones pair form, tens B side, hundreds ISSUE GRANULARITY (since repurposed, see round 3), thousands explicit prefetch)

| width 8, shape | staged | 11 fma+B direct | 21 fma, sb double-buffered | 211 (K-step granularity, B direct) | 1001 prefetch | 1011 | 1021 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 5120 x 17408 | 360.5 | **-5.9%** | +5.3% | -4.2% | +11.8% | +20.2% | +6.7% |
| 17408 x 5120 | 313.0 | **-4.1%** | +1.7% | -3.0% | +5.1% | +10.9% | +6.5% |
| 6144 x 5120 | 121.9 | -1.8% | +6.3% | -0.2% | +9.0% | +10.2% | +9.5% |

- 11 reproduces round 1 (-5.7/-5.9 on ffn_down across the two rounds); 211 is the same stream as 11 (a register renaming)
  and times the same within noise - the granularity digit is a no-op, dropped.
- **Explicit prefetch is refuted in this form** (+5..+20% at every shape, worst with B direct): the 40 extra instructions
  plus the doubled live word set cost more than the latency they hide; the compiler's own scheduling of the plain loads
  is better. Do not re-add it.
- The double-buffered `sb` (one barrier per K-step) lost 2-6% AND failed the compact test shapes: its second buffer sat
  past the getter's 5120-byte threadgroup allocation (fixed in the getter afterwards; the 18-case fixture passed by
  luck - the compact `m=256, k=512` cases caught it). Re-timed in round 3 with the right allocation.

## Per-call timing, round 3 (2026-09-30, `skinny-direct-sep30-percall-r3`; hundreds digit now = 4 row tiles per simdgroup,
one simdgroup per 32-row threadgroup, `nsg` from the pipeline; `sb` double-buffer with the right 6144-byte allocation)

| width 8, shape | staged | **11 fma + B direct** | 21 sb double-buffered | 101 fma, 4 row tiles, B staged | 111 fma, 4 row tiles, B direct |
|---|--:|--:|--:|--:|--:|
| 5120 x 17408 | 361.2 | **-6.0%** | +4.6% | +20.4% | +28.4% |
| 17408 x 5120 | 311.6 | **-4.0%** | +5.8% | +6.3% | +10.0% |
| 6144 x 5120 | 122.0 | -1.3% | +5.0% | +15.5% | +17.8% |

- 11 reproduces for the third time (rounds 1/2/3 on ffn_down: -5.7 / -5.9 / -6.0).
- **4 row tiles per simdgroup refuted**: 482 instructions for 32 MMAs (15.1 per MMA vs 20.6) and 0 spill, yet +10..+28%.
  One simdgroup per threadgroup halves the in-flight simdgroups per core at the same threadgroup count; the stream that
  had 2 partners to hide its dequant->MMA dependencies now has one. The FA rule (`fa-long-context.md`, "add simdgroups
  before registers") holds for the tile: instruction economy per MMA does not pay when it costs occupancy. Do not retry
  this as 4 row tiles x 2 simdgroups (64 rows per threadgroup) without first checking the threadgroup count per core at
  ne01 = 5120 (80 threadgroups over 20 cores).
- Double-buffered `sb` (one barrier per K-step, B staged) +5% everywhere: with A direct the B stage's barrier is not the
  cost, the barrier-locked issue pattern is - see the profile section.

## Per-instruction profile (2026-09-30, `perf/run-skinny-direct-profile.sh`, `kvquant-experiments/profiles/skinny-direct-sep30-prof`;
ffn_down 5120 x 17408 at width 8, gpudebug replay, `shaderprof-table.py`; the `cost` column is the profiler's per-opcode
apportioning model, `cost2` (stall) the measured one - `metal-gpu-profile`)

| arm | static | hot-loop rows | issue / stall | hot size histogram (4/6/8/10/12/14 B) | 14 B (loads) stall | 12 B stall | top stall sites |
|---|--:|--:|--:|---|--:|--:|---|
| staged | 390 | 228 | 82.6 / 17.4 | 41 / 44 / 32 / 28 / 43 / 40 | 5.1 | 4.9 | a load 2.7, a 10 B op 2.1, an MMA 1.1 |
| direct 11 (fma, B direct) | 329 | 159 | 86.0 / 14.0 | 3 / 51 / 32 / 3 / 48 / 22 | 0.4 | 8.5 | the MMAs, 0.6-1.4 each, 70 B apart |
| direct 111 (4 row tiles, 1 sg) | 482 | 281 | 71.2 / 28.8 | 1 / 65 / 88 / 3 / 96 / 28 | 2.5 | 17.5 | the MMAs, 1.0-1.8 each |

What it says:
- The direct form removed 30% of the hot loop (228 -> 159 rows per K-step, loads 40 -> 22, the 4 B/10 B address and
  store families 69 -> 6) and the kernel is STILL issue-bound (86/14); time moved 6%. The issue share is not a count of
  instructions - the 16 MMAs per K-step per simdgroup carry a fixed multi-cycle issue cost that the dequant stream used
  to overlap only partly and now overlaps a little better. The kernel sits at ~1.7x BOTH floors (byte floor 199 us at
  252 GB/s, MMA roof ~205 us at the measured 3.48 T MAC/s): the in-order stream pays the dequant issue and the MMA issue
  in series, and the direct form shortened the first term by a third.
- The residual stall moved from the loads (5.1 -> 0.4: the staged kernel's one hot load at 2.7 is gone) onto the MMAs
  themselves (4.9 -> 8.5): each MMA waits on the operand it was just handed. Two simdgroups per threadgroup do not hide
  that chain; one (form 111) doubles it (stall 28.8, +28% time). The lever left is more resident simdgroups, which is
  what round 4 (four simdgroups per 64-row threadgroup, `DIRECT=211`) tests - the compiler will not reorder the
  dequant->MMA chain from source (the granularity spellings compiled to the same stream).

## Per-call timing, round 4 (2026-09-30, `skinny-direct-sep30-percall-r4`: the geometry arm)

| width 8, shape | staged | **11** (2 sg x 16 rows) | 211 (4 sg x 16 rows, 64-row threadgroup) |
|---|--:|--:|--:|
| 5120 x 17408 | 363.3 | **-5.5%** | -5.1% |
| 17408 x 5120 | 315.4 | **-3.4%** | -2.6% |
| 6144 x 5120 | 124.9 | -1.5% | -0.2% |

Four simdgroups per threadgroup (same per-simdgroup stream, 0 spill, 331 instructions) times within a point of two:
resident-simdgroup count is not the residual either. **The direct form's per-call value is settled: -5.5 / -3.4 / -1.5%
on the three width-8 shapes (fourth reproduction on ffn_down: -5.7 / -5.9 / -6.0 / -5.5), byte-identical by
construction, `GGML_MM_SKINNY_DIRECT=11`.** What is left in the kernel is the MMA issue stream itself plus the operand
chain each MMA waits on; no source-level reordering, geometry or prefetch changed it. The next lever of that shape is not
in this kernel: a fatter B tile per weight stream (n16 already exists for 9-16 columns) or fewer MMAs per byte.

## e2e (2026-09-30, `perf/run-w8-decomp.sh` STEPS=anchor, q4 line, fixed depth 7 = every verify at width 8, the pick env,
chat benchprompt, 300 tokens, control / direct / control / direct; `kvquant-experiments/results/skinnydirect-e2e-*`)

| arm | t/s | acc | round (dec_syn_tg + draft_call) | sha |
|---|--:|--:|--:|---|
| control r1 (first load) | 30.57 | 41.7% | 122.5 (107.5 + 15.1) | 86213d038a29 |
| `DIRECT=11` r1 | 31.54 | 41.7% | 121.3 (106.7 + 14.6) | 86213d038a29 |
| control r2 | 31.37 | 41.7% | 122.0 (107.3 + 14.7) | 86213d038a29 |
| `DIRECT=11` r2 | 31.52 | 41.7% | 121.5 (106.9 + 14.6) | 86213d038a29 |

**Byte-identical in the real graph** (the canonical q4 depth-7 chat-lineage sha in all four runs) and **~-0.5% GPU wait
per round** (107.4 -> 106.8 ms), t/s +0.5% on the warm pair. ~~Why -4% per call is -0.5% per round: the Sep 18 buckets
put the q4_0_soa matmuls at 93 of 142 SERIALIZED ms per round while the wall round is 107 ms - the graph already hides
~35 ms under concurrent encoders, so a shorter matmul mostly shortens the hidden part.~~ **WRONG, measured the same
afternoon (last section): nothing is hidden - the serialized in-graph saving is -0.5 ms per round and the wall moved -0.7;
the isolated per-call gain simply does not reproduce in the graph on the K=5120 shapes.** (The 142-vs-107 comparison
was also apples to oranges: the 142 includes the drafter's ~15 ms, which runs inside `draft_call`, not `dec_syn_tg`.)
Class BI: the flag is free to
take; the record is the per-call table, not the round. Route proof in the server: the `-lv 3` e2e logs carry no
pipeline-compile lines (DEBUG level); a 16-token `-lv 5` run of the direct arm (`skinnydirect-routeproof-*.server.log`)
is the record: `compiling pipeline: base = 'kernel_mul_mm_skinny_q4_0_soa_direct_f32' ... bsp=2_dir=11` loaded, and no
`kernel_mul_mm_skinny_q4_0_soa_f32` line anywhere in the run (every width-6..8 q4_0 SoA matmul took the direct tile).

## In-graph profiled per call (2026-09-30 afternoon, owner: "That's nice experiment. Let's do it."; `perf/run-skinny-direct-ingraph.sh`, `kvquant-experiments/results/sdmprof-{ctl,dir11}-r{1,2}-q4-d7-*`, prod-side tool `perf/metalprof-ab.py`)

The question the e2e section left: is the isolated -5.5 / -3.4 / -1.5% per call PRESENT in the graph and absorbed by
concurrent dispatch, or ABSENT in the graph? Under `GGML_METAL_PROFILE=1` every op is its own encoder, so nothing overlaps
and the per-shape us/call is the kernel's in-graph time; if the serialized delta equals the wall delta, nothing was hidden.
Control / direct / control / direct, q4 line, fixed depth 7, the pick env, chat benchprompt, 300 tokens, build `23ec2a88f`;
each arm = unprofiled anchor + profiled run. Every arm sha `86213d038a29`.

| arm | wall GPU wait / round (anchor) | serialized decode GPU / round | of which m1 q4_0_soa |
|---|--:|--:|--:|
| control r1 | 105.2 ms | 134.4 | 89.67 |
| direct r1 | 104.5 (-0.7) | 134.2 (-0.2) | 89.47 (-0.21) |
| control r2 | 105.4 | 135.0 | 90.17 |
| direct r2 | 104.7 (-0.7) | 134.1 (-1.0) | 89.39 (-0.78) |

Per width-8 shape, in-graph us/call (the direct tile is only routed at widths 6-8; the w=2/w=4 rows of the same arms
are the noise floor: ctl-vs-ctl within 0.5% per shape, one at +1.7%; dir-vs-dir within 0.2%):

| weight s0 [K, N] | role | calls/round | ctl us | dir us | in-graph delta r1 / r2 | isolated (rounds 1-4) | ms/round |
|---|---|--:|--:|--:|--:|--:|--:|
| [17408, 5120] | ffn_down | 64 | 345-347 | 332 | **-3.7 / -4.2%** | -5.5% | -0.8..-0.9 |
| [5120, 17408] | ffn_gate, ffn_up | 128 | 295-296 | 297 | +0.8 / +0.3% | -3.4% | +0.1..+0.3 |
| [6144, 5120] | attn out | 64 | 133-135 | 131 | -1.0 / -2.9% | (not timed) | -0.1..-0.25 |
| [5120, 6144] | attn q/kv | 48 | 118-119 | 122 | +3.4 / +2.7% | -1.5% | +0.15..+0.2 |
| [5120, 10240] | (K=5120) | 48 | 181-182 | 184 | +1.4 / +1.1% | | +0.1 |
| [5120, 12288] | (K=5120) | 16 | 213-214 | 218 | +2.1 / +1.9% | | +0.07 |
| [5120, 248320] | lm_head | 1 | 3686-3692 | 3729 | +1.2 / +1.0% | | +0.04 |

**Reading.**

1. **Nothing is hidden.** The serialized in-graph saving is -0.2 / -1.0 ms per round and the wall moved -0.7 / -0.7 ms:
   what the kernel saves inside the graph reaches the wall in full. The e2e section's "35 ms hidden under concurrent
   encoders" explanation is struck; concurrency is not why -4% per call became -0.5% per round.
2. **The isolated per-call number does not reproduce in the graph except on the K=17408 shape.** ffn_down keeps most of
   its isolated gain (-5.5% -> -4%); every K=5120 shape - gate/up at 128 calls and 38 ms per round, the largest bucket -
   is flat to +3% SLOWER in the graph against an isolated -3.4 / -1.5%. The tile's whole in-graph value is the down
   projection's ~-0.85 ms, minus ~0.4 ms given back on the K=5120 rows.
3. **So the per-call table above is a warm-cache, one-op-in-a-loop upper bound, not the lever's value.** `test-backend-ops
   perf` repeats one matmul on the same buffers; in the round each weight is streamed once, cold, between other ops.
   Why the K=5120 shapes lose their gain in that setting and the K=17408 shape does not is OPEN (both stream the same
   ~50 MB; the direct form's profile residual is each MMA waiting on its own operand chain, the staged form's prefetch
   is gone - a plausible cold-weight sensitivity, not shown). A cold-weight per-call harness (rotate through more weight
   copies than the SLC holds) would separate cache state from shape; not built.
4. **For the UD port decision:** the sizing in the "Open" section assumed the isolated ratio carries into the round. It
   does not on this line; price any UD form by the in-graph profiled pair (`perf/metalprof-ab.py`), and expect the
   ffn_down shape to be where a register-direct A tile pays.

Method captured: `perf/run-skinny-direct-ingraph.sh` (the ABAB driver over `run-w8-decomp.sh`'s anchor + metalprof steps) and
`perf/metalprof-ab.py` on prod (two profiled logs -> per-bucket and per-shape deltas; run ctl-vs-ctl first for the floor).

