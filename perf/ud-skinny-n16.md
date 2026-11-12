# The ud line at verify widths 9-16: a 16-column generic skinny tile (2026-11-12 night, owner: "I believe we have some work to do at width 9-16 on the UD line")

Status: **BUILT, bitwise identical to the route it replaces, NOT in the pick.** `GGML_MM_SKINNY_GEN_N16=1` (default off) is a `proposed` entry of the ud manifest, class BI; branch `exp/ud-skinny-n16` off prod `84c505159`, worktree `~/play/llama.cpp-udn16` with its own build. The pinned width-16 round on ud goes **348.6 -> 216 ms (-38%)** at 8K with the record text. Merge and pick are the owner's.

## What was wrong

`perf/dspine.md` (the width-16 census, 2026-11-12): the ud round at width 16 was 363 ms against q4's 206, and 285 of its 384 serialized ms were the large matmuls at 2.4x their width-8 call. q4 has a fused 16-column tile for its `Q4_0_SOA` rows (`GGML_MM_SKINNY_N16=1`); ud's skinny tile (`kernel_mul_mm_skinny_t`, the generic-format one) stops at 8 columns. Reading the route (`ggml_metal_library_get_pipeline_mul_mm`): at 9..16 columns every stored ud format ran the **64x32 prefill tile** `kernel_mul_mm_<type>_f16` with the bounds-checked store (8192 B of threadgroup memory), i.e. MMA work for 32 columns to produce 9..16 (the clamped loads redo the last column), behind a contiguous f32 -> f16 cast of the activations and a concurrency reset per op (`GGML_MM_F16B`).

## The kernel

`kernel_mul_mm_skinny_n16_t` (`ggml-metal.metal`, after the generic tile's instantiations): the generic tile with two B tiles, the form of `kernel_mul_mm_skinny_q4_0_soa_n16_f32`. 32 rows x 16 columns x K-slice 64, 64 threads / 2 simdgroups, one weight stream and one dequantized A tile, four float accumulators per simdgroup, 4096 + 2048 B of threadgroup memory. The A stage is the 8-column tile's (the same `dequantize_soa_mm` / pair readers under the same constants: KQ2, Q5K, Q6K, the iq4_xs header fold, exact scale). The B stage is 4 threads per column with four `half4` loads from the f16 twin (`GGML_MM_SKINNY_HALFB=1`, no cast and no reset) or four `float4` loads rounded through half. Eight instantiations: q4_K, q5_K, iq4_xs, q6_K, q3_K, iq4_nl, iq3_s (stored SoA or block) and q8_0. No split-K, no float-product form, no staged iq4 table - the getter keeps those off for it.

Route: `ggml_metal_op_mul_mat`, the generic skinny gate takes `ne11` 9..16 under the flag for the same type list as widths 6-8. It needs no scratch, so there is nothing for the allocation query to disagree with (the F16B scratch stays reserved and unused).

A separate template, not a column parameter on the tuned 8-column tile: the 8-column kernels' source is untouched (the flag-off proof below).

## Identity

- **The tile against the route it replaces: 1852 / 1852 seeded `MUL_MAT` dumps bitwise identical** under the ud pick env (`perf/udn16-harness/ident.sh`, `GGML_TEST_SEED=7 GGML_TEST_DUMP`), 58 n16 pipelines compiled in the candidate arm. 176 new eval cases: every stored ud format and the block formats the ud file keeps, 9..16 columns, tail rows (37, 48), the two real projection shapes, folded batches of 12 and 16 columns.
- Why it holds: both kernels multiply half x half into float accumulators in 8-K MMA steps in ascending K, from the same dequant function and the same half-rounded activations. Tile shape does not enter, and neither does the operand order (the mul_mm tile computes B x A, the skinny tile A x B). On the ud line the skinny tile and the mul_mm tile are one numerics class. That is not true on q4, whose mul_mm tile accumulates in half (`GGML_MM_ACC_HALF`).
- **Flag off = prod:** all 1676 dumps of prod's binary (`84c505159`, today's ud pick env) are found in the branch's flag-off set (compared as a multiset - the eval list grew by the 176).
- **End to end:** pinned depth 8 / 11 / 15 at 8K = `ce826d8a3cbd` on all twelve arms (the pinned-depth record of the line). This is the check of the twin (`_hb=1`) form, which `test-backend-ops` cannot reach.
- **Multi-slot** (`perf/udn16-harness/multislot.sh`: three executors, f16 KV, `LLAMA_SPEC_SLOT_BUDGET=16`, pinned depth 3 and 4 = 12 and 15 verify columns): the same sha per slot with the flag off and on at both depths, the same accepted counts, 18 n16 pipelines compiled in the on arms (twin and plain forms), no sync guard.
- `GGML_MM_SKINNY_N16=1` (the q4_0 SoA tile, on ud = the drafter's rows) is bitwise identical under the ud env too: 28 / 28 seeded dumps at 9..16 columns, `Q4_0_SOA` and plain `Q4_0` (`ident-q40soa-ud`).

## Per call (`perf/udn16-harness/percall.sh`: `test-backend-ops perf`, the ud pick env, 16 columns, three mirrored reps, spread <= 0.9%; us)

| format | rows x K | today (64x32 mul_mm tile) | 16-column tile | |
|---|---|--:|--:|--:|
| iq4_xs SoA | 5120 x 17408 (ffn_down) | 1044 | 657 | 0.629 |
| q5_K SoA | 5120 x 17408 | 1107 | 701 | 0.633 |
| q4_K SoA | 5120 x 17408 | 1046 | 651 | 0.622 |
| iq4_xs SoA | 17408 x 5120 (ffn_gate / up) | 935 | 594 | 0.636 |
| q5_K SoA | 17408 x 5120 | 997 | 623 | 0.624 |
| q5_K SoA | 6144 x 5120 | 394 | 248 | 0.629 |
| q4_K SoA | 5120 x 10240 | 617 | 386 | 0.626 |
| q4_K SoA | 5120 x 6144 | 372 | 233 | 0.625 |
| q6_K SoA | 248320 x 5120 (the head) | 12110 | 7934 | 0.655 |
| q8_0 | 48 x 5120 (GDN a/dt) | 117 | 82 | 0.700 |
| q6_K block | 1024 x 5120 (k/v) | 149 | 105 | 0.703 |

`perf` prints no pipeline name; the route proof is the `test` run's pipeline lines and the 0.63 itself.

## In the graph (`perf/udn16-harness/ingraph.sh` over `run-w8-decomp.sh`: benchprompt 8K, Turbo4, the ud pick, DSpine pinned depth, 300 tokens; control / tile / control / tile; `GGML_MM_SKINNY_N16=1` in BOTH arms for the drafter's rows)

| width | control round (two runs) | tile round (two runs) | | t/s | sha |
|---|--:|--:|--:|--:|---|
| 9 (depth 8) | 339.8 / 339.6 ms | 199.7 / 199.9 | -41% | 14.66 -> 24.7 | `ce826d8a3cbd` |
| 12 (depth 11) | 343.8 / 344.0 | 205.4 / 205.2 | -40% | 14.84 -> 24.8 | `ce826d8a3cbd` |
| 16 (depth 15) | 348.6 / 348.6 | 216.7 / 215.3 | **-38%** | 14.89 -> 23.2 / 24.0 | `ce826d8a3cbd` |

(the two tile runs at width 16 read 23.2 and 24.0 t/s on rounds 1.4 ms apart: the t/s carries the prefill batch, the round is the number.)

Profiled pair at width 16 (`GGML_METAL_PROFILE=1`, tags `udn16-nov13-prof-{ctl,n16}`), serialized ms per round: **381.6 -> 253.2 (-128.4); the wall moved -132.5**, so nothing is hidden and about 4 ms beyond the matmul rows went with the casts and resets. By bucket: iq4_xs 102.4 -> 61.4, q5_K 87.7 -> 53.7, q4_K 71.6 -> 42.2, q8_0 16.5 -> 11.0, the target's head 13.0 -> 8.6, the drafter's head (the folded ud q6_K head) 12.8 -> 7.6, q3_K / iq4_nl / q6_K / iq3_s 23.5 -> 15.2, the block q6_K / q5_K k/v rows 4.2 -> 3.1. Attention, GDN, elementwise and the drafter's q4_0 rows are flat. In the graph the K = 5120 rows read 0.565-0.58 per call (isolated 0.63): they read the half twin there.

The ud width-16 round is now 1.49x its width-8 round (145 ms, `splitk-single-op.md`) and about level with q4's (206 ms in the Nov 12 02:00 census, a run from before the DSpine adoption: its draft call is not comparable). **It is flat over 9..16 columns** (200 / 205 / 216 ms): a ninth column costs 55 ms, the next seven 16 ms. As on q4, the depths that make sense are 7 and 15.

Three slots, f16 KV, 48 tokens each (the multi-slot arms above): at 12 columns 8.56 / 7.09 / 7.69 -> 14.46 / 11.41 / 12.13 t/s per slot, at 15 columns 8.39 / 6.69 / 7.14 -> 13.92 / 11.15 / 11.53. Not a comparison against the pick's slot budget (8 columns = depth 1 at three slots), which was not run.

## The forecast, scored (frozen in `kvquant-experiments/results/udn16-nov13/forecast.txt` before the first timing run)

- Identity: forecast bitwise identical unless the MMA's inner sum depended on operand order. **Held**, 1852 / 1852.
- Per call, two readings: (a) q4's width-16 / width-8 ratio carries over - 0.63-0.72, head 0.78; (b) the ud dequant is paid once and the tile adds q4's absolute MMA increment - 0.78-0.82 at K = 17408, 0.59-0.61 on the tall rows. **Measured in the graph: 0.57-0.58 at K = 5120, 0.62-0.64 on the tall K = 17408 rows, head 0.59-0.66.** Neither reading: (b) had the direction right on the tall rows only, (a) was pessimistic everywhere. The ud tile's width-16 / width-8 ratio is 1.35-1.5 where q4's is 1.5-1.7 - the heavier dequant amortizes over twice the columns.
- Round: forecast 255-290 ms, point 270, on the census's 363 ms baseline (large matmuls 285 -> ~195 serialized, the two heads -5.4, q8_0 -4.8). Today's control is 348.6, so the point on today's baseline is ~256. ~~(the cap-16 attention since)~~ Wrong cause, corrected the same night (owner: "surely that round time must be before we raised the cap"): the GPU wait did not move (323.5 ms in the census at 02:02, 322.9-324.9 in the `faw16-nov12` arms with the cap at 8 and at 16, 323.4 in `cap16-nov12`, 321.3 today); the draft call went 39.1-39.6 -> 27.3-27.4 ms between the 09:19 and 13:21 runs, i.e. with the DSpine adoption (the manifest's drafter file and `LLAMA_DRAFT_EVICT_FIRST=1`; which of the two is not isolated). The attention cap is worth nothing on the 8K round (`fa-w16-gqa.md`). **Measured 216: outside the band on the good side, by about 40 ms.** Where: the stored-format matmuls 285.1 -> 172.4 (-112.7 against -90 forecast, 0.60 of the bucket against 0.68), the two heads -9.5 against -5.4, about 4 ms of casts and resets that no per-call forecast holds; q8_0 -5.4 was on the forecast, the block k/v rows -1.1 were not in it. The rest is the forecast's own rounding (263 written as 270).

## The per-kernel layer (`perf/udn16-harness/census.sh`, snapshot `kvquant-experiments/census/census-nov13-udn16-w16-dec/`, 14 of 16 rows; GDN partial, RMS_NORM at 10 columns has no perf case)

| row (K x rows) | kernel | ms / round | us / call | TFLOPS | x roof | instr / GFLOP | issue / stall | regs | spill |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 5120x17408 iq4_xs | `mul_mm_skinny_n16_iq4_xs_f32` | 32.6 | 535 | 4.75 | 1.47 | 4.33 | 88 / 12 | 76 | 0 |
| 5120x17408 q5_K | `..._q5_K_f32` | 16.0 | 572 | 4.52 | 1.54 | 4.76 | 90 / 10 | 78 | 0 |
| 5120x17408 q4_K | `..._q4_K_f32` | 14.8 | 527 | 4.92 | 1.41 | 3.85 | 91 / 9 | 76 | 0 |
| 17408x5120 iq4_xs | `..._iq4_xs_f32` | 15.6 | 650 | 4.31 | 1.61 | 4.30 | 79 / 21 | 76 | 0 |
| 17408x5120 q5_K | `..._q5_K_f32` | 15.3 | 694 | 4.04 | 1.72 | 4.73 | 81 / 19 | 78 | 0 |
| 17408x5120 q4_K | `..._q4_K_f32` | 6.4 | 645 | 4.34 | 1.60 | 4.25 | 81 / 19 | 76 | 0 |
| 6144x5120 q5_K | `..._q5_K_f32` | 10.7 | 243 | 3.97 | 1.75 | 5.34 | 82 / 18 | 78 | 0 |
| 5120x10240 q4_K | `..._q4_K_f32` | 9.5 | 326 | 4.71 | 1.48 | 3.43 | 87 / 13 | 76 | 0 |
| 5120x6144 q4_K | `..._q4_K_f32` | 5.1 | 214 | 4.33 | 1.61 | 3.57 | 84 / 16 | 76 | 0 |
| head 5120x248320 q6_K | `..._q6_K_f32` | 8.0 | 8014 | 5.05 | 1.38 | 4.99 | 95 / 5 | 80 | 0 |
| 5120x48 q8_0 (GDN a/dt) | `..._q8_0_f32` | 9.4 | 98 | 0.09 | - | 5.01 | 24 / 76 | 74 | 0 |
| attention, 16 rows | `flash_attn_ext_qtl4w24_turbo4` | 5.9 + 5.2 | 682-700 | 5.0-5.2 | 1.35-1.39 | 2.4-2.6 | 87 / 13 | 96 | 48 B |

Issue-bound, spill-free at 74-80 registers (prescreen: 0 spill on all eight instantiations, text +460..610 B over the 8-column tile), at 4.0-5.05 TFLOPS against q4's fused tile at 5.0-6.2. If every tile row reached the MMA roof the round would lose about 65 of its 253 serialized ms (47 on the ten rows above, the same ratio on the rest): **~26% is the ceiling of tuning this tile further**, and the 8-column tile's record says a pass gets a fraction of such a ceiling. The 48-row q8_0 row is a dispatch (96 of them, 98 us each, 76% stalled): not a tile question.

A census tool defect found on the way: `agx-cost-dataset.py` did not default the half-B constant (always set by the runtime, named only when true); the 8-column tile still matched offline, the 16-column one came out a different binary and all ten n16 rows read "no join". Fixed (`'hb': 0` in the `kernel_mul_mm` family defaults); the snapshot above is the refilled one.

## What it changes today, and what it opens

With today's pick the flag is reached only by a prefill tail of 9..16 tokens: the controller's widths are {3,7} and `LLAMA_SPEC_SLOT_BUDGET` holds a multi-slot verify at 8 columns. On those tails it is bitwise identical. What the cheaper wide round opens, none of it built or measured here:

1. **The slot budget** (`server-context.cpp`: "9+ the generic 32-column tile at ~2.4x the cost" is the reason it is 8). On ud that cost is now 1.4-1.5x. Two slots at depth 7 or three to four at depth 3 against today's depth 3 / 1 is a SPEC-class re-pricing (`parallel-streams.md` has the q4 one from September: 16 paid at 4+ slots, lost at 2-3).
2. **A deep tier in the controller on ud** (`exp/dspine-ev15`, parked on q4 at a 247 ms wide round: -3.8% on a read-and-explain session, +1.8% on an editing one). ud was never priced because its wide round was 363 ms. At 216 ms against 145 the ratio is q4's.
3. **Split-K at 9..16 columns** for the rows that run alone (`GGML_MM_SKINNY_KS`): a summation-order change, and unlike the tile it would move prefill tails. Not priced; the fixed part it removes is a smaller share of a 16-column call than of an 8-column one.
4. **Long context:** at 200K the width-16 round was 584 ms with attention at 39% (`fa-w16-gqa.md`). The matmul saving is the same ~130 ms there. Not run.
5. The q4 line's `GGML_MM_SKINNY_N16=1` is still not in its manifest: there it moves the target's 9..16-column numerics off the half-accumulate mul_mm tile (`dspine.md`: the text returned to the reference with it).

## Harness (`perf/udn16-harness/`, all take `B=<tree>`; results `kvquant-experiments/results/udn16-nov13/` and `results/udn16-nov13-*`)

`ident.sh` (seeded dumps, flag off vs on; 13 min per arm - run it detached), `percall.sh`, `ingraph.sh`, `multislot.sh`, `census.sh`, `batch2.sh` (widths 9 and 12 + the prod multiset compare).
