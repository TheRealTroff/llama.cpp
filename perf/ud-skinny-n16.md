# The ud line at verify widths 9-16: a 16-column generic skinny tile (2026-11-12 night, owner: "I believe we have some work to do at width 9-16 on the UD line")

Status, 2026-11-13 morning (supersedes the two status lines below): **MERGED to prod `e593992f7` and PICKED on ud (owner: "Then I'm very happy to merge all of it") - both defect fixes (both lines), the tile (`GGML_MM_SKINNY_GEN_N16=1`, `GGML_MM_SKINNY_N16=1`) and the wide slot budget (`LLAMA_SPEC_SLOT_BUDGET_WIDE=16`, `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3`). NOT MINTED. Post-merge gates on prod's rebuilt binary under the new pick: section "Merged" at the end.**

~~Status, 2026-11-13: **two speculation-side defects found on the way are fixed on this branch and are still in prod - the DSpine drafter reads slot 0's cache in ~~every mixed-size `--ctx-seq-sizes` layout~~ a `--ctx-seq-sizes` layout with a slot under 8704 cells beside a larger one (the pick's 8192 executors beside a coordinator) since the Nov 12 adoption (executors at 3% acceptance, `bec50c7a6`; the scope and the reason DFlash2 escaped are corrected in "Cause"), and per-token feature rows were stored in ubatch order (`8db2c246b`). Sections "The mixed coordinator arm, and the second defect" and "The defect behind the -14%". The owner picks them onto prod.**~~

Status (2026-11-12 night; superseded by the first line): **BUILT, bitwise identical to the route it replaces, ~~NOT in the pick~~.** `GGML_MM_SKINNY_GEN_N16=1` (default off) is a `proposed` entry of the ud manifest, class BI; branch `exp/ud-skinny-n16` off prod `84c505159`, worktree `~/play/llama.cpp-udn16` with its own build. The pinned width-16 round on ud goes **348.6 -> 216 ms (-38%)** at 8K with the record text. Merge and pick are the owner's.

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

1. ~~**The slot budget**~~ DONE 2026-11-13, section "The slot budget, re-priced" below. As it stood: (`server-context.cpp`: "9+ the generic 32-column tile at ~2.4x the cost" is the reason it is 8). On ud that cost is now 1.4-1.5x. Two slots at depth 7 or three to four at depth 3 against today's depth 3 / 1 is a SPEC-class re-pricing (`parallel-streams.md` has the q4 one from September: 16 paid at 4+ slots, lost at 2-3).
2. **A deep tier in the controller on ud** (`exp/dspine-ev15`, parked on q4 at a 247 ms wide round: -3.8% on a read-and-explain session, +1.8% on an editing one). ud was never priced because its wide round was 363 ms. At 216 ms against 145 the ratio is q4's.
3. **Split-K at 9..16 columns** for the rows that run alone (`GGML_MM_SKINNY_KS`): a summation-order change, and unlike the tile it would move prefill tails. Not priced; the fixed part it removes is a smaller share of a 16-column call than of an 8-column one.
4. **Long context:** at 200K the width-16 round was 584 ms with attention at 39% (`fa-w16-gqa.md`). The matmul saving is the same ~130 ms there. Not run.
5. The q4 line's `GGML_MM_SKINNY_N16=1` is still not in its manifest: there it moves the target's 9..16-column numerics off the half-accumulate mul_mm tile (`dspine.md`: the text returned to the reference with it).

## The slot budget, re-priced (2026-11-13 small hours, owner: "let's do 2")

Status: **MEASURED; two server knobs built on this branch, default behaviour unchanged; two more `proposed` ud manifest entries.** With the tile, a wider verify pays from three generating slots on and loses at two. In aggregate t/s it is +12..+16% at 3-5 slots and +5..+13% at 6-8; the cost is that the stream the drafter predicts worst runs about 10% slower.

**Setup** (`perf/udn16-harness/slotbudget.sh` over `run-slot-mix.sh`): N executors on N slots (one more slot idle), ud pick, Turbo4, 8192 per slot, the cold prompts chat-templated (01 code, 02 prose, 04 math, 05 json, 06 algorithms, 07 shell, 08 story; 03 stops at 43 tokens and runs only in the 8-slot arm), 300 tokens each, one request per stream. Arms repeat exactly (same accepted counts, same texts, t/s within 0.2% over two reps), so one run per arm is quoted.

**The metric.** The phase wall is set by the slowest stream and the per-stream rates include the tail in which fewer slots generate; the first table I read (sum of per-stream t/s against tokens over the wall) disagreed with itself by 19 points at four slots. `slot-mix-driver.py` now reports the window in which every executor is generating (`steady` in the JSON: first token of the last stream to start .. last token of the first to finish) and the tokens all streams emit inside it. Every number below is that.

| slots | the pick (budget 8) | columns | wide budget 16 from 3 slots + the tile | columns | |
|--:|--:|--:|--:|--:|--:|
| 2 | 35.5 t/s (cap 3) | 8 | 35.5 (unchanged) | 8 | 0 |
| 3 | 38.3 (cap 1) | 6 | **43.0** (cap 3) | 12 | **+12%** |
| 4 | 50.0 (cap 1) | 8 | **57.9** (cap 3) | 16 | **+16%** |
| 5 | 50.7 (off) | 5 | **59.1** (cap 2) | 15 | **+16.5%** |
| 6 | 46.9 (off) | 6 | 52.9 (cap 1) | 12 | +13% |
| 7 | 53.7 (off) | 7 | 58.2 (cap 1) | 14 | +8% |
| 8 | 60.5 (off) | 8 | 63.8 (cap 1) | 16 | +5.5% (a 5 s window: the 43-token stream ends it) |

Two slots at budget 16 (cap 7, 16 columns): 30.8 against 35.5 (-13%); pinned depth 7 against pinned depth 3: 28.3 against 35.8 (-21%). The 16-column round costs 1.38x the 8-column one there and two slots at depth 7 commit 4.9 tokens a round against 4.6 at depth 3. Pinned depths at three slots: depth 1 38.6, depth 3 43.1, depth 4 44.8; at four: depth 1 50.5, depth 3 58.2 - the controller arms above sit on the pinned ones.

**Who pays.** Per stream inside the window, budget 8 -> wide:

| slots | code | prose | math | json | algorithms | shell | story |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 3 | +16% | **-9%** | +28% | | | | |
| 4 | +13% | **-12%** | +24% | +35% | | | |
| 5 | +13% | **-10%** | +28% | +33% | +19% | | |
| 6 | +10% | +3% | +16% | +20% | +12% | +15% | |
| 7 | +9% | +2% | +15% | +18% | +11% | +13% | **-8%** |

Every slot pays the wider round and a stream that accepts little gets nothing back. The time to finish an equal-length batch (set by that stream) does not improve: 27.3 -> 28.2 s at three slots, 29.4 -> 30.0 at four, 34.4 -> 33.0 at five; the mean completion time does (26.4 -> 24.0, 28.2 -> 24.7, 34.4 -> 29.6 s). Narrowing the slow stream's verify would not help it: past 8 columns the round is flat in the column count.

**Two server changes (this branch, `tools/server/server-context.cpp`):**
- `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM` (default 4, today's hard-coded value): the generating-slot count from which `LLAMA_SPEC_SLOT_BUDGET_WIDE` applies.
- **The controller snaps a budget cap down to a depth it can verify** (`spec_ev_t::snap`, `LLAMA_SPEC_EV_SNAP=0` turns it off). Found by the first run: budget 16 at three slots caps the block at 4, the controller's widths are {3,7}, so every round drafted 4 and verified 3 - and read **33.1 t/s, -14% against the pick**, where a cap of 3 reads 43.0. The wasted draft token is 6.5 ms of a 200 ms round; the rest of the loss is fewer tokens committed per round (math 2.2 a round against 3.4 at the same verify depth, same text) ~~and is NOT explained~~ and was a defect of its own, found when the owner asked whether I had looked ("But you did investigate?" - I had read the controller and stopped at the workaround): section "The defect behind the -14%" below. With the snap the same budget reads 43.0. Under the pick's budget 8 no cap falls between two widths, so the snap changes nothing there: two slots reproduce to the token (35.50 t/s, 356 of 870 accepted, both texts) and the multi-slot gate passes on the rebuilt server (`udn16-nov13-msgate`).

### The defect behind the -14%: per-token rows stored in ubatch order (fixed on this branch, `8db2c246b`; prod has it)

**What it is.** With per-slot caches (`-np N` without `--kv-unified`, `--ctx-seq-sizes`) the cache splits every batch with `split_equal`: a ubatch is ordered by sequence, and sequences of different lengths in one batch give several ubatches (the common length first, the rest after). `llama_context::decode` appended two per-token outputs in that order - the layer-input features (`llama_get_embeddings_layer_inp`, the target features a DFlash-type drafter is fed) and the unmasked nextn rows (the drafter's lattice) - and `common/speculative.cpp` reads both by batch position. So whenever the lengths differ, every sequence after the first reads another token's row. Logits were never affected (they have their own output map); it is speculation-side only: acceptance, never text.

**When the lengths differ:** prompts of different lengths prefilled in one batch (two requests starting together), a prefill chunk of a lower slot beside decoding slots, slots verifying different widths, slots drafting different block sizes. One slot never; equal lengths never.

**How it was found.** The cap-4 arm lost acceptance on the second and third slot only (code 200 of 296 accepted in every arm; math 187 of 384 against 213 of 258). The controller's block rule drafts 3 after a miss and the cap (4) after a full round, per slot, so the draft batch mixed blocks of 3 and 4. `LLAMA_SPEC_EV_BMIN=4` (every slot drafts 4) on the unfixed binary: math back to 210 of 261, the window 32.8 -> 40.7 t/s (`udn16-sb4-nosnap*`). That named the batch; the code named the row order.

**The fix:** a ubatch records the batch index of each of its tokens (`llama_ubatch::data_t::batch_idx`) and the rows are copied in runs to those positions. One sequence, or equal lengths in batch order, is one run at the old offset.

**Measured on the fixed server** (same arms, texts unchanged everywhere):
- three slots, blocks of 3 and 4 mixed (budget 16, `LLAMA_SPEC_EV_SNAP=0`): **32.8 -> 40.2 t/s**, 527 of 1378 -> 580 of 1172 accepted.
- **two slots under today's pick, nothing else changed: 870 -> 716 tokens drafted for 356 -> 358 accepted, the batch done in 22.5 -> 21.1 s (-6%)**, the window rate the same (35.5). Its two prompts are 192 and 78 tokens: prefilled together, each slot's drafter had been given part of the other's features, and the stream that ran on alone at depth 7 paid for it.
- two slots at budget 16: 30.8 -> 32.5 (still below budget 8's 35.5).
- the budget table again, all-streams-generating t/s, budget 8 -> wide from 3: 3 slots 37.7 -> 42.1 (+12%), 4 slots 49.4 -> 57.8 (+17%), 5 slots 50.3 -> 60.4 (+20%), 6 slots 52.7, 7 slots 57.9, 8 slots 60.0 -> 62.7 (+4%). The first table's conclusions stand. The speculation-off arms read 0.7% lower than hours earlier (50.68 -> 50.31, 60.47 -> 60.02): that is the size of the machine's drift tonight, and the 1-2% the speculating rows lost against the first table is not separated from it.

Not done: the drafter still runs a second graph when blocks differ (the odd token in its own ubatch); padding the blocks to one length would make it one ubatch. With the snap the pick never mixes blocks.

### The mixed coordinator arm, and the second defect it found (2026-11-13; fixed on this branch, `bec50c7a6`; PROD HAS IT)

Owner: "I agree about running the mixed coordinator either way." `perf/udn16-harness/mixcoord.sh`: the 96K coordinator on slot 0 (102400) + three executors (8192 each), `--ctx-seq-sizes`, ud pick, Turbo4, phases execs / solo / mix.

**The first arm, prod's binary and pick, was broken before any budget entered:** the executors accepted 51 of 1788 drafts alone (JSON 0 of 311) and ran 22.1 t/s together where four equal 8192 slots run 38. The texts were right.

**The ladder that found it** (`perf/udn16-harness/execacc.sh`, three executors alone, 200 tokens, ~3.5 min an arm; accepted / drafted per slot):

| arm (prod binary unless noted) | slot 1 | slot 2 | slot 3 |
|---|--:|--:|--:|
| `--ctx-seq-sizes 102400,8192,8192,8192` | 9 / 189 | 10 / 188 | 4 / 201 |
| four slots of 102400 (split) | 92 / 113 | 87 / 129 | 96 / 102 |
| `--ctx-seq-sizes 8192,8192,8192,8192` | 92 / 113 | 87 / 129 | 96 / 102 |
| mixed, `LLAMA_DRAFT_EVICT_FIRST=0` | 9 / 189 | 10 / 188 | 4 / 201 |
| mixed, `LLAMA_DRAFT_WINDOW=1024` | 9 / 189 | 10 / 188 | 3 / 204 |
| mixed, the DFlash2 drafter | 93 / 112 | 89 / 125 | 97 / 101 |
| mixed, drafter cache q8_0 | 9 / 189 | 10 / 188 | 4 / 201 |
| mixed, ONE executor (slot 1), coordinator slot 16384 / 60000 / 70000 | 9 / 564 each | | |
| mixed, probe: the drafter's size list cleared (uniform drafter cache, target still mixed) | 92 / 113 | 87 / 129 | 96 / 102 |

So: mixed sizes only, DSpine only, any offset, one sequence is enough, the cache type does not matter (identical counts = the drafter reads nothing), and it is the DRAFTER's packed cache. `DFLASH_TRACE=1`: identical feature hashes in, the first draft's lattice already different. `LLAMA_TRACE_DUMP` on that draft graph, layer 0, nodes aligned by name (the two layouts differ in node count; `trace-nodediff.py` aligns by position and reported noise): Q, K, V and both cache writes identical, **the first differing node is `FLASH_ATTN_EXT`**. `GGML_FA_DEBUG=1`: the drafter's pipeline is `kernel_flash_attn_ext_qt_f16_dk128...` with no `_kvl=1_kvo=1`, every target pipeline has both.

**Cause.** A mixed-size cache has no stream stride: `get_k` / `get_v` return views at the buffer base and the attention op's `kv_off` input carries each stream's first cell. Only the plain attention input (`llm_graph_input_attn_kv`) created it. The DSpine drafter file declares a sliding window, so its graph builds the interleaved-window input (`llm_graph_input_attn_kv_iswa`), whose `build_attn` passed neither `kv_len` nor `kv_off`: every stream read stream 0's cells. ~~DFlash2 has no sliding window and takes the plain path.~~ **Corrected 2026-11-13 (owner: "This sliding window is different from the 8192 state that used to be 1024?"): both drafter files declare a sliding window and both build the same input; what differs is the window's SIZE.** `dflash.attention.sliding_window` is 8192 in the DSpine file and 2048 in the DFlash2 file (all five layers in both). It is the same quantity as the manifest's `LLAMA_DRAFT_WINDOW` (the trained window; 1024 -> 8192 at the adoption) held in a second place: the env sets how many rows `common/speculative.cpp` keeps injected (sink + window, the ring), the file key sizes the drafter's cache - each slot gets min(slot size, pad256(n_swa + n_ubatch)) cells, n_ubatch = 512 on the drafter context, so 8704 cells under DSpine and 2560 under DFlash2. With 102400 + 3 x 8192 that list is 8704,8192,8192,8192 under DSpine (mixed: packed, needs `kv_off`) and 2560 x 4 under DFlash2 (uniform: strided views, no offset needed). So the env was never the trigger (the `LLAMA_DRAFT_WINDOW=1024` row above still collapses) and DFlash2 was not exempt, only never run with a slot under 2560 cells. Frozen prediction (`udn16-nov13/forecast-swasize.txt`), then four arms on PROD's binary, 3 executors alone, 120 tokens (`udn16-swa-*`, cache sizes from the `-lv 4` logs):

| drafter | layout | window cells per slot | accepted / drafted | t/s per stream |
|---|---|---|---|---|
| DSpine | 102400 + 3 x 8192 | 8704, 8192 x 3 | 6/112, 6/112, 1/122 | 7.2-7.4 |
| DSpine | 102400 + 3 x 12288 | 8704 x 4 | 56/65, 53/73, 57/62 | 12.7-13.3 |
| DFlash2 (window env 1024) | 102400 + 3 x 8192 | 2560 x 4 | 56/64, 54/72, 58/60 | 12.6-13.3 |
| DFlash2 (window env 1024) | 102400 + 3 x 2048 | 2560, 2048 x 3 | 4/114, 4/114, 0/121 | 7.1-7.3 |

Both predictions held (DSpine fine at 12288, DFlash2 collapsed at 2048). **Scope, corrected: on prod the defect needs a slot smaller than the drafter's window cells (8704 with the pick) beside a larger one - not "every mixed-size layout"; 102400 + executors of 12288 or 16384 is not affected.** The pick's documented layout (8192 executors) is. Not checked: whether the file's window mask and cache pruning leave the env's 64 sink rows visible past 8192 positions (two knobs now hold the same 8192). The drafter context inherits the target's size list (`common_base_params_to_speculative`). The model-level check allows a mixed list on the iSWA cache; nothing asserted that a stride-0 view came with its offsets.

**Since when.** The 2026-11-12 DSpine adoption. The mint's own long multi-slot arm has it on disk: executors 11.7 / 15.2 / 14.0 t/s with 18/24, 56/77, 50/97 accepted on Nov 10 (DFlash2), 7.7 / 7.6 / 7.5 t/s with 3/39, 6/195, 4/201 on Nov 12 - and the gate printed PASS both times, because it compares texts. One slot is not affected (no list), nor are equal-size slots.

**Fix** (`src/llama-graph.{h,cpp}`): the iSWA input carries `kv_len` / `kv_off` per half when that half is non-uniform (a uniform half creates nothing: those graphs are unchanged), and `build_attn_mha` asserts that a stride-0 cache view has its offsets. After: 92/113, 87/129, 96/102 at 12.3-13.3 t/s in the mixed layout; q4 8/194, 11/187, 6/197 at 9.0 t/s -> 94/110, 81/145, 97/101 at 14.7-16.6. **`run-multislot-gate.sh` now fails an arm whose accepted share is under 25%** (replayed over the records: Nov 10 passes, Nov 12 fails on six rows); on the fixed binary the short arm and the long arm in the classes layout pass with every sha on its reference (`udn16-nov13-msgate3`: executors 15.4 / 13.4 / 12.2 t/s, 55/80, 45/112, 19/24; mix coordinator 14.25 against the Nov 12 mint's 12.23).

**The mixed coordinator arm itself** (`udn16-mix2`: both arms on this branch with the ubatch-order fix and the uniform-drafter PROBE, which was the state when they ran; the final fix reproduces the executor-only arm of the probe to the token and the tenth of a t/s, the 22-minute arms were not repeated on it):

| | prod today | budget 8, fixed | wide from 3 + tile, fixed | wide vs budget 8 |
|---|--:|--:|--:|--:|
| executors alone, all generating | 22.1 t/s (51 / 1788) | 37.6 (864 / 1017) | 42.1 | +12% |
| executors beside the coordinator | 18.7 (88 / 1743) | 31.3 (848 / 970) | 35.0 | +12% |
| coordinator beside the executors | 9.51 | 9.55 | 9.35 | -2% |
| coordinator alone (the controller, a statistical arm) | 21.6 | 21.8 | 21.6 | |

In the mix the wide budget gives the three executors +12% and costs the coordinator 2%: 40.8 -> 44.4 t/s in total. September's q4 reading of this arm at budget 16 (executors -5%, coordinator -5.5%, `per-slot-ctx.md`) does not carry over to ud with the tile and a cap the controller can verify. The coordinator's own acceptance goes 273 of 347 drafted to 351 of 742: it drafts three deep instead of one and keeps its rate.

**Proposed, not picked** (ud manifest, class SPEC, they need the two tile entries): `LLAMA_SPEC_SLOT_BUDGET_WIDE=16`, `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3`. One slot is untouched by construction and two slots keep budget 8.

**The forecast, scored** (`forecast-slotbudget.txt`, frozen before the first run): two slots "a wash, -5..+3%" - **missed**, -13% (the guessed 4.7 committed per round at depth 7 was far too high on cold prompts). Three slots: reading (a) +5..+10%, reading (b) a loss - **+12% with a verifiable cap, -14% with the cap budget 16 gave**: (a)'s direction, for a reason neither reading named. Four slots: (a) +10..+18% - **+16%, held**; (b) said +3%. Eight: +8..+15% - +5.5% on a short window, +8% at seven: the low edge.

**Not measured:** q4 (its tile and `LLAMA_SPEC_SLOT_BUDGET_WIDE=16` exist since September; whether three slots pay there is open), long contexts (the wide round's attention grows with the context, the 8-column one's too), thinking-on streams, a coordinator beside the executors, f16 KV, and spec-off at 6-7 slots against 5 (five slots with speculation off, 50.7, beat six, 46.9: widths 6-7 pay the 8-column tile).

## Harness (`perf/udn16-harness/`, all take `B=<tree>`; results `kvquant-experiments/results/udn16-nov13/` and `results/udn16-nov13-*`)

`ident.sh` (seeded dumps, flag off vs on; 13 min per arm - run it detached), `percall.sh`, `ingraph.sh`, `multislot.sh`, `census.sh`, `batch2.sh` (widths 9 and 12 + the prod multiset compare). `slotbudget.sh` (arms `N:b8`, `N:b16`, `N:b12`, `N:b8w16`, `N:b8w16f3`, with `:dD` for a pinned depth; logs `udn16-nov13/slotbudget-*.log`, tags `udn16-sb*`). `execacc.sh` (executor acceptance by layout: the collapse ladder), `mixcoord.sh` (the coordinator + executors arm; `ARMS="name:binary-tree:b8|wide"`).

## Merged (2026-11-13 morning, owner: "Then I'm very happy to merge all of it")

Prod `e593992f7` (merge of `exp/ud-skinny-n16` at `68394568e`; the merged tree is the branch's tree). The four ud manifest entries are `pick` since the commit after it: `GGML_MM_SKINNY_GEN_N16=1`, `GGML_MM_SKINNY_N16=1` (BI), `LLAMA_SPEC_SLOT_BUDGET_WIDE=16`, `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3` (SPEC). q4's manifest is unchanged; both lines get the two defect fixes and the gate's acceptance floor. **Not minted.** Back to the old budget for an A/B: `LLAMA_SPEC_SLOT_BUDGET_WIDE=8` after the pick env.

**Post-merge gates, prod's rebuilt binary (11-13 08:18), the manifest as it stands** (`udn16-nov13/postmerge-gates.log`, `postmerge-single.log`; TAGs `postmerge-nov13-*`):

- `run-multislot-gate.sh LONG=1`, both layouts (`ARM=classes`, `ARM=split`), both lines: four PASS, every sha on its reference, no arm near the acceptance floor.

| long arm, mixed phase (32K coordinator + 3 executors, classes layout) | Nov 12 mint (ud) | now (ud) | now (q4) |
|---|---|---|---|
| executors accepted / drafted | 4 of 201 on the row quoted above | 64/101, 53/136, 24/54 | 45/54, 39/69, 22/29 |
| executors t/s | 7.5 | 12.65, 9.81, 10.40 | 14.52, 12.50, 13.38 |
| coordinator t/s | 12.23 | 13.79 | 17.50 |

- Pinned width, one slot, benchprompt 8K, Turbo4 (`run-w8-decomp.sh STEPS=anchor`, no extra env): ud depth 15 `ce826d8a3cbd` at **215.1 ms per round** (the tile through the manifest, not through `EXTRA_ENV`), ud depth 3 `ce826d8a3cbd` at 96.7 ms, q4 depth 3 `86213d038a29` at 86.8 ms - the records.

**Not gated here:** no mint (no controller arms, no thinking-on arms, no vision arms, no slot-save or prefix-save gates), and the wide budget is priced on the Turbo4 cache only - under f16 KV it is on as well (the manifest has no per-cache switch for it) and its round cost there is not measured.

