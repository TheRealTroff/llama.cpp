# The decode FA at verify widths 9-16: lift the GQA tile cap (2026-11-12, owner: "have a look at the wide attention first ... won't that grow with context length?")

Status: **PICKED 2026-11-12 on both lines (owner: "Raise the cap btw, I don't see a downside to it"), ~~NOT MINTED (the mint is held)~~ MINTED 2026-11-12 evening (`prodpick-nov12-dspine-ks8-{q4,ud}`, with the DSpine drafter and split-K; `perf/README.md` "The prod pick").** The manifest's single `GGML_FA_GQA_WMAX` entry is now 16; the September `=8` record stays as a comment above it. Gate under the pick on prod (`cap16-nov12`, `msgate-nov12-cap16-{ud,q4}`): pinned depth 3 / 7 / 15 at 8K = the record texts on both lines (q4 `86213d038a29`, ud `ce826d8a3cbd`, six arms), the depth-15 arms' `fa-route:` lines are the 24/16-row GQA tiles only (no plain 8-row Turbo4 tile), multi-slot short + long PASS on both lines. ~~measured, byte-identical, NOT in the pick (`GGML_FA_GQA_WMAX=16` is a `proposed` manifest entry)~~ Branch `exp/fa-w16-gqa` (worktree removed). No kernel change: the flag already exists (`perf/fa-w8-gqa-tile.md`), the pick sets 8. The 32-row plan for the 96-row shape is built and refuted (last section, second commit, not for prod).

## The answer to the question

Yes: attention is the one part of a verify round that scales with the context, and at width 16 it was on the wrong route. The width-16 census (`perf/dspine.md` on `exp/dspine`) read the kernel as `flash_attn_ext_qtnw_turbo4` (the plain 8-row batched tile, qr 8, 32 B spill, 1.55x its roof): `use_gqa_reuse` stops at `GGML_FA_GQA_WMAX` (the pick's 8), so 16 rows x 6 query heads per KV head ran as twelve 8-row threadgroups per KV head, each streaming and dequantizing that head's K/V - **12 KV passes per KV head where the 24-row tile needs 4** (96 rows = four 24-row tiles; the plan in `ggml-metal-ops.cpp` already handles any row count: 9 -> 24+16+16, 10 -> 24+24+16, 11/12 -> 3x24, 13 -> 24+24+16+16, 14 -> 3x24+16, 15/16 -> 4x24).

## Per call (`test-backend-ops perf`, the pick env per line, Turbo4, GQA6 dk 256, nb 16; two interleaved reps within 0.3%; us)

| line (class) | kv | cap 8 (plain route) | cap 16 (24-row tiles) | |
|---|--:|--:|--:|--:|
| q4 (TR 7, `qtnw24`) | 8448 | 746 | 665 | -10.8% |
| q4 | 98304 | 7969 | 6899 | -13.4% |
| q4 | 204800 | 16666 | 14293 | **-14.2%** |
| ud (TR 9, `qtl4w24`) | 8448 | 782 | 656 | -16.0% |
| ud | 98304 | 8383 | 6808 | -18.8% |
| ud | 204800 | 17528 | 14114 | **-19.5%** |

Widths 4 and 8 are unchanged to the microsecond-level noise (184 / 341 us at 8K, 3.83 / 7.33 ms at 200K on q4). The tiled width-16 call is 1.95x the tiled width-8 call and 3.73x the width-4 call: linear in rows, a little better than serial. The call is linear in the context: 0.67 ms at 8K, 6.9 ms at 96K, 14.2 ms at 200K, 16 calls per round.

## In the graph

8K (`run-w8-decomp.sh`, benchprompt, Turbo4, DSpine pinned depth 15, `GGML_MM_SKINNY_N16=1 LLAMA_DRAFT_WINDOW=8192`, tags `faw16-nov12-{ctl,w16}-r{1,2}`; buckets re-read with `CENSUS_DECODE_WMAX=16`):

| line | cap | t/s (two runs) | round | m1 flash_attn, serialized ms/round | sha |
|---|---|--:|--:|--:|---|
| q4 | 8 | 19.76 / 19.77 | 206.7 / 206.5 | 12.77 | `86213d038a29` |
| q4 | 16 | 19.66 / 19.66 | 207.8 / 207.5 | 11.57 (-1.2) | `86213d038a29` |
| ud | 8 | 14.41 / 14.41 | 362.5 / 362.5 | 13.55 | `ce826d8a3cbd` |
| ud | 16 | 14.33 / 14.33 | 364.5 / 364.3 | 11.58 (-2.0) | `ce826d8a3cbd` |

At 8K attention is 6% of the wide round and the 1-2 ms the route saves does not reach the wall: the flag arm reads 0.5% SLOWER on both lines in both pairs (+1.0 ms q4, +1.9 ms ud; run order control / flag / control / flag and the controls repeat to 0.2 ms, so it is not drift). The serialized attention time went down and the wall went up: an interaction with the ops it shares a concurrency group with, not looked into. If width-16 rounds at short context ever matter, a KV-extent gate like `GGML_FA_GQA_WMIN_KVMIN` is the form; the crossover is somewhere between 8K and 200K and is not measured. Texts are the pinned-depth records of both lines.

200K (`run-fa-prefill-200k.sh`, restore of `ud-200k` through a slot directory holding only the save and its `.ckpt` - the `.dft`/`.spec` pair belongs to DFlash2 - plus 4035 prefilled tokens, DSpine pinned depth 15, 300 tokens, tags `faw16-200k-nov12-*`; control / flag / profiled pair / control / flag):

| arm | t/s | GPU wait per round | m1 flash_attn | sha |
|---|--:|--:|--:|---|
| cap 8 | 8.19 / 8.18 | 593.1 / 593.6 ms | 286.95 ms | `54ce13a74d1d` |
| cap 16 | **8.89 / 8.92 (+8.7%)** | **542.5 / 540.5 ms (-52 ms, -8.7%)** | **234.00 ms (-18.5%)** | `54ce13a74d1d` |

Every other bucket is flat to 0.1 ms (large matmuls 255 ms, the rest 60 ms): the serialized -53.0 ms is the wall's -52 ms, nothing hidden. **At 200K attention is 44% of the ud width-16 round (287 of 656 serialized ms) against 6% at 8K; with the tiles it is 39%.** The same text and acceptance in all six arms.

## Identity

- `test-backend-ops test -o FLASH_ATTN_EXT`, each line's pick env, cap 8 and cap 16: **4915/4915 on all four arms** (new eval cases: nb 9-16 at kv 512, nb 16 at 8448, nb 16 at 2/3/4/8 streams, the server layout at {1,13} {1,16} {2,16} {3,11}).
- `GGML_TEST_SEED=7 GGML_TEST_DUMP` of every case, cap 8 vs cap 16: **4915/4915 files bitwise identical per line**, the wide Turbo4 cases included (route proof by `fa-route:` lines: cap 8 = `qtnw_..._gqah=1_qr=8` / `qtl4w_...`, cap 16 = `qtnw24` + `qtnw16o` / `qtl4w24` + `qtl4w16o` at `gqah=6`).
- e2e: the shas above, 8K both lines and 200K ud.

So the class is BI. In today's pick (widths <= 8) the flag changes only prefill tails of 9-16 tokens, onto a route that is bitwise identical per op.

## Refuted: three 32-row tiles instead of four 24-row tiles (`GGML_FA_Q24_TILE=32`, second commit)

The prefill 32-row tile (`qt32wo` / `qtn32o`, constant table, the whole 32 KB of threadgroup memory) instantiated at gqah 6 and planned for row counts divisible by 32 (width 16 = 96 rows = 3 tiles, 3 KV passes). 6/6 eval cases pass. Per call vs the 24-row plan (us, two reps):

| line | 8448 | 98304 | 204800 |
|---|--:|--:|--:|
| q4 | 668 -> 674 (+0.8%) | 6895 -> 6755 (-2.0%) | 14279 -> 13918 (-2.5%) |
| ud | 656 -> 683 (+4.1%) | 6782 -> 6852 (+1.0%) | 14069 -> 14125 (+0.4%) |

The pass saved is paid back by the 32-row form's register pressure (`fa-w8-gqa-tile.md`: 144 B spill at 32 rows against 48 at 24). With Form B (48 rows, 56 KB of threadgroup memory) already refuted there, **the pass count is spent: what is left of the wide attention is the 24-row tile's own per-row work** (`fa-decode-200k.md`: 74% of its roof), the same kernel the width-4 and width-8 rounds run.

## Not looked at

The drafter's attention at a 16-row block (f16 cache, GQA4, dk 128, the plain 8-row route): 2.2 ms per round at window 8192, bounded by the window, does not grow with the context.
