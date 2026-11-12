# Split-K for the 5120-row matmuls that run alone in their group: MERGED to prod + PICKED on both lines 2026-11-12 (`GGML_MM_SKINNY_KS=8`, NUM-TG) with the DSpine mint - width-8 round -3.0% (ud) / -4.2% (q4) when priced, -2.8% / -3.6% on the merged build; a summation-order change, indistinguishable from the unsplit kernel against bf16; one allocation defect found by the multi-slot gate and fixed before the mint

Owner 2026-11-10: "let's lift that stone".

**Status: MERGED + PICKED 2026-11-12** (owner: "All looks good I think. Merge and mint." - with the DSpine adoption, the
lineage change it was parked to ride along with). Merge `61a91c72e`, manifest entry `GGML_MM_SKINNY_KS=8|NUM-TG|both` in
`perf/pick.sh`. Section 10 has the merge gate, the defect it found and the new multi-slot / vision references. The mint is
recorded in `perf/README.md` "The prod pick".

~~**Status: PARKED 2026-11-11.**~~ (history; the take-up steps below were followed, and step 3 was missing a multi-slot arm -
section 10)

**Was: PARKED 2026-11-11.** Owner: "I think I'm going to take your original advice and park this for now (note on prod though) and combine it with something that already changes the lineage". This note, the pointers to it and the
skill section are on prod; the kernel, the route, the allocation hook and the eval-shape test hook are NOT - they live on
`exp/splitk-single-op` (worktree removed, branch kept). Nothing in a pick changes.

**To take it up when a lineage move is being made anyway** (any NUM-class adoption or re-mint that touches the widths 6-8
arms on a line):
1. Merge or rebase `exp/splitk-single-op` onto prod (six Metal backend files + `tests/test-backend-ops.cpp`; the form sits
   under `FC_mul_mm_sk_ks`, unset = the old pipelines byte for byte - re-prove with the seeded MUL_MAT dumps, section 6).
2. The flag is `GGML_MM_SKINNY_KS=8` on both lines (mode 2 and the route - ne01 = 5120, K >= 6144, widths 6-8 - are the
   defaults). It needs a manifest entry in `perf/pick.sh` (class NUM-TG, both lines); none exists.
3. Gate: MUL_MAT eval suite + the real shapes (`GGML_TEST_MM_EVAL_SHAPES`), the pinned width-8 round, the controller's
   `cost [..]` line. **And the multi-slot gate (`perf/run-multislot-gate.sh LONG=1`, both lines) - this list did not have
   it and the route had an allocation defect only a multi-sequence graph shows (section 10).** The texts fork: mint, do not replay (section 7).
4. Numerics are priced (sections 5, 6, 9); re-run section 9 only if the kernel or the files changed.
The harness scripts of this note are on the branch under `perf/splitk-harness/` (they carry the session's absolute paths:
set `B` and `SP`); `perf/kld-paired.py` (the paired reading of a `kld-fisher.py --out` rows file) is on prod.

Branch `exp/splitk-single-op` (off prod `23b8f5107`), worktree `llama.cpp-splitk`. Parent: `op-interaction.md` sections 4 and 4c.

## 1. What is being priced

`op-interaction.md` section 4 measured a stand-in: the existing q4_0 SoA skinny tile on `(m*s, K/s)` - the same weight bytes as
`s` times the threadgroups with chains `s` times shorter. At s = 4 it is 13-16% faster per call, which over the calls of a
width-8 round is ~3.8% of the q4 round. The stand-in is not a matmul of the original shape: it has no partial-sum combine.
This note builds the real kernel on the q4 line's two single-op rows (`ffn_down` K = 17408, out projection K = 6144; 64 calls
each per width-8 round) and measures what of the stand-in a kernel keeps.

Two layouts, one kernel source (`kernel_mul_mm_skinny_q4_0_soa_ks_f32`, the base tile's body), `GGML_MM_SKINNY_KS=2|4|8`:

| `GGML_MM_SKINNY_KS_MODE` | layout | threadgroup | combine |
|---|---|---|---|
| 1 | KS pairs of simdgroups in one threadgroup, one pair per K slice (the `exp/kv-splitk` form) | 64 x KS threads, KS x 5 KB | in threadgroup memory, slice order |
| 2 | the slice is a grid coordinate: KS x the threadgroups of the base tile | the base tile's (64 threads, 5 KB) | partials to the scratch after dst, a second dispatch behind a barrier sums them in slice order |

Mode 2's first dispatch is the stand-in exactly (plus a B offset). Both sum the partial tiles in slice order: a different K
summation order from the unsplit tile, NOT byte-identical (class NUM-TG).

**The combine pass, priced before the build** from this morning's group-timed profile of the q4 width-8 round
(`opi-ctl1-q4-d7-metalgroups`): a tiny dispatch alone in its group costs 10.2 us (`ADD f32 5120,8`, 128 per round; `SWIGLU
17408,8` 12.7 us, 64 per round). The op that consumes both rows is that residual ADD, already a group of its own - a combine
folded into it would cost nothing; as its own dispatch it is ~10 us against -56 us (`ffn_down`) and -16 us (out) of the stand-in.

## 2. Frozen forecast 6 (frozen 2026-11-10 before the first GPU run of the new kernel)

Isolated timing (`perf/run-shape-ladder.sh`, q4 pick env, n = 8), ratio to the base tile measured in the same session. Stand-in
ratios for reference (section 4 of the parent note): K = 17408: 0.908 / 0.844 / 0.815 at s = 2 / 4 / 8; K = 6144: 0.907 /
0.869 / 0.860.

Two readings that disagree about mode 1:

- **"The walker's chain"**: the fixed part of a dispatch follows the K each walker (pair of simdgroups) runs, however the
  walkers are packaged. Mode 1 at KS reproduces the stand-in at s = KS.
- **"The threadgroup's slot"**: a core hosts threadgroups by their thread count and memory; a KS-fold threadgroup takes KS slots
  and starts and ends as one unit, so the grid behaves as 160 long units, not 640 short ones. Mode 1 is flat or slower
  (>= 0.97) on these 160-threadgroup rows; the October k/v gain (32 threadgroups, 1.6 per core, cores not full) does not
  transfer.

The rows that separate them: mode 1 at KS = 4 on both K.

| row (5120 rows, n = 8) | form | KS = 2 | KS = 4 | KS = 8 | band |
|---|---|--:|--:|--:|--:|
| K = 17408 | mode 2 (stand-in + 10 us combine) | 0.94 | 0.87 | 0.84 | +-0.03 |
| K = 6144 | mode 2 | 0.99 | 0.95 | 0.94 | +-0.03 |
| K = 17408 | mode 1 (my bet: the walker reading, with a loss) | 0.93 | 0.88 | above KS = 4 | +-0.04 |
| K = 6144 | mode 1 | 0.93 | 0.90 | above KS = 4 | +-0.04 |

The mode-2 rows carry a second question: whether a barrier-separated dispatch inside one encoder costs what a group of its own
costs in the group-timed profile (10 us, which includes an encoder boundary) or less.

In the graph (q4 pinned width 8, group-timed profile, the better form): the wall of the `17408x5120` and `6144x5120` single-op
groups moves by the isolated per-call difference within +-30% (these groups hide nothing; the K = 6144 base is 138 us in the
graph against 124.5 isolated, so its gain may exceed the isolated one); every group the kernel does not touch within +-1%; the
round moves by the sum of the two. The text changes (summation order).

## 3. Result, isolated (2026-11-10, `kvquant-experiments/results/splitk-nov10/iso`, build `52c9deeb7`, q4 pick env, 4 mirrored reps, spread <= 1.6%)

Correctness first: `test-backend-ops test -o MUL_MAT` with `GGML_TEST_MM_EVAL_SHAPES` at 5120 x 17408 (n = 8), 5120 x 6144
(n = 8, 7) and 5100 x 17408 (n = 6): 1680/1680 for the base tile, mode 1 and mode 2 at KS = 4.

| row (5120 rows, n = 8) | base us | form | KS = 2 | KS = 4 | KS = 8 | forecast (2 / 4 / 8) | in band |
|---|--:|---|--:|--:|--:|---|---|
| K = 17408 | 360.0 | mode 2 | 0.916 | 0.837 | 0.816 | 0.94 / 0.87 / 0.84 | 2 of 3 (KS = 4 better by 0.033) |
| K = 6144 | 125.7 | mode 2 | 0.929 | 0.897 | 0.895 | 0.99 / 0.95 / 0.94 | 0 of 3 (better by 0.045-0.06) |
| K = 17408 | 360.0 | mode 1 | 0.968 | 1.043 | 1.250 | 0.93 / 0.88 / above KS = 4 | 2 of 3 |
| K = 6144 | 125.7 | mode 1 | 0.952 | 1.066 | 1.275 | 0.93 / 0.90 / above KS = 4 | 2 of 3 |

Per call: mode 2 at KS = 4 is -58.8 us (K = 17408) and -12.9 us (K = 6144); at KS = 8 -66.2 and -13.2.

- **Mode 1: "the threadgroup's slot" holds, my bet is refuted.** KS = 2 keeps a third of the stand-in's gain, KS = 4 is 4-7%
  slower than the unsplit tile and KS = 8 is 25-28% slower. A threadgroup that carries KS walkers is scheduled as one unit of KS
  times the size; on a 160-threadgroup grid that costs more than the shorter chains return. The October k/v gain of this layout
  (32 threadgroups, 1.6 per core) was a small-grid result and does not transfer.
- **Mode 2 is the stand-in, and the combine is nearly free when isolated.** K = 17408: 0.916 / 0.837 / 0.816 against the
  stand-in's 0.908 / 0.844 / 0.815. K = 6144: 0.02-0.035 above the stand-in = 3-4 us. The forecast charged 10 us (a group of
  its own in the group-timed profile); a second dispatch behind a barrier in the same encoder costs less than that here. Whether
  it stays that cheap in the graph is section 4.

## 4. Result, in the graph (2026-11-10, `skq-{ctl1,k4a,k8a,k8b,k4b,ctl2}-q4-d7-*`, q4 pinned width 8, Turbo4, 300 tokens, mode 2, run in that order)

| | ctl1 | ctl2 | KS = 4 (a, b) | KS = 8 (a, b) |
|---|--:|--:|--:|--:|
| anchor: round ms (GPU wait + draft call) | 121.2 | 122.0 | 117.4, 117.3 | 116.5, 116.6 |
| anchor: GPU wait `dec_syn_tg` ms | 106.8 | 107.4 | 103.2, 103.1 | 102.3, 102.3 |
| anchor t/s (the text differs between arms) | 31.56 | 31.38 | 32.87, 32.88 | 32.20, 32.18 |
| acceptance | 41.7% | 41.7% | 42.1% | 40.6% |
| sha of the 300 tokens | `86213d038a29` | `86213d038a29` | `f07b0f8c58e6` | `f07b0f8c58e6` |

Round: **-3.5% (KS = 4), -4.2% (KS = 8)**; the stand-in's ceiling was ~3.8% at s = 4. The text changes (one new sha, the same
for both slice counts); acceptance differs between KS = 4 and 8 because the drafter's own `ffn_down` is routed too.

Group walls (group-timed profile, us per group; the matmul's group contains its combine dispatch):

| group | calls/rd | ctl1 | ctl2 | KS = 4 | KS = 8 | d us (4 / 8) | d ms/rd (4 / 8) | isolated d us (4 / 8) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `ffn_down` 17408x5120 | 64 | 351.5 | 351.3 | 306.7, 306.9 | 300.4, 298.4 | -44.6 / -52.0 | -2.85 / -3.33 | -58.8 / -66.2 |
| out 6144x5120 | 64 | 137.6 | 137.9 | 130.7, 130.9 | 128.7, 129.0 | -7.0 / -8.9 | -0.45 / -0.57 | -12.9 / -13.2 |
| gate + up (untouched) | 64 | 555.1 | 555.8 | 556.2, 555.8 | 560.1, 557.3 | +0.5 / +3.2 | | |
| GDN input (untouched) | 47.4 | 202.9 | 202.8 | 205.2, 204.4 | 207.3, 205.5 | +2.0 / +3.6 | | |
| attention q+k+v (untouched) | 15.8 | 266.6 | 267.5 | 268.4, 268.2 | 270.7, 269.5 | +1.2 / +3.0 | | |
| drafter `ffn_down` 17408x5120 | 5 | 356.6 | 356.3 | 304.3, 307.0 | 298.8, 299.1 | -50.8 / -57.5 | | |
| drafter attn_q 5120x4096 + k + v | 5 | 127.3 | 128.6 | 163.5, 162.6 | 171.2, 170.4 | **+35.1 / +42.9** | | |

- **Forecast (the group wall moves by the isolated difference within +-30%)**: held for `ffn_down` (76-79% of the isolated
  gain), missed for the out projection (54-67%). In the group-timed profile a group pays ~14 us (`ffn_down`) and ~5 us (out)
  that the isolated run does not; the anchor (no profile) moves by 3.7-4.3 ms (KS = 4) and 4.5-5.1 ms (KS = 8) of GPU wait
  against 3.3 and 3.9 ms summed from the two groups and 4.6 / 5.1 ms from the isolated differences.
- **Untouched groups within +-1%**: held at KS = 4 (+0.1..+1.0%), missed at KS = 8 on the GDN input group (+1.8%).
- **The route must not take a row that shares its group.** The first route (rows 1025..5120) caught the drafter's attn_q
  (5120x4096, grouped with k and v): mode 2's barrier ends the concurrency group and that group went from 128 to 163-171 us.
  The route is now by shape: ne01 = 5120 and K >= 6144 (`ffn_down`, the out projections) - the rows that run alone.
- 16 slices add nothing over 8 (isolated, `iso16`: K = 17408 0.819 vs 0.817, K = 6144 0.885 vs 0.911).

## 5. Numerics on q4: pairwise decode KLD at width 8 (2026-11-10, `kld-pair-q4dec8-nov10`, 12 chunks x 2048 tokens, f16 cache both sides, q4 pick env, `-b 8 -ub 8`)

Base = the unsplit tile at width 8; each arm is the same file and env plus `GGML_MM_SKINNY_KS`.

| arm | mean KLD | median | 99.0% | 99.9% | max | same top | RMS dp |
|---|--:|--:|--:|--:|--:|--:|--:|
| self (unsplit again: the tool's floor) | 0 | 0 | 3.7e-5 | 5.1e-5 | 7.5e-5 | 100.000% | 0.001% |
| KS = 8 | 7e-6 +- 3e-6 | 0 | 4.5e-5 | 6.3e-4 | 0.038 | 99.984 +- 0.012% | 0.112% |
| KS = 4 | 8e-6 +- 4e-6 | 0 | 4.4e-5 | 8.1e-4 | 0.039 | 99.959 +- 0.018% | 0.079% |

The size of the decode-kernel moves already in the picks (`q4-decode-kld.md`: the width-4/5 half-product kernels 5e-6 / 8e-6
pairwise; the ud generic tile `GGML_MM_SKINNY_GEN` 2.5e-5 / 99.910%). A summation-order change. ~~Not an accuracy change:
neither order is the more exact one.~~ (That sentence was an argument, not a measurement - the owner asked 2026-11-11; the
paired run against the trained model is section 9: indistinguishable on both lines.) The 300-token pinned-width-8 text changes (`86213d038a29` -> `f07b0f8c58e6`).

## 6. The ud line: mode 2 on the generic tile (`kernel_mul_mm_skinny_t`, the slice as a grid coordinate under `FC_mul_mm_sk_ks_v`)

Route: stored q4_K / q5_K / iq4_xs SoA rows, ne01 = 5120, K >= 6144, the largest slice count up to the env's that cuts K on a
256-element superblock: `ffn_down` (K = 17408) takes 4, the out projection (K = 6144) takes 8 under `GGML_MM_SKINNY_KS=8`.
Unset, the constant folds to the unsplit tile.

Correctness (`splitk-nov10/ud-eval`): 20/20 at the real shapes for base, KS = 2, 4, 8; seeded outputs differ from the unsplit
tile by at most 4.8e-6 of the output's largest value.

Isolated (`splitk-nov10/iso-ud`, ud pick env, 4 mirrored reps, spread <= 0.9%), ratio to the unsplit tile:

| row (5120 rows, n = 8) | base us | KS = 2 | KS = 4 | env 8 | stand-in s = 4 (parent note) |
|---|--:|--:|--:|--:|--:|
| q5_K K = 17408 | 514.7 | 0.929 | 0.836 | 0.836 (takes 4) | 0.837 |
| iq4_xs K = 17408 | 447.4 | 0.984 | 0.882 | 0.883 (takes 4) | 0.874 |
| q4_K K = 17408 | 449.1 | 0.930 | 0.821 | 0.823 (takes 4) | 0.836 |
| q5_K K = 6144 | 183.9 | 0.934 | 0.870 | 0.857 | 0.858 (s = 8: 0.847) |

In the graph (`sku-{ctl1,k8a,k8b,ctl2}-ud-d7-*`, ud pinned width 8, Turbo4, 300 tokens, `GGML_MM_SKINNY_KS=8`):

| | ctl1 | ctl2 | KS (a, b) |
|---|--:|--:|--:|
| anchor: round ms | 149.2 | 148.7 | 144.4, 144.7 |
| anchor: GPU wait ms | 131.5 | 132.0 | 128.1, 128.4 |
| acceptance | 50.1% | 50.1% | 51.4% |
| sha of the 300 tokens | `ce826d8a3cbd` | `ce826d8a3cbd` | `ce826d8a3cbd` (unchanged) |

Round **-3.0%**. Group walls (us per group, controls agree within 2 us):

| group | calls/rd | ctl | KS | d us | d ms/rd |
|---|--:|--:|--:|--:|--:|
| `ffn_down` q5_K 17408x5120 | 22 | 490.7 | 418.8 | -72.0 | -1.58 |
| `ffn_down` iq4_xs 17408x5120 | 24 | 427.9 | 382.2 | -45.7 | -1.10 |
| `ffn_down` q4_K 17408x5120 | 10 | 420.2 | 356.9 | -63.2 | -0.63 |
| out q5_K 6144x5120 | 44 | 189.4 | 169.4 | -20.0 | -0.88 |
| gate + up iq4_xs pair (untouched) | 20 | 702.0 | 712.7 | +10.7 | +0.21 |
| gate + up iq4_xs + q4_K (untouched) | 13 | 671.0 | 677.4 | +6.5 | +0.08 |
| gate + up q5_K pair (untouched) | 9 | 766.1 | 765.1 | -1.0 | |

The four routed groups return 4.2 ms per round; the gate + up groups that contain an iq4_xs row give 0.3 ms back (cause not
measured; the q5_K and q4_K pairs do not move). Not routed and still unsplit: q6_K out (9 calls), iq4_nl / iq3_s `ffn_down` (3 each).

The unsplit kernels are untouched by the port: with the constant unset both lines' seeded MUL_MAT outputs are byte-identical to
the prod kernels' (1676 of 1676 per line against the dumps of `opinteract-nov10/r16`'s base arm; the q4 suite's 1644/1676
under seed 7 is the same count that arm had).

Numerics on ud (`kld-pair-uddec8-nov10`, 12 chunks, f16 cache, ud pick env, `-b 8 -ub 8`, base = the unsplit tile):

| arm | mean KLD | median | 99.0% | 99.9% | max | same top | RMS dp |
|---|--:|--:|--:|--:|--:|--:|--:|
| self | 0 | 0 | 3.7e-5 | 5.2e-5 | 5.9e-5 | 100.000% | 0.001% |
| `GGML_MM_SKINNY_KS=8` | 1.3e-5 +- 6e-6 | 0 | 4.4e-5 | 2.2e-3 | 0.075 | 99.967 +- 0.016% | 0.119% |

Under the generic tile's own adoption figure on this line (`GGML_MM_SKINNY_GEN`: 2.5e-5 / 99.910%).

## 7. At the picks' controller config (2026-11-10, `fuse-quick/skc-nov10-*`, `skc-nov10-free*`, `GGML_MM_SKINNY_KS=8`)

The lever touches widths 6-8 only, and the controller runs depth 7 on a minority of rounds. Its own cost table (ms per round by
width, from the `spec-ev` summary line) shows the kernel directly - width 8 moves, nothing else does:

| line, prompt | rounds at depth 3 / 7 | width-4 cost ctl -> KS | width-8 cost ctl -> KS | wide rounds' share of round time |
|---|--:|--:|--:|--:|
| ud, quick prompt (1200 tokens) | 315 / 26 | 97.2 -> 97.7 | 145.9 -> 141.5 (-3.0%) | 11% |
| q4, quick prompt | 278 / 19 | 87.1 -> 87.3 | 120.0 -> 114.8 (-4.3%) | 9% |
| ud, benchprompt f16 600 | 135 / 31 | 99.5 -> 99.2 | 149.4, 150.1 -> 145.8, 145.4 (-2.8%) | 26% |
| q4, benchprompt f16 600 | ctl 167 / 19 and 158 / 26, KS 153 / 30 and 158 / 26 | 89.7 -> 89.3 | 123.8, 121.6 -> 117.1, 117.5 (-4.4%) | 18% |

**A recorded pick trace cannot pair this lever.** Replaying one trace control / KS interleaved (4 + 4 per line) gave 0 desync
and a different text in every KS arm (ud `be98851759af` -> `48c866c01de7`, q4 `10d0f1452d54` -> `21eb189f8a1a`): the replay
forces the recorded depths onto a text that has left the recording, so its t/s (ud -1.6%, q4 +0.7%) compares two texts under
picks made for one of them. The pair instrument is for byte-identical levers.

Free-running canonical arms (`run-prod-pick.sh`, control / KS / KS / control per line):

| line | arm | control t/s (sha) | KS t/s (sha) | |
|---|---|---|---|---|
| ud | f16 600 | 32.415, 32.327 (`86b6e9b02cf0`) | 32.609, 32.729 (`86b6e9b02cf0`) | **+0.9%, same text and same picks in all four** |
| ud | Turbo4 600 | 30.414, 30.543 (`abc0c5af7300`) | 31.459 (`fff0c4979d71`), 31.067 (`64fbb927b28d`) | forked, two texts |
| ud | Turbo4 300 | 32.851, 32.619 (`d180ae89f168`) | 31.955, 32.175 (`ce826d8a3cbd`) | forked |
| q4 | f16 600 | 34.406, 34.251 (`441120c66064`) | 34.600, 34.628 (`441120c66064`) | **+0.8%, same text; +1.1% on the two runs with the same picks (158 / 26)** |
| q4 | Turbo4 600 | 34.193, 34.309 (`801cb0758d4e`) | 34.712 (`ae44d18ca4a9`), 34.262 (`8f9227a252c8`) | forked, two texts |
| q4 | Turbo4 300 | 34.501, 34.510 (`f07b0f8c58e6`) | 34.876 (`86213d038a29`), 34.862 (`7c5254d01b12`) | forked |

The Turbo4 controller arms fork on every KS run and two KS runs of one arm do not agree with each other: these arms decide by a
cost EMA and sit on logit ties, so a 1e-5-KLD change picks another member of each tie (the q4 Turbo4 300 texts `f07b0f8c58e6`
and `86213d038a29` are the two pinned-width-8 texts of section 4, swapped). Their t/s (-2.4..+3.2% against the control mean) is the texts', not the
kernel's. An adoption would re-mint those arms as a new lineage.

## 8. What the stone was hiding

- **The stand-in was the kernel.** A grid of `KS` times the base threadgroups, each walking a K slice, plus a combine dispatch,
  measures what `(m*s, K/s)` on the existing kernel measured, on every format: q4_0 0.837 / 0.816 (4 / 8 slices) against
  0.844 / 0.815; ud 0.82-0.88 against 0.84-0.87. The combine costs 0-4 us isolated and nothing visible on the anchor.
- **The other layout is refuted on these rows.** `KS` walkers inside one threadgroup (the October k/v form) is flat at 2 and
  slower at 4 and 8: the unit the scheduler places is the threadgroup. Forecast 6 bet on the wrong reading there.
- **A barrier inside an op ends its concurrency group**, so the form is only for rows that run alone; routed by shape.
- **Width-8 round: q4 -3.5% (4 slices) / -4.2% (8), ud -3.0%** - at or just under the ceiling of the parent note (~3.8 / ~3.9%).
- **At the picks: +0.8..0.9% on the standard prompt** (wide rounds are 18-26% of round time there), ~0.3% on a prompt where
  the controller rarely goes wide. The half-B lever of 2026-11-01 went from +3.3% to +1.0-1.6% the same way.
- **The price: a new sha lineage on both lines** (decode KLD 7e-6 / 99.98% on q4, 1.3e-5 / 99.97% on ud - inside what the
  picks already carry; against the bf16 model as trained the two arms are indistinguishable, section 9), a re-mint, and `KS` x 160 KB of scratch per routed op.

Forecast 6 ledger: mode 2 isolated 2 of 6 in band (every miss the kernel better than forecast: the combine was charged 10 us
and costs 0-4); mode 1 4 of 6, but both rows named to separate the readings (KS = 4) fell on the reading I bet against; in-graph `ffn_down` held, out projection missed (54-67% of
the isolated gain in the group-timed profile); untouched groups held at 4 slices, missed on one group at 8.

Open, if this is taken further: (a) the route misses q6_K out (9 calls), iq4_nl and iq3_s `ffn_down` (3 each) on ud;
(b) folding the combine into the residual ADD that consumes both rows (an own group of 10.2 us today) - the anchor says
there is little left to fold; (c) the gate + up groups with an iq4_xs row read +7..+11 us under KS on ud, cause not measured.

## 9. Against the trained model: the paired bf16 run (2026-11-11, `kvquant-experiments/results/splitk-nov10/bf16pair`, build `adb7bf1a1`)

The owner, 2026-11-11: "Did you run KLD against the f16 (bf16?) logits?" No - sections 5 and 6 are pairwise (the unsplit
kernel as the base), which prices the size of the move and not its sign. This is step 3 of the method
(`w6-verify-cliff.md`, "The paired run against the trained model"): both arms' width-8 decode logits (`-b 8 -ub 8`, f16
cache, the line's pick env, 24 chunks) written with `--kl-divergence-base`, then `perf/kld-fisher.py bf16.dat unsplit.dat
ks8.dat` over the same 24,552 positions against the Spark bf16 reference (`kld-base-kld-bf16ref-sep08.dat`, sha256 checked
after the copy from the share). Harness: `perf/splitk-harness/splitk_bf16pair.sh` (branch) + `perf/kld-paired.py`.

| arm vs bf16 | mean KLD | median | 99.9% | max | same top | PPL |
|---|---:|---:|---:|---:|---:|---:|
| q4 unsplit | 0.050221 | 0.020556 | 4.0414 | 13.56 | 90.710% | 6.3047 |
| q4 KS = 8 | 0.050239 | 0.020558 | 4.0413 | 13.54 | 90.714% | 6.3049 |
| ud unsplit | 0.010893 | 0.002630 | 0.7987 | 13.27 | 96.579% | 6.1283 |
| ud KS = 8 | 0.010954 | 0.002637 | 0.7946 | 13.06 | 96.583% | 6.1284 |

Paired per position, KL(bf16 || KS 8) - KL(bf16 || unsplit):

| | mean +- sem (positions) | sem over the 24 chunks | median | without chunk 6 | split the further arm | chunks further | top-token discordants (unsplit right / split right) |
|---|---:|---:|---:|---:|---:|---:|---:|
| q4 | +1.8e-5 +- 2.1e-5 | 0.9e-5 | +5e-8 | +1.1e-5 +- 1.2e-5 | 50.98% | 18 of 24 | 2 / 3 |
| ud | +6.1e-5 +- 7.5e-5 | 7.4e-5 | -1e-8 | -1.3e-5 +- 0.9e-5 | 49.43% | 11 of 24 | 4 / 5 |

- **Indistinguishable on both lines.** The paired means are inside one standard error of zero by position; the Fisher
  correlation of the two arms' deviations from bf16 is 1.000 (pooled and median) - against the trained model they are the
  same kernel, both carrying the weights' own distance (0.050 on q4, 0.011 on ud), with the split riding on top at 1/2800
  (q4) of it.
- **ud's mean is one position.** Position 6378 (chunk 6, a position where both arms already name the wrong token,
  62213 against bf16's 25328) reads 3.34 -> 5.12 nats: +1.785 / 24,552 = +7.3e-5, more than the whole +6.1e-5. Without chunk 6
  the ud difference is -1.3e-5 +- 0.9e-5 (the split nominally the closer arm). Chunk 6 is where the quantized model is
  already wrong (the same chunk as in the 2026-09-16 run); the kernel-level noise decides how wrong.
- **q4 has a faint tilt toward "further"** - 18 of 24 chunks, 50.98% of positions (z = +3.1 if positions were
  independent; they are not, a perturbation cascades through the teacher-forced cache). Its size, +1.8e-5, is what an
  independent perturbation costs by construction: adding a deviation of pairwise size e to an arm at distance a from a third
  point raises the expected distance by e's own KL (5e-6 pairwise here) whichever arm is called the base, so this is the
  perturbation's size again and not evidence that the long chain is the more exact order. ud does not show it (49.43%).
- **Top token:** the arms disagree at 7 (q4) and 9 (ud) of 24,552 positions; where exactly one is right, the split wins 3 to
  2 and 5 to 4. Same top against bf16 moves +0.004 pt on both lines.
- Route check from the same files (the unsplit file as base, the script's own reader): q4 5e-6 mean / 99.971% same top, ud
  7e-6 / 99.963% - the 12-chunk tool numbers of sections 5 and 6 again. The ud unsplit arm reproduces the 2026-09-16 pick
  row at width 6 (0.010904 / 96.583%).

- **The angle, measured (owner: "the dimensionality makes it unlikely to be much of either"?).** With a = the unsplit arm's
  deviation from bf16 and e = split - unsplit, both under bf16's distribution (from the saved rows: Var_e = Var_x + Var_y -
  2 Cov, Cov(a,e) = Cov - Var_x), the paired difference is Cov(a,e) + 1/2 Var_e. |e| / |a| is 0.4% (q4) / 1.0% (ud) at the
  median position, so full alignment at every position would move the distance by under 1% / 2% either way. The mean
  cos(a,e) is +0.007 +- 0.003 (q4) and -0.010 +- 0.003 (ud): no direction. Per position the cosine is NOT small - rms 0.46,
  |cos| > 0.5 at 31% of positions, an effective dimension of ~5 (the Fisher metric sees the few tokens that carry mass, not
  the 248K vocabulary) - so the cancellation happens over positions, not inside one, and the sample mean carries the
  heavy tail: the top 1% of positions hold 75% (q4) / 95% (ud) of sum Var_e; without them the paired mean is -1e-6 +- 8e-6
  (q4) / +7e-6 +- 1.3e-5 (ud). The prior fails only for a perturbation with a direction (a bias, a truncation, a kernel
  whose own error is part of a); that is what the paired run can catch, and for a summation order it found none.

**Reading for the decision:** the split is a change of 5e-6..1.3e-5 pairwise with no measurable sign against the model as
trained. The lineage cost (texts fork, the wide-round arms re-mint) stands; an accuracy cost does not.

## 10. Merge to prod 2026-11-12: the gate, the fold defect, the new references

Merged as `61a91c72e` (clean), built, then gated before the manifest entry was committed.

**Kernel gate (scratch `splitk-gate1`).** Real shapes: q4 19/19 with the flag unset and at `=8` (4 split pipelines), ud 20/20
and 20/20 (18 split pipelines). Flag unset against the pre-merge binary, seeded MUL_MAT dumps: 1676/1676 identical on both
lines - the unset route is the old pipelines byte for byte.

**Pinned pairs, split off / on, two alternating runs** (`splitk-nov12-ks{0,8}-r{1,2}`, `run-w8-decomp.sh` anchor step):

| arm | split off | split on |
|---|---|---|
| q4 depth 7, round | 121.1 / 121.4 ms | 117.0 / 116.6 ms (-3.6%) |
| q4 depth 7, text | `86213d038a29` | `f07b0f8c58e6` (on record: the Nov 10 q4 Turbo4 300 controller text) |
| ud depth 7, round | 149.1 / 149.2 ms | 144.7 / 145.2 ms (-2.8%) |
| ud depth 7, text | `ce826d8a3cbd` | `ce826d8a3cbd` |
| depth 3, both lines | record texts | record texts, round unchanged (the route does not fire at width 4) |

**The defect (found by the multi-slot gate, `msgate-nov12-ks8-r{1,2}`).** ud: all three slots printed `0000000000000000`,
acceptance 0, then `Invalid input batch`. q4: the sync guard fired - both command buffers `scheduled`, GPU start 0.000,
never launched. Deterministic (x2 each). Cause, read from the guard's graph dump: in a multi-sequence graph the GDN out
projection is `linear_attn_out-N  src0=q4_0_soa[6144 5120] src1=f32[6144 3 2 1]`. `ggml_metal_op_mul_mat` folds it to
`[6144, 6]` and calls the encoder with the FOLD, so `ggml_metal_mul_mat_skinny_ks` said 8 and the encoder bound the partials
at `dst + nbytes`; the allocation query (`ggml_metal_op_mul_mat_extra_splitk`, called by `get_alloc_size` with the graph's
3D node) failed the `ne[2] != 1` test and reserved nothing. 8 x 5120 x 6 x 4 = 983 KB written behind dst: over live tensors
(ud) or past the buffer (q4). It is the 2026-09-23 defect on a new scratch (`perf/slot-mix.md` Resolution, the rule in the
`metal-divergence-hunt` skill): a route that takes scratch behind dst is decided from the same FOLDED shape at allocation
and at encode. Fix: the allocation query folds first (`ggml_metal_mul_mat_soa_folds` / `_fold`), as
`ggml_metal_op_mul_mat_extra_src1f16` does. One-slot graphs never fold; every gate run on the branch was one slot.

Two things that hid it:
- The encoder's `assert(ggml_metal_op_mul_mat_extra_splitk(op) != 0)` asks the question about the encoder's own (folded)
  op, so it passes by construction even in a debug build. It does not compare against what the allocator was asked.
- `perf/vision/run-vision-multislot.sh` had no sync guard and counted only rows that came back: the hung q4 server held
  both concurrent phases for the driver's 1800 s each and the gate printed PASS over zero rows. Fixed the same evening
  (`GGML_METAL_SYNC_TIMEOUT`, a missing row is a failure).

**After the fix** (`msgate-nov12-ks8fix-r{1,2}`, `visgate-nov12-ks8fix{,-r2}`, both lines, every text read, acceptance
normal). The gates' rounds are 6-8 columns wide (3 slots x depth 1 = 6), the split's widths, so references move:

| gate | ud | q4 |
|---|---|---|
| multi-slot short | slot 2 `ff519f555a75` -> `a3c90139bbfd` (its text before 2026-09-24) | unchanged |
| multi-slot long | unchanged | execs:2 `28ff51768e4d`, execs:3 `db5040e9fdac`, mix:0 `64a49312d01f` (its text before DSpine), mix:2/3 = their execs twins |
| vision one slot | meal `e191c9ffa65e` | meal `69e91610d591`, sober `271b1bbc38ba` |
| vision multi-slot | quad/img-steak `f8fa7ab1fad7`, quad/img-bar `f51eae3fcd33` | mixed/txt-chat `2ca2755fa463`, mixed/txt-prose `520cee9650d9`, quad/img-rome `1f460b38490c`, quad/img-bar `8c9f36a98b85` |

Stable x2 (the one-slot vision rows x3: the pre-fix run printed the same shas, a one-slot graph never took the bad route).
The new references are in `perf/run-multislot-gate.sh` and `perf/vision/run-vision-gate-arm.sh` with dated comments.

Attribution of the vision moves (`visgate-nov12-ks0-*`, the same manifest with `GGML_MM_SKINNY_KS=0`, one run): the vision
gate had not been run since DSpine became the drafter. With the split off, q4 one-slot holds its old references and
mixed/txt-prose alone moves (`f63f6c798c0b`); ud multi-slot holds and the one-slot meal / tonic / sober rows move
(`409d7afd0716` `8e79eec2ff22` `313003ab0d24`; tonic is "which costs" for "and it costs"). So part of the vision movement
is the drafter (which rounds accept decides the column a token is computed in), and the one-slot arm at fixed depth 1
does reach the split through its 6-8 token prefill chunks. The recorded references are the split-on ones, the pick.

## Log

- 2026-11-10: opened; forecast 6 frozen (27e55f9c8); both layouts built on the q4_0 SoA tile (52c9deeb7), mode 1 refuted,
  mode 2 = the stand-in; route gated to the rows that run alone; ud port on the generic tile; in-graph, KLD and controller
  config on both lines (2cac9acd5 + this commit). Not merged; the owner decides.
- 2026-11-11: the paired run against the bf16 as-trained reference (section 9), after the owner asked whether the KLD was
  against the trained model: it was not; now it is - indistinguishable on both lines. The "neither order is the more exact
  one" sentences struck.
- 2026-11-11: PARKED. Owner: "I think I'm going to take your original advice and park this for now (note on prod though) and combine it with something that already changes the lineage". Docs + skill section + `perf/kld-paired.py` to prod; code stays on the branch; worktree removed.
- 2026-11-12: MERGED + PICKED with the DSpine mint (owner: "All looks good I think. Merge and mint."). The multi-slot gate
  found the fold defect of section 10 before the mint; fixed, references re-recorded.
