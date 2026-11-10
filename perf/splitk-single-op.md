# Split-K for the 5120-row matmuls that run alone in their group (2026-11-10, owner: "let's lift that stone")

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
| K = 17408 | 360.0 | mode 1 | 0.968 | 1.043 | 1.250 | 0.93 / 0.88 / above KS = 4 | 1 of 3 |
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
pairwise; the ud generic tile `GGML_MM_SKINNY_GEN` 2.5e-5 / 99.910%). A summation-order change, not an accuracy change:
neither order is the more exact one. The 300-token pinned-width-8 text changes (`86213d038a29` -> `f07b0f8c58e6`).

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
