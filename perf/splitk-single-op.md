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
