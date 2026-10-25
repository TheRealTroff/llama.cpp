# The small-op census rows: is their time on the wall? 5120x48 GDN projections (CLOSED: no), 5120x1024 k/v (q4: 1 ms, 0.9%) - 2026-10-25

The Oct 24 census (`kernel-census.md`, dated section) charges the two GDN projections per layer, `ssm_beta` and
`ssm_alpha` (`MUL_MAT q4_0|q8_0 s0=[5120,48] s1=[5120,8]`, 96 calls per round), 70-85 us per call at width 8 = 54x the
byte floor, ~5% of the serialized decode GPU time on both lines. The same row was the #1 lever of
`round-decomp-post-fa-split.md` (2026-08-22) and `small-ne01-routing.md` refuted it at e2e the same day: the mv-nc route
cut the profiled call -35% and the wall 0.0%, because the projections hang off the same normed input as `ssm_in` and run
under it in the concurrent encoder, which the profiler (one timed encoder per op) serializes. The owner asked why the
offline concatenation of the two weights into one 5120x96 tensor would not be a win; the answer was that it halves the
dispatch count (each dispatch costs the same ~80 us latency chain regardless of 48 or 1024 rows) and that both the route
and the concatenation only pay if the shadow is gone. Owner: "Measured we go then."

## Method

Branch `exp/gdn-proj-shadow` (worktree `llama.cpp-gdnshadow`), harness `perf/run-gdn-proj-shadow.sh`, prod `aceb52081`
+ one env gate. Pinned width 8 (PICK_SPEC_EV=0, DFlash depth 7), the manifest env per line, Turbo4 cache at the pick's
100K allocation, chat-templated benchprompt (8.3K tokens), 300 tokens, `-lv 3`. The verdict is the pinned verify ROUND
(spec-prof `dec_syn_tg` GPU wait + `draft_call`), interleaved with controls, two passes:

| arm | env | what it prices |
|---|---|---|
| control | pick | - |
| small48 (q4) | `GGML_MV_NC_SMALL=48` | the Aug 22 mv-nc route (`kernel_mul_mv_q4_0_f32_nc8`) for this row only; byte-identical |
| small2048 (q4) | `GGML_MV_NC_SMALL=2048` | + the `[5120,1024]` k/v rows (the census's second reading, 5.5x floor) |
| skip48 (both) | `GGML_MM_SKIP_NE01=48` | the op is NOT encoded at widths 2..8 (new gate in `ggml_metal_op_mul_mat_impl`, default off, never in a pick): the deletion probe = the upper bound any replacement kernel or the 5120x96 concat could return. Output is garbage; read the round, never the t/s |

ud has no q8_0 mv-nc route, so the deletion probe is its only arm. Reference width-8 rounds, Oct 1 sweep (`wsweep-oct01`,
unprofiled): q4 123 ms (102.4 + 20.5), ud 157 ms (128.0 + 29.3); the census's profiled rounds were 137.7 / 174.6.

Reading rule (`ceiling-probe-vs-replacement-cost`): if skip48 does not move the round, nothing built for this shape can;
if it does, the route (small48) says how much a real kernel reaches, and the concat is bounded by half the skip delta.

## Results (`gdnshadow-oct25`, 02:29-02:53, 18 arms, binary 02:28 of this branch)

dec_syn_tg = the pinned width-8 verify round's GPU wait, ms; delta against the mean of the same pass's controls (q4 has
three controls per pass, ud one). Controls: q4 105.96/105.67/105.95 (pass 1), 106.60/106.47/106.60 (pass 2), sha
`86213d038a29` x6; ud 136.54 / 136.32, sha `ce826d8a3cbd` x2 - the census shas, the Oct 1 rounds.

| line | arm | dec_syn_tg p1 | p2 | round p1 | p2 | sha | census charge |
|---|---|--:|--:|--:|--:|---|--:|
| q4 | small48 (mv-nc route, this row) | +0.16 | -0.80 | +0.28 | -0.85 | `55d89be28ef2` (moved = the route fired) | 6.8 ms |
| q4 | small2048 (+ k/v rows) | +0.93 | +0.25 | +1.78 | +1.05 | `eb45489ddc45` | 6.8 + 2.4 ms |
| q4 | **skip48 (deletion)** | **-0.56** | **-1.33** | -0.54 | -1.37 | `e9d25c38a1bc` | 6.8 ms |
| ud | **skip48 (deletion)** | **-0.18** | **+0.35** | -1.03 | -0.45 | `6f6566d51fe5` | 8.1 ms |

- **The shadow holds on both lines.** Deleting both projections outright returns 0.5-1.3 ms of the q4 round (0.4-1.1%,
  against 6.8 ms = 5.6% charged) and nothing on ud (-0.2 / +0.4 ms, against 8.1 ms). About 85% of the row's serialized
  time on q4 and all of it on ud is hidden under `ssm_in` in the concurrent encoder, exactly as `small-ne01-routing.md`
  found on 2026-08-22 at width 7 - the Oct graph (fusion, rs slide, head-major cache, GDN decode kernels) did not change
  the dependency structure that hides it.
- **The route captures none of the ~1 ms that is exposed on q4** (small48 -0.3 ms averaged over the passes, inside the
  0.4 ms control band); the wider route (k/v rows too) LOSES 1-1.8 ms per round, 0.8 of it in the drafter, where the
  nc8 kernel is slower than the skinny tile on the 1024-row shapes.
- **Bound on the 5120x96 concatenation:** at most half the deletion delta (one 80 us dispatch of two stays) = ~0.5 ms
  per q4 round (0.4%) and ~0 on ud, for a new stored tensor, loader and file lineage on both lines. Not worth building.
- The mv-nc nc8 kernel is NOT byte-identical to skinny at width 8 on this file (Aug 22 recorded identical output at
  width 7): the sha moved on both small* arms, so even the free route would be a lineage. Its +6% t/s on the small48
  arm is the different text accepting better (45.6 vs 41.7%), not speed - the round says flat.
- The ud skip arm's draft_call -0.8 ms and acceptance 33.9% are the garbage output (the stale dst buffer feeds the
  gate), not a GPU effect; on q4 the stale buffer happened to hold near-correct values (acceptance 42.0 vs 41.7).

**Verdict:** the census's top reading is a serialized artifact, re-confirmed on the Oct pick at width 8 on both lines.
`kernel-census.md` carries the pointer. The next census reading in line is the q4 `q4_0 5120x1024 n=8` row (1.7%
serialized) - same shadow question first (`GGML_MM_SKIP_NE01=1024` is one arm away), then the Turbo4 prefill FA kernel
(1.47x roof, 2.7x class-best instructions), which sits on the serial chain and is the long-context lever.

## Second row, same question: `q4_0 5120x1024 n=8` (attn_k/attn_v), `gdnshadow-oct25-kv`, 09:02-09:18

Census: q4 `mul_mm_skinny_q4_0_f32` 74 us/call, 5.5x floor, 65% stall, 32 calls = 2.4 ms/round (1.7% serialized); not a
top row on ud (its k/v tensors are K-quants). Target carries 34 such tensors, the drafter 10 (all q4_0), so
`GGML_MM_SKIP_NE01=1024` hits both; `dec_syn_tg` isolates the target. The skipped K/V feed the attention cache, so the
output collapses (NaN logits -> an invalid token -> `Invalid input batch` after ~262 rounds); every timed round is still
a width-8 verify, so the GPU wait stands and the t/s column is void.

| line | pass | control dec_syn_tg | skip1024 | delta | charge |
|---|---|--:|--:|--:|--:|
| q4 | 1 | 106.31 | 105.25 | **-1.06** | 2.4 ms |
| q4 | 2 | 106.97 | 105.89 | **-1.08** | 2.4 ms |
| ud | 1 | 136.51 | 136.73 | +0.22 | - |
| ud | 2 | 136.58 | 136.74 | +0.16 | - |

- **q4: ~45% of this row IS on the wall** - 1.07 ms per round, reproduced to 0.02 ms across the passes = 0.9% of the 121 ms
  round. Unlike the 48-row projections, k and v run next to attn_q (`[5120,12288]`-class) and their 32-threadgroup
  starvation chain outlasts part of the concurrency group. Upper bound of any replacement kernel: 1.07 ms (a kernel at the
  byte floor); a realistic 2x-floor form ~0.6-0.8 ms (0.5-0.7%). The one existing alternative, the mv-nc nc8 route, was
  measured in the first run (small2048 arm): it LOSES 0.25-0.93 ms of verify wait on these rows. So the prize needs a new
  form - a split-K or 16-row skinny tile for ne01 <= 1024 at widths 6-8 - for under 1% on q4 only. Ranked small; owner.
- **ud: nothing** (+0.2 ms, noise). The ud k/v rows are hidden.

Updated reading rule for the census table: the skip arm is cheap (20 min for both lines, two passes) and the shadow is
row-specific - 85-100% for the 48-row GDN projections, ~55% for the 1024-row k/v - so no fixed discount applies; measure
each small-op row before pricing a kernel for it.

**Method kept:** `GGML_MM_SKIP_NE01=<rows>` (this branch, `ggml_metal_op_mul_mat_impl`) prices any matmul shape's shadow in
one arm: skip it, read the pinned round. A per-call or census number for a small op is a claim about the wall only
after that arm. Parked: worktree removed, branch `exp/gdn-proj-shadow` kept (gate + harness + this note).
