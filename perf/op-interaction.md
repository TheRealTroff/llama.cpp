# Op interaction: from per-op times to the group wall (opened 2026-11-10, branch `exp/op-interaction`, worktree `llama.cpp-opinteract`)

Owner 2026-11-01: "great that we can model individual kernels; still some work to do before we can predict how they interact."
2026-11-10: "I'd really like to see what's behind the op-interaction door." This note is item (1) of the open list in
`kernel-perf-model.md`'s State block. Tool: `perf/group-wall-model.py`. Inputs are the existing mode-1 / mode-2 profile pairs of
`census-groups.md` (no new GPU run for sections 1-3).

## 1. What the graph gives the model to work with

Decode at pinned width 8, group walls per round (`halfb-base-nov01` + `grp60` for ud, `cgroups-oct25` for q4):

| members per group | ud groups/rd | ud W ms/rd | ud S/W | q4 groups/rd | q4 W ms/rd | q4 S/W |
|---|--:|--:|--:|--:|--:|--:|
| 1 | 777 | 75.0 | 1.01 | 736 | 57.2 | 1.01 |
| 2 | 165 | 49.3 | 1.10 | 164 | 40.0 | 1.10 |
| 3 | 152 | 30.7 | 1.39 | 149 | 24.0 | 1.36 |
| 4+ | 7 | 6.5 | 1.12 | 4 | 4.4 | 1.14 |
| all | | 161.5 | 1.11 | | 125.7 | 1.11 |

70% of the groups and 46% of the wall are single-op: the layer is a dependency chain and the only independent sets are
gate+up, q+k+v and the GDN input block (in_proj + the two 48-row projections). All of the hiding (18.5 ms ud, 13.5 ms q4) is in
those two- and three-member groups. Members are encoded big op first: `in_proj | 48 | 48`, `q | k | v`.

## 2. The law: a group is one dispatch of the combined grid

A matmul run alone costs `t = c0 + work`. `work` is its threadgroup k-steps at the kernel's saturated rate - the ceiling X of
`kernel-perf-model.md`'s nine-kernel table: `work = K*m / (1024 * 20 cores * X)` us. `c0` is the under-fill of its own grid
(the Oct 30 grid ladder: 8 threadgroups per core run at 79% of X, 16 at 82%, 32 at 92%, 64 at 97%; `T(m)` at fixed K is close to
affine, `T` at fixed m is proportional to K). In a group the cores stay full across the members, so the group pays one
under-fill, the dominant member's:

    W = max( longest member alone,  t_dom + sum of the OTHER members' saturated work )

Nothing is fitted to a group wall; `t` comes from mode 1, X from the pad ladders of 2026-10-30.

Score on every multi-member decode group with a member >= 40 us (total error / wall-weighted mean |error| per signature):

| pair | W ms/rd | law | SUM (the census charge) | MAX (perfect overlap) |
|---|--:|--:|--:|--:|
| ud width 8 (mask 60, Nov 1) | 85.7 | -1.0% / 3.0% | +20.3% / 20.6% | -27.8% / 28.1% |
| ud width 8 (Oct 25) | 85.2 | -1.4% / 3.6% | +19.5% / 19.7% | -28.3% / 29.0% |
| ud width 8, mask 63 with the hazard bug (another partition) | 41.9 | -0.3% / 4.3% | +23.9% / 24.1% | -19.6% / 20.3% |
| q4 width 8 | 67.7 | -0.2% / 4.1% | +18.7% / 18.8% | -30.7% / 31.0% |
| ud width 4 (rates from the run's own slopes) | 62.2 | +4.0% / 7.9% | +8.6% / 8.8% | -35.6% / 35.9% |
| q4 width 4 (slopes) | 54.3 | -4.2% / 5.8% | +7.5% / 7.6% | -37.5% / 38.0% |

Width 8, by group: ffn pairs on the generic tile -1.5..-3%, the q4_0 SoA pair +2.7%, GDN input block on ud -0.3..-1.4%,
`L2 | L2 | 6144-row` -2..-3%. The misses have one shape - a small latency chain encoded AFTER a big member: q4 GDN input block
-8.9% (207 measured, 189 predicted), q4 `q | k | v` -5.7%, and at width 4 the same two groups -14..-17%. Width 4 is the
byte-bound regime, where X does not apply and a pair hides nothing (S/W 1.00-1.02); the slope source has no rate for the
small-row kernels there. Width 4 is not covered yet.

What the law already explains without being told:
- `kv-splitk.md`: split-K made k/v 40% faster alone and returned 3-7 us in the group. In the law k and v cost their saturated
  work in the group, and split-K does not change work. It returned 14-17 us per layer on the q4 GDN input block: that group is
  the one where W (207) sits above `t_dom + work` (189) - a chain, and 207 - 189 = 18.
- `gdn-proj-shadow.md`: deleting the 48-row projections returned 0.5-1.3 ms on q4 (law: (207 - 187) x 44 groups = 0.9 ms) and
  ~0 on ud (law: 3-7 us x 46 groups = 0.2-0.3 ms, inside that probe's +-0.4).
- The mask-63 hazard bug: the walls of the partition it produced are predicted as well as the normal one's (-0.3% / 4.3%).

## 3. Where the law says the time is: under-fill in single-op groups

`group-wall-model.py --underfill`: time above saturated work, per op.

| line, width 8 | single-op matmul groups: wall | above saturated work | share of the round's group walls | multi-member groups: above saturated work |
|---|--:|--:|--:|--:|
| ud | 55.6 ms/rd | 16.9 ms/rd | 10.5% | 15.7 ms/rd (9.7%) |
| q4 | 39.8 ms/rd | 9.7 ms/rd | 7.7% | 6.6 ms/rd (5.3%) |

The single-op rows are the 5120-row outputs, 160 threadgroups = 8 per core, the smallest big grids in the graph:

| op (width 8) | calls/rd | t us | work us | t at | under-fill ms/rd |
|---|--:|--:|--:|--:|--:|
| ud ffn_down q5_K 17408x5120 | 22 | 514 | 332 | 0.65 of X | 4.0 |
| ud attn/GDN out q5_K 6144x5120 | 44 | 195 | 117 | 0.60 | 3.4 |
| ud ffn_down iq4_xs 17408x5120 | 24 | 451 | 317 | 0.70 | 3.2 |
| ud ffn_down q4_K 17408x5120 | 10 | 448 | 284 | 0.63 | 1.6 |
| q4 ffn_down q4_0 17408x5120 | 64 | 364 | 273 | 0.75 | 5.8 |
| q4 out q4_0 6144x5120 | 64 | 141 | 96 | 0.68 | 2.9 |

The interaction reading: the grouped ops (gate+up, q+k+v, in_proj + projections) already have their under-fill hidden by their
neighbours - which is why split-K on k/v paid nothing in the graph. The ops where nothing hides it are the ones that run alone,
and they have the smallest grids. `kv-splitk` put the finer grid on the rows where the group had already paid for it.

## 4. Frozen forecast 1 - the constant-bytes shape ladder (frozen 2026-11-10 before the first run)

Probe: the existing kernel at `(m*s, K/s)`, s = 1, 2, 4, 8, n = 8 - the same weight bytes as `s` times more threadgroups with
chains `s` times shorter. It is the ceiling for a split-K form of the row (no partial-sum combine, K order changed = a numerics
question for the real kernel, not for the probe). Isolated timing (`perf/run-shape-ladder.sh`, prod binary, pick env).

Forecast: `T(s)/T(1) = e1 / (1 - (1 - e1) * r(s))` with e1 = the row's in-graph efficiency above and r(s) = the share of the
under-fill left at s times the grid, read off the q4_0 SoA K=5120 ladder of Oct 30 (r(2) = 0.83, r(4) = 0.40, r(8) = 0.16).

| row | e1 | s = 2 | s = 4 | s = 8 |
|---|--:|--:|--:|--:|
| q4_0 SoA 5120 x 17408 (ffn_down) | 0.75 | 0.95 | 0.83 | 0.78 |
| q4_0 SoA 5120 x 6144 (out) | 0.68 | 0.93 | 0.78 | 0.72 |
| q5_K SoA 5120 x 17408 | 0.65 | 0.92 | 0.76 | - (K/8 is not a multiple of 256) |
| iq4_xs SoA 5120 x 17408 | 0.70 | 0.93 | 0.80 | - |
| q5_K SoA 5120 x 6144 | 0.60 | 0.90 | 0.71 | 0.64 |

Band +-0.05 on each ratio. The null that would refute the reading: the 5120-row shortfall is a cost of the long K walk itself
(activation panel, chain), not under-fill - then the ladder is flat (ratios >= 0.97).

## 5. Open after the ladder

- The encode-order question: every miss of the law is a small chain encoded after a big member. If the scheduler starts
  dispatches in encode order, encoding the chains first is a byte-identical reorder worth ~18 us per q4 GDN input block and
  ~15 us per q4 attention block (~1 ms/round on q4, ~0.3 ms on ud). Needs a graph-order or encode-order knob; not built.
- Width 4 (byte-bound): rates for the mv kernels, then the same score.
- Non-matmul members (GDN kernel, FA) are charged `t - 5 us`; they are single-op groups at width 8, so this is untested.

## Log
- 2026-11-10: opened. Law + scores + under-fill table from existing profile pairs; forecast 1 frozen.
