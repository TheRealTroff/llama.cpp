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

### Result (2026-11-10, `kvquant-experiments/results/opinteract-nov10/shape-{q4,ud}`, prod binary of Oct 30, 3 mirrored reps, spread <= 1.8%)

| row | T(1) us | s = 2 | s = 4 | s = 8 | forecast (2 / 4 / 8) | in band |
|---|--:|--:|--:|--:|---|---|
| q4_0 SoA 5120 x 17408 | 356.8 | 0.908 | 0.844 | 0.815 | 0.95 / 0.83 / 0.78 | 3 of 3 |
| q4_0 SoA 5120 x 6144 | 124.5 | 0.907 | 0.869 | 0.860 | 0.93 / 0.78 / 0.72 | 1 of 3 |
| q5_K SoA 5120 x 17408 | 512.9 | 0.957 | 0.837 | - | 0.92 / 0.76 | 1 of 2 |
| iq4_xs SoA 5120 x 17408 | 446.3 | 0.989 | 0.874 | - | 0.93 / 0.80 | 0 of 2 |
| q5_K SoA 5120 x 6144 | 183.4 | 0.915 | 0.858 | 0.847 | 0.90 / 0.71 / 0.64 | 1 of 3 |
| q4_K SoA 5120 x 17408 (no forecast frozen) | 449.6 | 0.967 | 0.836 | - | - | - |

**Score: 6 of 13 ratios inside the band; every miss is the forecast too optimistic (by 0.06-0.21). The null is refuted on
every row: at 4x the grid the same bytes run 13-16% faster.** What the misses say:
- The forecast took the whole distance to the pad-ladder ceiling X as recoverable under-fill and transferred the q4_0 SoA
  K=5120 recovery curve to every kernel. The generic-tile kernels do not reach X by grid size: at 27-32 threadgroups per core
  they run at 0.76-0.77 of it, in the graph (the 5120x17408 rows) and on this ladder (q5_K at s = 4: 429 us against 332 of work).
  For those kernels "work at X" overstates what a neighbour or a finer grid can hide by about half.
- The K=6144 rows saturate at s = 4 (768-K chains are 24 k-steps: the per-threadgroup fixed cost shows).
- The base rows agree with the graph for the long-K shapes (q4_0 357 isolated vs 364 mode 1, q5_K 513 vs 514, iq4_xs 446 vs 451)
  and are 6-13% faster isolated for K=6144 (124.5 vs 141, 183 vs 195): for those the in-graph gain may be larger than the ladder's.

**What it prices.** A finer grid of shorter chains on the 5120-row single-op matmuls (a split-K form, s = 4), ceiling before the
partial-sum combine, taking the ladder's us per call times the calls per width-8 round:

| line | ffn_down | out (6144 x 5120) | total per width-8 round | of the round |
|---|--:|--:|--:|--:|
| q4 | -56 us x 64 = 3.6 ms | -16 us x 64 = 1.0 ms | ~4.6 ms of 121.6 | ~3.8% |
| ud | q5_K -84 x 22, iq4_xs -56 x 24, q4_K -74 x 10, other formats ~0.5 = 4.4 ms | q5_K -26 x 44 + others ~0.4 = 1.6 ms | ~6.0 ms of 155.3 | ~3.9% |

These are single-op groups, so a per-call gain is a wall gain (the prefill rule). Caveats, all of them the reason this is a
ceiling and not a forecast of a kernel: (a) the probe is not split-K - it has no combine pass and no shared activation panel;
(b) a real split-K changes the K summation order = NUM-TG on both lines (the `kv-splitk` lineage question, owner's); (c) the
pick runs the controller's widths, and this is the width-8 round - the half-B lever's +3.3% at width 8 was +1.0..1.6% at
controller rounds; (d) whether the gain comes from MORE threadgroups or SHORTER chains is not separated: the Oct 30 ladders say
efficiency follows threadgroups per core and not K (K x16 at 8 per core: 10.7-12.5 k-steps/us/core throughout), which would
~~make a 16-row tile (twice the threadgroups, same K order, byte-identical) worth trying before split-K. No knob for rows per
threadgroup exists; that is a kernel-form experiment.~~ **WRONG, corrected the same day (section 4b): the 16-row tile was built
three times in August and was flat each time; the record separates the two.**

## 4b. The byte-identical route for the single-op rows is closed by the record (2026-11-10, owner: "Try byte-identical first")

Section 4 (d) offered a 16-row tile as the byte-identical form to try before split-K. The record already holds that experiment,
on the q4_0 skinny kernel, three times, and I had not read it when I wrote (d):

| note (date) | form | grid at ffn_down | ffn_down 5120 x 17408 | gate/up 17408 x 5120 |
|---|---|---|--:|--:|
| `skinny-nr0-refuted.md` (08-23) | `NR0=16`, one simdgroup per threadgroup, staged B | 320 TG, 320 sg | 431.9 vs 434.3 us (flat) | +4% |
| `skinny-tpr-bsplit.md` (08-24) | 8 rows per simdgroup (4 threads per row), 4 simdgroups per threadgroup | 160 TG, 640 sg | -0.3% | +7.7% |
| `skinny-grid-refuted.md` (08-25) | `g16`: 16 rows, one simdgroup, B read direct (2048 B smem) | 320 TG, 320 sg | +0.3% | 0.0% |

The third carried a counter replay: resident simdgroups per core at ffn_down rose 1.79 -> 2.11 and the time did not move.
With an 8x8 MMA and 8 columns a simdgroup holds at least 8 rows, so twice the simdgroups is all a same-K-order form can reach,
and every such form re-reads the activations once more per row (B traffic per unit of weight doubles; one B tile load per MMA
instead of per two). Those kernels are a generation old (block q4_0 rows, f32 B, width 7, before the B split and the SoA
rows: 434 us where today's tile runs 357), but the structure that closed them is the same in today's tiles, and today's ladder
leaves less room than they had: at twice the grid the constant-bytes ladder gives 0.91 on q4_0 and 0.96-0.99 on the ud tiles
BEFORE any doubled B cost. **Not rebuilt. What the ladder of section 4 measures is the split-K shape (s x the threadgroups, each
walking K/s activations: B traffic per weight byte unchanged), not a row tile; its 13-16% at s = 4 has no byte-identical form.**

What stays unseparated for the model is where the ladder's gain comes from: more threadgroups in the grid, or shorter chains.
Forecast 4 separates them on today's kernels with no new code.

### Frozen forecast 4 - the row ladder at constant K (frozen 2026-11-10 before the first run)

Probe: the existing kernel at s x the rows and the SAME K (s x the weight bytes, s x the threadgroups, full-length chains, B
traffic per weight byte unchanged), n = 8. Ratio r(s) = T(s m, K) / (s T(m, K)): time per unit of work against the 5120-row
grid. Priors: the Oct 30 grid design at K = 5120 (q4_0 SoA 12.5 -> 13.1 -> 14.6 k-steps/us/core at 8 / 16 / 32 threadgroups
per core = 0.95 / 0.86; q5_K 8 -> 16 per core 0.95), and section 3's in-graph efficiencies (generic tiles 0.65-0.70 of X at 8
per core, 0.76-0.77 at 27-32).

| row | r(2) | r(4) | ladder of section 4 at s = 2 / 4 (shorter chains too) |
|---|--:|--:|---|
| q4_0 SoA 5120 x 17408 | 0.94 | 0.85 | 0.908 / 0.844 |
| q4_0 SoA 5120 x 6144 | 0.93 | 0.83 | 0.907 / 0.869 |
| q5_K SoA 5120 x 17408 | 0.95 | 0.85 | 0.957 / 0.837 |
| iq4_xs SoA 5120 x 17408 | 0.96 | 0.91 | 0.989 / 0.874 |
| q5_K SoA 5120 x 6144 | 0.94 | 0.85 | 0.915 / 0.858 |

Band +-0.03. Reading: r(s) equal to the ladder's ratio = the gain is the grid's (threadgroups per core at constant B traffic
per byte) and chain length adds nothing - a split-K form is then worth exactly its grid; r(s) clearly nearer 1 than the ladder
= the shorter chain is part of it. The null: r(s) >= 0.97 everywhere (the grid does nothing at full-length chains; all of the
ladder is chain length).

### Frozen forecast 5 - the 16-row re-cut on today's kernels, both lines (frozen 2026-11-10 before the first run)

Why run a form the record refuted three times: every August build was the q4_0 kernel of its day; the ud generic tile, the row
that reads lowest against its ceiling (0.60-0.65), never had its rows re-cut. Two readings of "the 5120-row matmuls run under
their ceiling", and they disagree on this probe:
- **work per core** (the reading of this section): a dispatch costs its work plus a fixed part that follows the chain; cutting
  the same rows into twice the threadgroups changes neither. Ratio 16-row / 32-row = 1.00, plus what the doubled B traffic
  costs (August: 0 on ffn_down, +4% on gate/up).
- **threadgroups per core**: the re-cut is the row ladder's s = 2 point without the extra work: the r(2) of forecast 4.

Probe: `GGML_MM_SKINNY_R16=<rows>` on `exp/skinny-r16` (`FC_MUL_MM + 16`: the q4_0 SoA tile and the generic tile as 16-row
threadgroups of one simdgroup, 32 threads, 3072 B of threadgroup memory instead of 5120; same simdgroups, same K order, B staged
by 32 threads at 16 activations each). Isolated, n = 8, mirrored reps; ratio T(16-row) / T(32-row):

| row | work per core (forecast) | threadgroups per core would give |
|---|--:|--:|
| q4_0 SoA 5120 x 17408 (ffn_down) | 1.00 | 0.91 |
| q4_0 SoA 5120 x 6144 (out) | 1.02 | 0.92-0.99 |
| q4_0 SoA 17408 x 5120 (gate/up, control: a full grid) | 1.04 | ~1.0 |
| q5_K SoA 5120 x 17408 | 1.02 | 0.91 |
| iq4_xs SoA 5120 x 17408 | 1.02 | 0.97 |
| q5_K SoA 5120 x 6144 | 1.02 | 0.93 |

Held = ratio >= 0.97 on the three rows where the readings differ by more than the noise (q4_0 down, q5_K down, q5_K out);
refuted = <= 0.94 there. Byte identity is checked on seeded dumps before any timing is read.

## 5. Frozen forecast 2 - encode order inside a group (frozen 2026-11-10 before the first run)

Every miss of the law is a small latency chain encoded after a big member (q4 GDN input block 207 us measured, 189 by the
law; q4 `q | k | v` 268 vs 253). Two readings, one probe:
- **Late start**: the scheduler starts dispatches in encode order, the chain starts when the big member's queue has drained and
  then runs its own length. Then encoding the chains FIRST removes the excess: q4 GDN input block 207 -> 189-192, q4 attention
  block 268 -> 253-258, ud GDN input block 244 -> ~240, ud attention block 360 -> ~357 (no room there).
- **Loaded chain**: all dispatches start at once and the chain's k-steps run ~2.8x slower on full cores (73 us alone -> ~207).
  Then the order changes nothing (+-2 us) and only a shorter chain helps (what `kv-splitk` measured: -14..-17 us).
Probe: `LLAMA_QWEN35_CHAIN_FIRST` (branch only, default 0; bit 0 = the two 48-row projections before the input projection,
bit 1 = k and v before q; `ggml_build_forward_expand` calls in `src/models/qwen35.cpp`, node order only - same ops, same
kernels, sha must hold). Measured as group walls (mode 2) on this branch's build, control and probe interleaved.

### Result on q4, width 8 (2026-11-10; `opi-{ctl,ord}{1,2}-q4-d7-*`, this branch's build, control and probe interleaved)

| group (q4, width 8) | calls/rd | ctl #1 | ord #1 | ctl #2 | ord #2 | d us | d ms/rd | the law |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| GDN input block `in_proj, 48, 48` | 48 | 203.5 | 190.1 | 202.0 | 189.9 | **-12.8** | -0.61 | 189 |
| attention block `q, k, v` | 16 | 266.1 | 253.9 | 264.8 | 254.9 | **-11.0** | -0.18 | 253 |
| `L2 | L2 | 6144-row` (untouched) | 48 | 124.0 | 123.7 | 124.1 | 124.4 | 0.0 | 0.00 | |
| out 6144x5120 (untouched, single) | 64 | 138.3 | 136.8 | 137.4 | 137.0 | -1.0 | -0.06 | |
| gate+up pair (untouched) | 64 | 557.7 | 552.0 | 554.7 | 551.4 | -4.5 | -0.29 | |

**Late start confirmed.** The scheduler starts a group's dispatches in encode order: a small chain encoded after a big member
starts when the big member's queue has drained. Encoded first, both groups land on the law's number (190 vs 189, 254 vs 253) -
the law's two width-8 misses were this, and the law needs no chain term when the chains go first. Byte-identical: sha
`86213d038a29` on every run of both arms (10 runs: anchors, mode 1, mode 2), acceptance unchanged. The two
blocks return 0.79 ms of the q4 width-8 round (0.65%); the untouched big stream groups moved -4.5 us between arms, which is
the run-to-run drift of those groups (ctl #1 was the first run of the series), so the round-level t/s (31.36 / 31.84 control,
32.03 / 32.06 reordered) is consistent in sign and not the measurement - the group walls are.

Rule for the graph: **inside a group, encode the latency chains (small grids) before the throughput members.**

## 5b. Frozen forecast 3 - the same reorder at width 4 (frozen 2026-11-10 before the first run)

The Oct 26 width-4 profiles show the same two groups further above the law than at width 8: q4 GDN input block 162.6 us against
`in_proj` alone 134 (47.5 per round), q4 attention block 215.2 against 160 + ~24 of k/v work (16.2 per round); ud GDN input
block 178.1 / 206.3 / 172.5 against 146 / 177 / 141 alone (29 + 11 + 6 per round). If that excess is the same late start:

| width 4 | now | forecast with chains first | per round |
|---|--:|--:|--:|
| q4 GDN input block | 162.6 | 136-142 | -1.0..-1.3 ms |
| q4 attention block | 215.2 | 184-195 | -0.3..-0.5 ms |
| ud GDN input block (q4_K) | 178.1 | 149-155 | -0.7..-0.85 ms |
| q4 round (group walls 90.3 ms) | | | -1.3..-1.8 ms (1.4-2.0%) |
| ud round (group walls 104.1 ms) | | | -1.0..-1.6 ms (1.0-1.5%) |

What would make it less: width 4 is the byte-bound regime, and part of the excess may be the DRAM queue rather than the start
position; then the blocks move by less than half of the forecast.

### Result, forecast 2 on ud at width 8 (`opi-{ctl,ord}1-ud-d7-*`, one pair)

Forecast: GDN input block 244 -> ~240, attention block no room. Measured: GDN input blocks -4.9 (q4_K, 29 per round), -6.5
(q5_K, 12), -3.6 (iq4_xs, 6), -7.1 us (iq4_nl, 1) = -0.25 ms/round; the attention block's thirteen format variants (1-4 per
round each) between -22.9 and +11.6 us, net +0.01 ms. Anchors 29.51 / 29.49 t/s, sha `ce826d8a3cbd` on all four runs. As forecast.

### Result, forecast 3 (width 4; `opi-*-{q4,ud}-d3-*`, q4 two pairs, ud one pair)

| width 4 | control | chains first | forecast | verdict |
|---|--:|--:|--:|---|
| q4 GDN input block (48.5/rd) | 158.8 / 159.0 | 164.1 / 165.3 | 136-142 | **refuted** (+5.8 us) |
| q4 attention block (16.2/rd) | 209.9 / 209.7 | 209.9 / 211.6 | 184-195 | **refuted** (+1.0) |
| ud GDN input block q4_K (29.3/rd) | 173.0 | 142.9 | 149-155 | direction right, larger than forecast (-30.1) |
| ud GDN input block q5_K / iq4_xs (12.1 / 6.1) | 199.7 / 165.8 | 172.1 / 135.8 | - | -27.7 / -30.0 |
| ud attention block, eleven variants | | | - | -6..-17 us each, one +0.4 |
| q4 round | 33.57 / 33.54 t/s | 33.51 / 33.47 t/s | -1.4..-2.0% | **refuted** (-0.2% t/s, the blocks' +0.3 ms) |
| ud round, bits 0+1 (one pair) | 31.58 t/s, mode-2 round 104.9 ms | 32.01 t/s, 102.4 ms | -1.0..-1.5% | **held** (+1.4% t/s; blocks -1.6 ms/round) |
| ud round, bit 0 only (two pairs, `opi-b0*`) | 31.58 / 31.58 t/s, 105.3 / 104.3 ms | 31.94 / 31.72 t/s, 102.8 / 102.6 ms | - | +1.1 / +0.4% t/s; GDN blocks -28.6 / -29.1 / -29.7 us (q4_K / q5_K / iq4_xs) |

Shas `86213d038a29` (q4) and `ce826d8a3cbd` (ud) on every run. Reading:
- The late start is not a property of the group; it depends on the line and the width. Four cells, one reorder: q4 width 8
  -12.8 us, ud width 8 -5, q4 width 4 +5.8 (worse), ud width 4 -30. What separates the cells was not measured (the 48-row
  kernel differs by line: plain q4_0 vs q8_0, and by width: skinny tile vs the width-4 route) - no cause is claimed.
- **The graph-builder reorder is not a clean probe of order alone: it changes the partition after the block.** In mode 2 the
  groups with no matmul sum to +2.7..+3.1 ms per decode round on every pair (q4 width 4: 52.6 / 53.0 -> 55.7 / 56.0; ud width 4:
  59.7 -> 62.4). Most of it is a prefill-phase group `CONCAT | ADD | SIGMOID` (332 us, 7-9.5 calls per decode round = the 8K
  prompt's ubatches) that sat inside the `in_proj` group before and now stands alone; the rest is the small-op groups after the
  attention block (`RMS_NORM | RMS_NORM | SET_ROWS` 68 -> 87 us, `ROPE | ROPE` 12 -> 20 us, 18-19 per round). At width 8 on q4
  the run's group-wall sum still came out -0.7 ms/round (pairs -1.4 and -0.05); at width 4 it is +2.1 on q4. Mode 2 charges
  every extra group an encoder start/end, so these are upper readings of the side effect, not its wall.
- ~~The ud width-4 round contradicts its own blocks (blocks -1.6 ms/round, anchor -1.3% t/s).~~ WRONG, corrected the same day:
  the arms were read in the wrong order off a glob-ordered `grep` of the harness logs (this shell does not sort that glob).
  By tag, from the result JSONs: ud width 4 control 31.581 / 31.584 / 31.582 t/s, reordered 32.011 (bits 0+1) / 31.944 / 31.717
  (bit 0) - the round follows the blocks on all three pairs. Read an arm by its TAG and its `extra:` header line, never by
  its position in a multi-file grep.
- The anchors by cell (t/s, control -> reordered): q4 width 8 31.36 / 31.84 -> 32.03 / 32.06; ud width 8 29.51 -> 29.49;
  q4 width 4 33.57 / 33.54 -> 33.51 / 33.47; ud width 4 31.58 x3 -> 32.01 / 31.94 / 31.72. Every cell's sign is the sign of its
  blocks. Prefill: 129.9 / 130.0 / 129.8 -> 129.8 / 129.8 / 129.6 prompt t/s on ud (the `CONCAT` group standing alone), -0.1%.

**Status of the probe: branch only, default 0. `LLAMA_QWEN35_CHAIN_FIRST=1` (the GDN block only) is a candidate for the ud
line, byte-identical; not in the manifest - owner's call.** What it established: dispatches of a group start in encode order,
and at width 8 the law's two misses were that. By line, bit 0 alone:
- ud: width 4 -29 us per GDN input block = -1.4 ms of a ~98 ms round, +0.4..+1.4% t/s on three pairs; width 8 -0.25 ms/round,
  t/s level. Positive or level at both ends of the controller's widths {3,7}.
- q4: width 8 -12.8 us per block (-0.6 ms/round), width 4 +5.8 us (+0.3 ms/round, -0.2% t/s). Mixed: not for q4 as a plain
  switch (a width gate in the builder, n >= 6, would take the width-8 half).
Before adoption: interleaved pairs on the ud pick's controller config, the mint, and the replay gate (a speed change can fork
controller arms).

**Controller config, ud (2026-11-10 midday; owner: "Agreed"; `fuse-quick/cfud-nov10-*`, this branch's build at edc2330fa).** One
pick trace recorded under the control (365 picks, 1200 tokens, `LLAMA_SPEC_EV_TRACE`), then eight replays on the same tokens,
order ctl ord ord ctl ctl ord ord ctl:

| | t/s (four runs) | mean | sha | replay |
|---|---|--:|---|---|
| control | 31.269, 31.458, 31.568, 31.576 | 31.468 | `dd4dce15de3b` x4 (= the record) | 365 picks, 0 desync x4 |
| `LLAMA_QWEN35_CHAIN_FIRST=1` | 31.630, 31.498, 31.917, 31.811 | 31.714 | `dd4dce15de3b` x4 | 365 picks, 0 desync x4 |

+0.78% on identical tokens and picks, the reorder ahead in each of the four adjacent pairs (+1.15, +0.13, +1.11, +0.74%);
prompt eval 130.0-130.4 t/s in every run. Free-running canonical arms (`run-prod-pick.sh`, benchprompt, order ctl ord ord ctl):
f16 600 31.78 / 32.00 -> 32.33 / 32.21 (+1.2%, `86b6e9b02cf0` x4), Turbo4 600 30.27 / 30.17 -> 30.49 / 30.58 (+1.0%,
`abc0c5af7300` x4), Turbo4 300 32.56 / 32.55 -> 32.98 / 32.91 (+1.2%, `d180ae89f168` x4): every sha is the mint record's.
**In the ud manifest as a pick (BI class, `perf/pick.sh`); mint and replay gate: see the README's prod-pick block.** Bit 1 (k, v before q) is q4-width-8 only (-11 us x 16) and re-partitions the attention small ops: left out.
Why q4 at width 4 goes the other way was not measured.

## 6. Open

- Width 4 (byte-bound): rates for the mv kernels, then the same score.
- Per-kernel reachable efficiency by grid size (the correction the ladder asks for): the law's `work` for a generic-tile
  member should be its cost at the group's grid, not at X. Pairs are at -1.5..-3% as it stands.
- Non-matmul members (GDN kernel, FA) are charged `t - 5 us`; they are single-op groups at width 8, so this is untested.
- ~~The 16-row tile vs split-K question of section 4 (d).~~ Closed by the August record (section 4b); what is left for the
  5120-row single-op matmuls is split-K = a numerics decision (owner's).

## Log
- 2026-11-10: opened. Law + scores + under-fill table from existing profile pairs; forecast 1 frozen (b6dbdf97e), run the same
  day: 6 of 13 inside the band, all misses optimistic, null refuted, ceiling ~3.8-3.9% of the width-8 round on both lines.
  Forecast 2 (encode order, 1356f97ff): late start confirmed at width 8 (q4 -12.8 / -11.0 us on the law's numbers, ud -5 as
  forecast). Forecast 3 (width 4, 4619b0fa2): refuted on q4 (+5.8 us, -0.2% t/s), held on ud (blocks -29 us,
  +0.4..+1.4% t/s on three pairs, sha unchanged). A reading written in between (the ud round "did not follow") came from arm
  order in a glob-ordered grep; struck above. `LLAMA_QWEN35_CHAIN_FIRST=1` = byte-identical candidate for ud, owner's call.
