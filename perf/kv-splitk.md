# Split-K q4_0 skinny tile for the attn_k/attn_v rows - checked against the group wall: PRICED 0.4-0.7 ms/round (0.4-0.6%), a lineage - NOT ADOPTED (owner 2026-10-25 night: "the knowledge was the prize"), parked

Owner: "Build the split-K k/v form and check it against the group wall. If for no other reason than to have something to
compare to." Branch `exp/kv-splitk`, worktree `llama.cpp-kvsplitk`, off prod `55ba04ef0` (the census-groups merge). The first
kernel priced with the concurrency-group profile (`census-groups.md`) instead of the serialized per-op number.

## The row

q4 line, width 8: `MUL_MAT q4_0 s0=[5120,1024] s1=[5120,8]` (attn_k, attn_v: 32 calls per round), kernel
`kernel_mul_mm_skinny_q4_0_f32` (32 rows x 8 cols, K-slice 64, 64 threads / 2 simdgroups, one slice of lookahead): 77.6 us alone,
2.9 MB -> 38 GB/s = 6.6x the byte floor. Its time is a dependency chain: the 48-row projection takes the same 73 us for 1/21 of the
bytes. In the graph it shares a concurrency group with `attn_q` (5120x12288, 220 us alone); the group wall is 268 us, so k+v add
47 us of their 155 us standalone - the tail of two chains that start behind q's threadgroups (`census-groups.md`). The deletion
probe (`gdn-proj-shadow.md`) measured 1.07 ms/round for the pair = 67 us per layer. Prize if the tail vanished: ~1 ms of the
~107 ms GPU round (0.9%).

## The form: `GGML_MM_SKINNY_KS=2|4|8` (`kernel_mul_mm_skinny_q4_0_f32_ks<KS>`)

Same tile, but the threadgroup holds KS pairs of simdgroups; pair ks walks only K-slice [ks*ne00/KS, (ks+1)*ne00/KS) with its own
A/B staging region (KS x 5 KB shmem), so the dispatch keeps KS times the loads in flight per threadgroup and each chain is 1/KS as
long. The partial tiles are summed in threadgroup memory in slice order - deterministic, but a different K summation order from
the unsplit tile: **not byte-identical** (q4_0 eval dumps differ at 1.6e-7 .. 1.1e-6 relative; the pre-existing failing set of the
q4_0 MUL_MAT eval suite under the pick env is identical with and without it, 87/119 both). Routed for plain q4_0 (not SoA / not the
deinterleaved side copy) with ne01 <= `GGML_MM_SKINNY_KS_NE01` (default 1024 - the k/v rows AND the 48-row GDN projections in the
q4 line) and ne00 % (64*KS) == 0. 64*KS threads per threadgroup (the dispatch now takes the pipeline's nsg; the other skinny
getters all set 2, so nothing else moves).

## Isolated (`test-backend-ops perf`, q4 pick env, 3 interleaved reps)

| shape | KS=0 | KS=2 | KS=4 | KS=8 |
|---|--:|--:|--:|--:|
| 5120x1024 n=8 | 68.7 / 68.0 / 70.4 us | 47.1 / 47.0 / 47.8 | **41.3 / 41.4 / 41.1 (-40%)** | 47.5 / 47.9 / 47.4 |
| 5120x48 n=8 | 64.5 / 64.4 | | | **23.5 / 23.5 (-64%)** |

The chain shortens as predicted (KS=4: four quarter-length chains per threadgroup); KS=8 gives it back on the 1024-row shape
(256 threads per threadgroup, 40 KB shmem: fewer threadgroups resident per core).

## In the graph: the group wall (`kvsplitk-oct25-{ks4,ctl,ks4b}`, q4 pinned width 8, Turbo4, 300 tokens)

Runs in order (all q4, pinned width 8, 300 tokens, `run-w8-decomp.sh`, this tree's binary): `cgroups-oct25` (the census-groups
control, 20:50), `kvsplitk-oct25-ks4` (INERT: the first route gate excluded the deinterleaved side copy the graph hands these rows -
rows under 16M are outside the SoA whitelist and run the `_di` tile in the server - so this is a second control; the mode-1 log
proves it: 77.4 us/call), `kvsplitk-oct25-ctl` (third control), then on the fixed route `ks4b` (anchor), `ks4c` (anchor + mode 1 +
mode 2), `ks2` (anchor + mode 2), `ks8p48` (KS=8 with `GGML_MM_SKINNY_KS_NE01=48`: the projections only).

### Per-op (mode 1, us/call): the serialized numbers move as isolated

| | control | KS=4 |
|---|--:|--:|
| `5120x1024 n=8` (attn_k/v) | 77.6 | **47.7** |
| `5120x48 n=8` (GDN projections) | 73.3 | **37.7** |
| serialized decode round (mode 1 `dec_syn_tg`) | 122.7-123.3 | **117.2** (-5.5..-6 ms = the two rows' per-call drop x their calls) |

### The group walls (mode 2, ms per round; W = the group's measured wall)

| group | ctl (20:50) | ctl (inert KS4) | ctl | **KS=4** | **KS=2** | **KS=8 proj only** |
|---|--:|--:|--:|--:|--:|--:|
| GDN input: in_proj + 2x `5120x48` | 9.21 | 9.17 | 9.15 | **8.82** | **8.56** | **8.45** |
| (its W per call, us) | 207.4 | 206.4 | 206.1 | 193.5 | 190.1 | 190.2 |
| attention: q + k + v | 3.97 | 4.01 | 4.03 | 4.02 | 3.91 | 3.85 |
| (W per call, us) | 267.9 | 271.1 | 272.4 | 264.6 | 260.9 | 263.8 |
| decode ffn gate+up (no changed op) | 36.22 | 35.74 | 35.81 | 36.31 | 35.30 | 34.78 |
| decode ffn down (no changed op) | 23.29 | 22.74 | 22.72 | 23.07 | 22.53 | 22.19 |
| prefill ffn gate+up (no changed op) | 322.0 | 324.1 | 323.5 | 323.6 | 318.9 | 317.5 |
| anchor round `dec_syn_tg` (unprofiled) | 106.9 | 107.5 | 108.1 | 106.9 / 107.0 | 104.9 | 105.3 |
| sha | `86213d038a29` | same | same | `f07b0f8c58e6` | `55d89be28ef2` | `86213d038a29` |

Reading it:

- **The controls set the floor per group:** the GDN input and attention groups reproduce to 0.06 ms/round across three control
  runs; the big stream groups wander 0.5 ms (decode) to 2 ms (prefill) between runs with no kernel change. The last two runs (ks2,
  ks8p48) sit in a faster machine state across EVERY group (prefill ffn -1.5%, decode ffn down -3..-5%) - the owner's "whole machine
  state" - so their anchors (104.9 / 105.3 vs 106.9-108.1) overstate the kernel; the per-group diff is what attributes.
- **Attributable, KS=4 (the run with no drift in the untouched groups):** the GDN input group -0.35..-0.4 ms/round (W 207 -> 193.5 us,
  -14 us per layer x 48), the attention group -0.0..-0.1 ms (W 268-272 -> 264.6: -3..-7 us per layer x 16). Total ~-0.4..-0.5 ms of
  the ~107 ms GPU round (0.4%), and the anchor shows exactly that: 106.9 / 107.0 against controls of 106.9-108.1.
- **KS=2 and KS=8-on-the-projections** take the GDN group to 190 us (-17 us per layer, ~-0.8 ms/round if none of it is drift; the
  neighbouring groups in those runs drifted -3..-5%, so read -0.5..-0.7) and attention to 261-264 (-0.1..-0.15 ms). KS=8 restricted to
  the projections keeps the control's text (`86213d038a29` over 300 tokens; the eval dumps still differ at 1e-7 - not byte-identical).
- **The k/v rows, the "exposed" ones, give back almost nothing:** cutting their standalone time 40% (78 -> 48 us) shortens the attention
  group by 3-7 us of the 45-50 us they add to q. So their exposure is not the tail of a late-starting chain, as `census-groups.md`
  guessed - it is contention: `attn_q` runs slower with k/v beside it (sharing threadgroup slots and the DRAM queue), and a faster k/v
  kernel still sits beside it. The deletion probe (1.07 ms) priced removing the ops entirely, which removes the contention too; no
  faster kernel for the row reaches that.
- **The projections, the "hidden" ones, are where the split pays:** -14..-17 us of the ~20 us they add to `in_proj` (bound hi was
  1.9 ms/round, deletion 0.5-1.3) - here the shorter chain does shrink the group, because with 73 us chains behind a 187 us neighbour
  the start position mattered, and 38 us chains (or 24 at KS=8) fit wherever they start.

### Verdict

Built, correct (same eval failure set as the pick, 1e-7-relative differences), and measured against the group wall: the whole form is
worth **~0.4-0.7 ms of the q4 width-8 round (0.4-0.6%)**, nearly all from the 48-row projections, ~0.1 ms from the k/v rows the form
was named for. It is a numerics lineage (slice-order sums; the k/v split changes the 300-token text, the projections-only split did
not). Not recommended for adoption at that price; the owner decides (`GGML_MM_SKINNY_KS=8 GGML_MM_SKINNY_KS_NE01=48` would be the
arm, gated by the canonical sha pair + replay gate on q4). What the exercise bought: the first kernel priced per group - the
per-op profile said -6 ms/round, the anchor said "-0..-2 ms depending on the machine's mood", the group walls said -0.4..-0.7 and which
group it came from; and the correction that the k/v exposure is contention, not chain length.

Owner: "No, the knowledge was the prize." PARKED: worktree removed, branch `exp/kv-splitk` kept. Scratch: `kvsplitk-iso.sh`,
`kvsplitk-eval.sh`, `kvsplitk-groups.sh` in the session scratchpad; results `kvquant-experiments/results/kvsplitk-oct25-*`.
