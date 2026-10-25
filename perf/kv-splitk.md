# Split-K q4_0 skinny tile for the attn_k/attn_v rows - checked against the group wall (2026-10-25 night)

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

(results below)
