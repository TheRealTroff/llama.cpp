# DFlash2 terminal anchor pruning (2026-09-28)

Independent branch `exp/dflash-anchor-head-prune`, based on production
`a2d50249f6cda8f31d2d48093891e476c8918e17`. Default-off flag:
`DFLASH_ANCHOR_HEAD_PRUNE=1`. The production manifest is unchanged.

Status: **validated experimental candidate; no material end-to-end benefit
demonstrated**. Keep it parked and default-off. Removing the dead terminal columns
is numerically exact on the tested routes, but all four generation comparisons
are within 0.27% of baseline. This is not a recommendation to enable it.

## Implementation and supported shapes

After the last transformer residual add, compact the hidden state with a strided
three-dimensional view followed by CONT. It drops the first column of each
sequence block. All attention, dynamic attention/FFN convolutions and residuals
still see every input token, including anchors. Final RMS norm, the full vocabulary
projection, full-vocabulary TOP_K(16), unary gather, and selector hidden projection
then run on retained mask columns only.

The existing selector algorithm is unchanged. Its candidate, unary and hidden
strides use compact columns; anchor predecessor IDs still come from the original
token block. The packed nextn transport remains 5120 floats per original token,
including its zero anchor row and complete 16-by-16 score tables. No change was
made to the CPU selector, confidence calculation, sampling, or readback.

The final guard permits per-block widths 4 or 8 and one or two blocks. Two-block
batches must have equal sequence blocks with one unique sequence per block. It
also requires the DFlash2 selector, no DSpark Markov head, zero requested outputs,
no public embeddings, unmasked nextn extraction, and no backend samplers. Other
shapes, clipped widths, larger batches, DFlash and DSpark retain the old path.

`n_outputs == 0` is essential: the production DFlash2 caller requests no raw logits
and consumes nextn instead. Compact logits/embeddings must not reach the normal
`n_outputs` copy path. Graph reservation requires `n_outputs >= 1`, so reservations
keep full rows. Warmup output-bearing graphs also keep full rows. Input `n_tokens`
and the nextn lattice row count stay unchanged, preserving the existing allocation
and extraction contracts. No context allocator or public API was changed.

## Build and provenance

Worktree `/Users/troff/play/llama.cpp-dflash-anchor-head-prune`, own `build/`.
Release, Unix Makefiles, Metal ON, embedded Metal library ON, Metal NDEBUG OFF,
tests ON, MTMD OFF. Device: Apple M4 Pro, 48 GiB RAM.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_METAL_NDEBUG=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build -j 12 --target llama-server test-backend-ops
```

All raw logs, response JSON, retained terminal graph traces, source patches, build
logs and binary/source SHA256 fingerprints are under
`/Users/troff/play/kvquant-experiments/results/work-elimination-20260928/anchor-*`.
The initial four long-prompt trace pairs precede only the conservative guard
narrowing from arbitrary widths to 4/8 and at most two blocks. The eligible
single-block computations are unchanged. Final-source multislot checks and all
wall timings use `anchor-final-binary-source-sha256.txt`.

Every harness sources this branch's unchanged `perf/pick.sh`: Q4 uniform SoA V1
and UD SoA V2 target models, the five-layer DFlash2 drafter, shared target output
head, Turbo4 target KV, F16 drafter KV, sink64/window1024, fused and async injection.
Fixed-depth experiments set `PICK_SPEC_EV=0`. Exact environments are retained in
`anchor-manifest-env.txt`.

## Correctness and actual routes

Four single-sequence pairs use chat-rendered `benchprompt.txt` (8299 tokens),
24 generated tokens, fixed depths 3/7, `LLAMA_TRACE_DUMP`, and Metal log level 2.
The comparison reads every retained vocabulary logit, every top16 candidate ID,
every selector-hidden value, and every float of the full nextn lattice. It requires
bit identity, finite values, executed compact shapes, and at least one tested graph.
All four pairs report `1/1 retained-row bit-identity tests passed`. Token/text SHA256
and draft/accept counts match within each pair. Warmup output-bearing graphs also
match exactly on the fallback path. Trace timings are not performance evidence.

Final-source two-block checks use the 907-token chat prompt and 24 outputs per
slot. Both lines pass exact comparisons at widths 4 and 8. Standard server budget
8 caps two slots to depth3; the initial nominal-depth7 multislot logs therefore
also execute width4 and are redundant checks, not width8 evidence. Separate
`anchor-wide2-*` pairs set `LLAMA_SPEC_SLOT_BUDGET=16` and prove total terminal
columns 16 -> 14. Width4 pairs prove total columns 8 -> 6. Every sequence loses
its own anchor. Actual shape counts are printed in the comparison reports.

Two-block UD checks also exercise different sequence positions, a transition to a
single active sequence, and clipped shapes. Across the final-source checks,
widths 1/2/3/5/6 use the unchanged path and compare exactly. Width1 has no mask row,
so its dead candidate and hidden operations never execute; the comparator checks
its logits and lattice without claiming a missing selector operation was tested.
Per-slot text, returned token IDs, draft counts and acceptance counts match.
Multislot correctness does not establish multislot throughput.

One-block head shapes are `[K=5120,M=248320,N=4] -> N=3` and `N=8 -> N=7`.
The hidden selector projection is `[K=5120,M=256,N]`; its column count follows the
head. The output lattice remains `[5120,4]` or `[5120,8]`.

Actual head routes in the single-sequence logs:

- Q4 width4/3: `kernel_mul_mv_q4_0_soa_w4_r4kp_v3` /
  `kernel_mul_mv_q4_0_soa_w3_r4kp_v3`.
- Q4 width8/7: `kernel_mul_mm_skinny_q4_0_soa_f32_ne12=1_r2=1_r3=1_bsp=2`.
- UD width4/3: `kernel_mul_mv_ext_q6_K_f16_r1_4_nsg=2_nxpsg=8_nr0=2_ne12=1_r2=1_r3=1` /
  `kernel_mul_mv_ext_q6_K_f16_r1_3_nsg=2_nxpsg=8_nr0=2_ne12=1_r2=1_r3=1`.
- UD width8/7: `kernel_mul_mm_skinny_q6_K_f32_ne12=1_r2=1_r3=1_bsp=2_q6k=1`.

The target's Q4 head is stored Q4_0_SOA; its UD head is plain Q6_K. Compiled
stored-SoA Q6_K pipelines elsewhere in the UD target do not identify the head.
Both lines retain `kernel_top_k_stream_f32_i32_k16` plus
`kernel_top_k_stream_merge_f32_i32_k16`, over all 248320 vocabulary entries for
every retained mask row.

The same head weights are still read. Width7 uses the same eight-column skinny
tile as width8, so removing a logical column does not imply proportional weight
bandwidth, MMA, or wall-time savings. There is one additional compact-copy op.

## Uncaptured timing result

One sequence, context capacity 102400, actual chat prompt 907 tokens, 300 generated
tokens, fixed depths 3 and 7. Each cell is a separate fresh-process ABBA sequence;
two runs per arm. No activation callback, Metal capture, or per-op serialization
was enabled. The final strict summarizer requires all four groups, exact ABBA
order, exactly two runs per arm, 300 predicted tokens, positive required profile
counters, matching token hashes and matching draft/accept counts.

Primary metric is complete-response `predicted_ms`, excluding prefill. Table
values are milliseconds, with individual values in chronological order within
each arm. Negative change means less time. Baseline drift is A2/A1 minus one.

| Line / width | Baseline mean (A1, A2) | Candidate mean (B1, B2) | Change | Baseline drift |
|---|---:|---:|---:|---:|
| q4-w4 | 8706.882 (8710.803, 8702.962) | 8726.077 (8758.528, 8693.627) | +0.220% | -0.090% |
| q4-w8 | 9086.142 (9072.140, 9100.145) | 9062.032 (9071.205, 9052.859) | -0.265% | +0.309% |
| ud-w4 | 10715.899 (10717.768, 10714.031) | 10699.910 (10699.377, 10700.444) | -0.149% | -0.035% |
| ud-w8 | 13113.885 (13098.702, 13129.068) | 13106.004 (13102.779, 13109.230) | -0.060% | +0.232% |

All four runs in each group have identical returned tokens, text and draft/accept
counts. Counts (drafted/accepted) are Q4 width4 292/201, Q4 width8 508/224,
UD width4 315/194, UD width8 579/216. Full text and token SHA256 values and all
individual timings are in `anchor-timing-summary.json`; correctness SHA256 values
and exact tensor comparisons are in `anchor-correctness-summary.json`.

The last cumulative `spec-prof draft_call` mean is a diagnostic prefix of each
request, because the server prints every five seconds and does not force a final
print at request completion. It is not a full-request round measurement. Means
across the two arms:

| Line / width | Baseline draft_call ms | Candidate draft_call ms | Change |
|---|---:|---:|---:|
| q4-w4 | 10.011 | 9.883 | -1.28% |
| q4-w8 | 13.324 | 13.338 | +0.11% |
| ud-w4 | 12.642 | 12.237 | -3.20% |
| ud-w8 | 16.817 | 16.776 | -0.24% |

The width4 draft-call diagnostic improves, but the complete-generation result is
flat. Width8 uses the same padded skinny head tile and shows no consistent draft
improvement. The raw summary also retains `draft_call + dec_syn_tg` as a partial
round proxy; it inherits the prefix and counter-population limitations above.
No kernel profiling or wider timing sweep followed this marginal result.

## Limits and resumption

These are short, fixed-depth, greedy benchmarks under the current manifests.
The long 8299-token prompt was used for numerical traces, not uncaptured timing.
No adaptive-controller corpus, stochastic request, LoRA, alternate model export,
alternate routing overrides, large-batch speed result, or multislot wall-time
claim is established. Different shapes remain on the baseline path. The measured
bit identity is specific to the tested models and routes, not a universal claim
about arbitrary quantized column-count changes.

The branch is worth preserving as an independently reviewable work-elimination
building block, not enabling by itself from these measurements. To resume after
parking, add a linked worktree from `exp/dflash-anchor-head-prune`, build as above,
and rerun the strict real-shape gates after any manifest/model change. A useful
next experiment would isolate terminal graph time or combine this with a separately
validated transport/selector optimization, then repeat complete-request ABBA.
The branch contains no changes from the other work-elimination experiments.

## Reproduction

```sh
# Long-prompt single-sequence trace pair; repeat LINE=ud, DEPTH=7.
LINE=q4 ARM=0 DEPTH=3 NPRED=24 TRACE=1 LV=5 GGML_METAL_LOG_LEVEL=2 \
  TAG=anchor-check-q4-d3-0 perf/run-anchor-head.sh
LINE=q4 ARM=1 DEPTH=3 NPRED=24 TRACE=1 LV=5 GGML_METAL_LOG_LEVEL=2 \
  TAG=anchor-check-q4-d3-1 perf/run-anchor-head.sh
# compare-anchor-head.py requires numpy (the local .venv-convert has it).
/Users/troff/play/.venv-convert/bin/python perf/compare-anchor-head.py \
  "$OUT/anchor-check-q4-d3-0.trace" "$OUT/anchor-check-q4-d3-1.trace" 4 1
caffeinate -dimsu perf/run-anchor-multiseq.sh
caffeinate -dimsu perf/run-anchor-wideblocks.sh
caffeinate -dimsu perf/run-anchor-ab.sh
python3 perf/summarize-anchor-head.py
```

`OUT` in the comparison example is the results directory above. After a completed
process, `trim-anchor-trace.py` removes nonterminal raw graph dumps while retaining
all graph metadata and the full raw terminal graphs. Scripts are never edited
while running, and binaries are not relinked during measurements.
