# The UD width-4 kernels, priced by ceiling probe (2026-09-29, owner: "sure, do the w4 UD")

Status: **open** - probe done (this section); the lever it points at (the stored header plane at width 4,
`GGML_MV_UD_HDR`) built the same night, A/B below. Branch `exp/ud-w4-ceiling`, worktree `llama.cpp-w4ud`, off prod
`f007f5dea`.

## Why

The kernel-economy state on 2026-09-29: the ud line's width-4 SoA kernels (`kernel_mul_mv_iq4_xs_soa_w4_v5`,
`kernel_mul_mv_{q4_K,q5_K}_soa_w4_v2`) were the one decode-matmul class left on the board with a priced gap and no
probe - 1.30-1.38x the plain-file byte floor in-graph (`w8-decomp-sep18.md`), carrying ~69 of the ~107 ms width-4
round (iq4_xs 24.9, q5_K 25.7, q4_K 18.5 ms serialized), the width the controller ({3,7}) sits at most of the time.
The q4_0 line's width-4 kernel closed the same question with a ceiling probe on 2026-09-09
(`agx-backend-access.md`: compute 2-5%, activations 0, the kernel is its weight stream). Same probe form here.

## Method

`perf/run-ud-w4-probe.sh` (TAG `udw4probe-0929`, prod `f007f5dea` + the probe kernels, binary 22:33), the ud pick env
(`pick_env ud`, incl. `GGML_MV_Y16_CVT=1` so the n=4 cases carry the pick's activation cast), `test-backend-ops perf -b
MTL0`, the three round shapes at n=4 and the width-1 reader at n=1, four arms interleaved x2:

- **base**: the pick kernel.
- **ld** (`GGML_MV_UD_W4_PROBE=ld`, `*_ldonly`): every loaded word folded into one register, no dequant, no FMA.
- **dq** (`*_dqonly`): dequant kept (the half scale x nibble / table product), the FMAs against the activations deleted.
- **wt** (`*_wtonly`): as ld with the activation loads deleted too - the weight stream alone.

Wrong results by design (the probe arms FAIL `test-backend-ops test` at n=4 - 3/3 - and pass at n=1, the pick kernel
passes all: the routing proof, with the `_ldonly`/`_dqonly`/`_wtonly` pipeline names in every arm's log). Same trick
as the q4_0 probe: the `PROBE` template parameter on the two impl bodies, kernels instantiated beside the pick's.
`perf/ud-w4-probe-table.py <TAG>` prints the table. Floors at 273 GB/s: "file" = the plain format's bytes (iq4_xs 136,
q4_K 144, q5_K 176 B per 256 weights; what every earlier x-floor figure used), "read" = the bytes the width-4 kernel
actually streams from the stored SoA row (the half-planar scale/min planes: 144 / 160 / 192 B).

## Result (us/run, median of 2; reps agree within 1-3%)

| type | m x k | base | ld | dq | wt | x file | x read | w1 reader | w1 x file |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| iq4_xs | 5120x17408 (ffn_down) | 232.5 | 224.5 | 222.6 | 222.4 | 1.34 | 1.27 | 204.9 | 1.18 |
| iq4_xs | 17408x5120 (ffn_gate/up) | 226.3 | 224.2 | 219.4 | 221.4 | 1.30 | 1.23 | 200.5 | 1.16 |
| iq4_xs | 5120x6144 (attn_output) | 81.1 | 71.7 | 73.9 | 73.5 | 1.32 | 1.25 | 70.3 | 1.15 |
| q4_K | 5120x17408 | 248.0 | 249.3 | 250.3 | 249.0 | 1.35 | 1.22 | 210.8 | 1.15 |
| q4_K | 17408x5120 | 239.8 | 237.4 | 239.2 | 237.8 | 1.31 | 1.18 | 205.8 | 1.12 |
| q4_K | 5120x6144 | 88.1 | 80.1 | 82.2 | 79.6 | 1.36 | 1.22 | 63.2 | 0.97 |
| q5_K | 5120x17408 | 299.8 | 297.7 | 300.9 | 296.4 | 1.34 | 1.22 | 283.8 | 1.26 |
| q5_K | 17408x5120 | 285.3 | 282.4 | 285.1 | 283.7 | 1.27 | 1.16 | 274.0 | 1.22 |
| q5_K | 5120x6144 | 104.4 | 101.6 | 102.0 | 102.4 | 1.32 | 1.21 | 101.6 | 1.28 |

(The 5120x6144 tensors are 17-20 MB and partly cache-resident across perf iterations - the q4_K w1 row under its own
floor says so - so read those rows as ranking, not as x floor. The census flags the same.)

## Reading

1. **On the FFN shapes the kernels are their weight stream.** Deleting the whole compute (ld) moves 0-4%; deleting
   the activation loads as well (wt) moves nothing more. Same verdict as q4_0 width 4. There is no instruction-economy
   lever left in these bodies at K=5120/17408: the dequant form, the table lookup, the min fold are all paid for.
2. **On the short-K attn_output shape compute is worth ~10%** (iq4_xs 81 -> 72, q4_K 88 -> 80): 12 pack-iterations
   per thread do not hide the dequant latency. Small share of the round (the [6144,5120]-class calls are ~3-4 ms of
   the 69), a per-shape item at most.
3. **The gap that is left is bytes, not work, and it has two parts.** Against the bytes the kernel reads the stream
   runs at 1.16-1.27x (the practical DRAM peak of 252 GB/s is 1.08x of the 273 floor - `agx-translator-recon`), while
   the width-1 reader on the same rows streams at 1.12-1.18x of the plain bytes (q5_K's w1 is the exception at
   1.22-1.28: its hbit plane, an open item of its own). So: (a) the half-planar layout costs +5.9% / +11.1% / +9.1%
   bytes over the plain format for iq4_xs / q4_K / q5_K - the largest single term; (b) the width-4 stream is ~5-8%
   less efficient than the width-1 stream on the same rows.
4. **The lever the probe names: read the exact header plane at width 4.** The stored `-SOA-V2` rows carry the plain
   block header after the packs (for the width-1 reader, the prefill tiles and `--reverse`). A width-4 kernel that
   decodes `half(float(d)*float(sc))` from it - the exact expression `kernel_repack_*_soah` used to WRITE the half
   plane - computes the same half scale and min, so the output is byte-identical by construction, and streams
   136/144/176 B per superblock instead of 144/160/192. Compute is free on the shapes that matter (point 1), so the
   price is the decode's latency on the short-K shapes. Ceiling if the stream scales with bytes: -5.6% / -10% / -8.3%
   per call on ~69 ms of the width-4 round = ~4-5 ms, ~4% of the round. Built the same night as `GGML_MV_UD_HDR=1`
   (iq4_xs `w4_v7` = SM 3, q4_K/q5_K `w4_v3` = SM 3; `=2` widths 3-5), A/B in the next section.
5. The remaining formats (q6_K/q3_K/iq4_nl/iq3_s, ~4% of the round, 1.9-2.2x on q3_K/iq3_s) were not probed; their
   width-4 body is the same kq impl with exact scales (`v1`), so point 4 does not apply to them.

