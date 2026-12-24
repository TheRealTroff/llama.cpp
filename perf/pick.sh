#!/bin/bash
# perf/pick.sh - the two product lines' pick manifests. SOURCE this; never copy the arrays
# (2026-09-07, owner: "do the split" - the Q4 and UD lines carry different fidelity standards).
#
#   pick_env  <q4|ud> [f16]   -> PICK_ENV  (routing + numerics + cache flags of the line)
#   pick_args <q4|ud> [f16]   -> PICK_ARGS (model, context, cache types), PICK_SPEC (drafter, depth: PICK_DEPTH, or
#                                PICK_DEPTH_EV when the line picks the LLAMA_SPEC_EV controller), PICK_DEPTH_LINE, PICK_MODEL
#   pick_check <q4|ud>        -> refuses a NUM/KV-class flag in the process environment that is not in the
#                                line's manifest (PICK_ALLOW_EXTRA=1 downgrades to a warning for experiments)
#   pick_print <q4|ud>        -> the manifest with classes and records, for a harness header
#
# Fidelity classes (what a flag CAN change, not how fast it is):
#   BI      byte-identical vs the kernel/route it replaced: free on both lines
#   SPEC    speculation-side: never changes the greedy argmax chain; forks shas (new lineage per adoption)
#   NUM-PP  prefill numerics: priced by the KLD line (perf/run-quant-kld.sh, q8_0 + f16-cache reference)
#   NUM-TG  decode numerics (half products, tile accumulation order): priced by the agreement / same-top
#           harness on the model's own greedy text, or by a sha gate only - the KLD line does NOT see them
#           (it scores prefill-shaped logits)
#   NUM-PP/TG  changes both prefill and decode arithmetic; both fidelity questions apply
#   KV      cache quantization: prices both paths (turbo4-quality.md, ud-model.md step 16)
# Lines: q4 = uniform Q4_0 (willing to trade fidelity for speed, within a stated record), ud = unsloth
# UD-Q4_K_M (closer to the unquantized model: BI/SPEC only, plus what the owner has explicitly taken).
# Both lines run the Turbo4 cache by default (owner 2026-09-07: the context it buys is worth its cost,
# and that spend is already part of the UD budget).
#
# Entry: FLAG=VALUE|class|lines|status|record   (lines: q4, ud, both; status: pick | proposed | refused)

PICK_MANIFEST=(
  # --- routing and kernels, byte-identical ---
  "GGML_MV_NC=2|BI|both|pick|mv-nc-cliff-probe.md"
  "GGML_MM_SKINNY=6|BI|both|pick|skinny-soa.md"
  "GGML_MM_SKINNY_SOA=1|BI|both|pick|skinny-soa.md"
  "GGML_FA_VEC_MAX=3|BI|both|pick|turbo4-filled-100k.md (depth-3 sha rejoins canonical)"
  "GGML_FA_MM_NWG=8|BI|both|pick|flash-attn-mm-split.md"
  "GGML_GDN_FUSE_WB=1|BI|both|pick|gdn-writeback-fusion.md"
  "GGML_MV_REPACK=1|BI|both|pick|repack-inplace.md"
  "GGML_MV_SOA_PIN=1|BI|both|pick|shortk-head.md"
  "GGML_MV_SOA_W3=1|BI|both|pick|m4-width3-r4kp.md"
  "GGML_MV_SOA_W4=1|BI|both|pick|m4-width4-r4kp.md"
  "GGML_MV_SOA_WL_XL=1|BI|both|pick|shortk-head.md"
  "GGML_METAL_GET_MEMCPY=1|BI|both|pick|drafter-graph-count.md"
  "GGML_MM_N64=1|BI|both|pick|ud-model.md step 8"
  "GGML_MM_N64_KMAX=20000|BI|both|pick|ud-model.md step 8"
  "GGML_FA_QT=1|BI|both|pick|ud-model.md step 9"
  "GGML_MM_F16B=1|BI|both|pick|ud-model.md step 10 (byte-identical by construction)"
  "GGML_FA_GQA_F16=1|BI|both|pick|ud-model.md step 11"
  "GGML_FA_QR=8|BI|both|pick|fa-long-context.md"
  "GGML_FA_Q16=1|BI|both|pick|fa-long-context.md"
  "GGML_FA_Q16_OR=2|BI|both|pick|fa-prefill-200k.md (ADOPTED 2026-10-25, owner: 'let's adopt what we have right now'; the prefill 16-row Turbo4 FA tile with the O accumulator register-resident - qtl4w16o on ud (TR 9), qtnw16o on q4 (TR 7): -9..-11% per prefill FA call at 8K/24K/98K isolated, 200K FA call 550.6 -> 490.7 ms, 200K prefill ubatch -4.8..-6.8%, byte-identical (200K sha 74184525cc6a x3, 8K canonical shas hold both lines); with GGML_FA_Q32 below it serves the rows the 32-row tile does not take)"
  "GGML_FA_Q16_KVMIN=0|BI|both|pick|fa-prefill-200k.md (the 16-row route at every prefill length - the 32768 gate was set on the f16 scratch form, the O-resident form wins at 8K too; the 32-row tile below requires this route to be on)"
  "GGML_FA_Q32=1|BI|both|pick|fa-prefill-200k.md (ADOPTED 2026-10-25; the 32-row O-resident prefill tile qt32wo (ud) / qtn32o (q4): nsg 8, each dequantized K/V tile feeds four query tiles, ms per row in the score slot's tail (the layout is the whole 32 KB), prescreen 48 B spill and wins anyway - per call -7% ud / -4% q4 at 98K and at 8K vs the 16-row OR form, 200K FA call 490.7 -> 464.3 ms, 200K prefill ubatch -5.3% on top = -10.2% vs the Oct pick (98.6 -> 88.0 s), 8K prompt eval -1.8%; bitwise identical 47/47 seeded dumps per class, replay gate PASS both lines (faq32rg-oct25, 0 desync); the first 8K sha move was a controller fork)"
  "GGML_FA_Q32_KVMIN=0|BI|both|pick|fa-prefill-200k.md (the 32-row tile at every prefill length; prefill-sized batches (>= 32 rows, gqah 1) only - decode never routes to it)"
  "GGML_GDN_NR=4|BI|both|pick|gdn-prefill-scan.md"
  "LLAMA_GDN_REPLAY=1|BI|both|pick|gdn-replay-rollback.md (sha-identical, activation-traced)"
  "DFLASH_FUSED_INJECT=1|BI|both|pick|drafter-graph-count.md"
  "DFLASH_ASYNC_INJECT=1|BI|both|pick|drafter-graph-count.md"
  "GGML_MM_SKINNY_BSPLIT=2|BI|both|pick|spec-verify-narrow.md section 8 (-5% per width-8 round on q4, byte-identical; inert at width 4-5; in both picks since 2026-09-07 - but INERT on ud until 2026-09-18: the generic skinny tile ignored the constant; ported on exp/skinny-gen-bsplit = ud width-8 round -2.9%, sha canonical, w8-decomp-sep18.md)"
  "GGML_MM_SKINNY_Q5K=1|BI|ud|pick|w8-decomp-sep18.md levers 3+4 (the stored q5_K width-6..8 tile's plane folded into the in-place nibble integer: -2% per call, byte-identical; with KQ2 below: ud fixed-width-8 round -3.3%, GPU wait -2.7%, sha canonical, interleaved x2 2026-09-18; inert at width 4; branch exp/iq4xs-lut; owner decides)"
  "GGML_MM_SKINNY_KQ2=1|BI|ud|pick|w8-decomp-sep18.md levers 3+4 (the stored q4_K/q5_K width-6..8 tiles decode the superblock header once for the two tiles of a K-step: -6..-8% per call on both formats, byte-identical; see Q5K above for the e2e; owner decides)"
  "GGML_MM_SKINNY_IQ4XS_HDR=1|BI|ud|pick|skinny-iq4xs-hdr.md (PICKED 2026-09-30 night, owner: 'Go for it'; MINTED prodpick-sep30-iq4hdr-ud: every fixed-depth sha on record, the Turbo4 600 controller arm read both members of its known pair, replay-gated 76f53a4878b4 x4 / 425 picks / 0 desync) (built the same night, owner: 'Cheap is good?': the header-once pair reader for the stored iq4_xs skinny tile - the K-quant lever 4 that never reached iq4_xs; -6..-8% per call at widths 6-8, byte-identical (12/12 dump files, 8K depth-7 sha canonical, 200K sha x4); ud 200K pinned width-8 round 271.7 -> 269.4 ms (-1.0%, +0.9% t/s), the iq4_xs bucket 46.5 -> 44.1 ms, everything else flat; inert below width 6 and on the q4 line; owner decides)"
  "GGML_MM_SKINNY_Q6K=1|BI|ud|pick|w8-decomp-sep18.md the q6_K head (the native q6_K lm_head tile at widths 6-8 reads tile pairs with packed wide loads: -10.7% per head call, ud fixed-width-8 round -0.8%, sha canonical, interleaved x2 2026-09-18; inert at width 4; branch exp/q6k-head; owner decides)"
  "GGML_MM_SKINNY_HALFB=1|BI|ud|pick|kernel-perf-model.md (2026-11-01: the generic skinny tile (widths 6-8, stored ud formats) reads its activations from src1's f16 TWIN when the producer wrote one (GGML_FUSE_SMALL bit 1, i.e. mask 63; no cast, no barrier) - the eight f32->half rounds per lane per k-step leave the FP32 pipe the MMA holds, B bytes halve; -3.6..-5.1% per call at the ceiling on q3_K/q4_K/q5_K/iq4_xs/q6_K, 12/12 dumps byte-identical, sha canonical in-graph; =2 = a cast + concurrency reset per op: -4.4% t/s on the width-8 round (the reset breaks the concurrency groups) - do not pick; inert under mask 60. With the hazard tracker's interval fix (abutting allocations are not a hazard; code default since 2026-11-01) mask 63 costs nothing and 63 + HALFB=1 = +3.3% t/s on the width-8 ud round (29.12 vs 28.18, sha canonical x9); adoption = the owner's mask-63 (drafter trace) question)"
  "GGML_TOPK_STREAM=1|BI|both|pick|topk-stream.md (PICKED 2026-09-19, owner: "I would pick it"; MINTED 2026-09-23 prodpick-sep19-topk-{q4,ud}, shas canonical, the q4 Turbo4 600 fork = controller, replay-gated BI; the drafter selector's TOP_K [248320, width] -> 16 as a strip scan + one merge in place of the bitonic block sort + 8-dispatch ladder: 837 -> 67 us at width 4, 1631 -> 116 at width 8; e2e draft_call -0.8 / -1.5 ms, ud +0.6 / +0.9%, q4 +1.0 / +1.9% at depth 3 / 7, shas canonical, ABAB x2 2026-09-19; the 2026-08-28 hold released by the owner; adoption = owner)"
  "GGML_MV_Y16_CVT=1|BI|both|pick|agx-backend-access.md (contiguous cast for the decode f32->f16 activation copy; +2.7% q4 / +2.3% ud e2e ABAB x2, shas identical; owner 2026-09-09: 'bring it in')"
  "GGML_SSM_CONV_WB=1|BI|both|pick|agx-backend-access.md (conv-state carry fused into the decode ssm_conv kernel; +0.2..0.7% alone, stacked with the cast +3.3/+3.1% q4, +2.8/+2.0% ud e2e ABAB x2, shas identical; owner 2026-09-09: 'bring it in')"
  "GGML_FUSE_SMALL=63|BI|ud|pick|kernel-perf-model.md half-B (2026-11-01, owner: 'I agree with your recommendation'): mask 63 = 60 + the f16 twins (bit 1) + the swiglu twin (bit 2) on the ud line, the carrier of GGML_MM_SKINNY_HALFB=1; free once the hazard tracker's interval test stopped counting abutting allocations as hazards (was -4.5% at width 8); the q4 line stays at 60 (lever inert there; the Sep drafter-trace divergence was seen on the q4 Turbo4 600 arm). Mask 60 history: small-op-fusion.md (gated norm, add+norm, GDN gate chain, conv+carry+silu [8 carry copies since 2026-09-18: the q4 depth-7 pick had silently lost this bit, spec-verify-narrow.md section 11] - no f16 twins; ud +1.6/+1.8% (600/300), q4 +2.1/+2.0% e2e ABAB x2 on the final binary, shas canonical, acceptance identical; the twins (bits 1/2 -> mask 63) stay off: a drafter-side trace divergence under twins + add+norm, open - see the note; owner 2026-09-11: 'bring it into prod')"
  "GGML_FUSE_SMALL=60|BI|q4|pick|small-op-fusion.md (gated norm, add+norm, GDN gate chain, conv+carry+silu [8 carry copies since 2026-09-18: the q4 depth-7 pick had silently lost this bit, spec-verify-narrow.md section 11] - no f16 twins; ud +1.6/+1.8% (600/300), q4 +2.1/+2.0% e2e ABAB x2 on the final binary, shas canonical, acceptance identical; the twins (bits 1/2 -> mask 63) stay off: a drafter-side trace divergence under twins + add+norm, open - see the note; owner 2026-09-11: 'bring it into prod')"
  "LLAMA_QWEN35_PRUNE_EMPTY_TAIL=1|BI|both|pick|work-elimination-final-row-prune.md (owner 2026-09-29: 'take the tail-prune'; zero-output prefill batches stop after the last layer's attention + cache writes - the o-proj, FFN, final norm and the empty head of 8295 of 8299 prompt rows never had a consumer; 17 of 4262 nodes; -0.96% fresh 8K prefill on both lines, 18/18 fixed-depth request comparisons byte-identical, merged c7f560114; gate = the mint's no-spec arms + multi-slot + vision arms)"
  "LLAMA_QWEN35_CHAIN_FIRST=1|BI|ud|pick|op-interaction.md section 5 (owner 2026-11-10: 'Agreed' to taking it to adoption on ud; the graph builder expands the two 48-row GDN projections (beta, alpha) before the input projection, so the group's short chains are encoded - and start - first instead of after the big member; same nodes, same kernels, same bytes: every sha unchanged in every run. ud at the controller config, one recorded pick trace replayed on the same tokens, interleaved x4: 31.47 -> 31.71 t/s (+0.8%, the reorder ahead in 4 of 4 pairs, sha dd4dce15de3b x9, 365 picks, 0 desync); free-running benchprompt arms +1.0..+1.2% (f16 600, Turbo4 600 and 300, two pairs each, canonical shas); pinned width 4 GDN input block -29 us per layer, width 8 -5 us. NOT on q4: its width-4 block is +5.8 us slower with the same order (-0.2% t/s; cause not measured), width 8 -12.8 us. Bit 1 (k, v before q) stays off: q4-width-8 only, and it re-partitions the attention small ops)"
  "LLAMA_KV_HEAD_MAJOR=1|BI|both|pick|kv-layout.md (owner 2026-09-29: 'Adopt away'; head-major K/V cache: each head's cells contiguous per stream; f16 96K decode +2.6% / prefill -1.3%, Turbo4 +0.3% / -0.9%, byte-identical (fixed-depth 8K shas, 96K sha 318524e3ecaa x8, multi-slot split + long PASS); uniform stream sizes only - the --ctx-seq-sizes classes arm falls back to cell-major with a warning; PROPOSED 2026-09-29, owner decides)"
  # --- UD SoA routes for the K-quant formats, byte-identical vs the block kernels; the stored file
  #     scored identical to the plain file on every KLD statistic under this env (ud-model.md step 15)
  "GGML_MV_SOA_IQ4XS=5|BI|ud|pick|ud-model.md step 6/13"
  "GGML_MV_SOA_KQ=2|BI|ud|pick|ud-model.md step 6/13"
  # --- decode numerics: half products in the width-4/5 scalar kernels. Same sha as the f32-product arms
  #     on the pick texts. UD line PRICED 2026-09-17 (w6-verify-cliff.md last section): width 4 = the decode-path
  #     base (+0.0003 mean KLD vs bf16), width 5 = 5e-6 / 99.943% same-top pairwise vs it at -b 5. q4 line PRICED
  #     2026-09-17 (q4-decode-kld.md): f32-product w4 vs the half-product base 5e-6 / 99.971%, w5 8e-6 / 99.976%,
  #     +0.00009 mean KLD vs bf16 - the KLD line (prefill-shaped) never saw them; the pairwise decode bases do
  "GGML_MV_SOA_W4_R4KP=3|NUM-TG|both|pick|m4-width4-r4kp.md v3 (half product; ud: the decode base, priced vs bf16; q4: 5e-6 / 99.971% vs its f32 form, +0.00009 vs bf16, q4-decode-kld.md)"
  "GGML_MV_SOA_W5=4|NUM-TG|both|pick|m4-width5-crossover.md w5r4h (ud: 5e-6 / 99.943% pairwise vs the width-4 base 2026-09-17; q4: 8e-6 / 99.976% vs the width-4 base, f32 form 1.3e-5, q4-decode-kld.md)"
  "GGML_MV_SOA_W5_HALF=1|NUM-TG|both|pick|m4-width5-crossover.md w5r4h (ud: 5e-6 / 99.943% pairwise vs the width-4 base 2026-09-17; q4: 8e-6 / 99.976% vs the width-4 base, f32 form 1.3e-5, q4-decode-kld.md)"
  # --- prefill numerics ---
  "GGML_MM_ACC_HALF=1|NUM-PP|q4|pick|kldacch-aug28: mean KLD 0.054->0.060 (+11.8%), same-top -0.86 pt; ON UD -2.51 pt (ud-model.md step 4) - q4 only"
  # --- speculation side ---
  "LLAMA_DRAFT_WINDOW=8192|SPEC|both|pick|dspine.md (ADOPTED 2026-11-12 with the DSpine drafter, owner: '1-3 but hold the mints for now'; MINTED 2026-11-12 evening, prodpick-nov12-dspine-ks8; DSpine's trained window: 4.44 vs 4.19 committed per round at pinned depth 7 against 1024 on the session replay; the feature ring is 845 MB per slot at 8192 against 111 MB, a slot save's sidecars 1.27 GB; was 1024 with DFlash2, draft-sink-window.md)"
  "LLAMA_DRAFT_EVICT_FIRST=1|SPEC|both|pick|dspine.md (ADOPTED 2026-11-12, same owner line; MINTED 2026-11-12 evening, prodpick-nov12-dspine-ks8; the windowed drafter cache evicts before it injects, so it is never rebuilt per request: 0.52 s per request at window 8192, 0.065 s at 1024; +2.8% on the ud session replay under the controller; slot save/restore == in-process reuse on both lines)"
  "LLAMA_SPEC_EV=1|SPEC|both|pick|spec-verify-narrow.md section 10 (owner 2026-09-17: 'time we flipped the switch'): the expected-value verify-depth controller, hybrid block rule, verify widths {3,7} only (the width-4..6 picks returned nothing on free-form and the width-1..2 picks lose; run-specev-tax.sh); q4 corpus +10.7% (math +25%, JSON +35%, free-form -7..+3%), the decode-kernel union priced pairwise at every width (q4 widths 6-8 = 9e-6 / 99.976%, q4-decode-kld.md); block cap PICK_DEPTH_EV=7; a SPEC lineage: free-form shas fork at the width crossings"
  "LLAMA_SPEC_EV_WIDTHS=3,7|SPEC|both|pick|spec-verify-narrow.md section 10 (the tax diagnosis: hybrid +7.9% -> widths {3,7} +10.7% on the q4 corpus)"
  # PICKED ON UD 2026-09-25 (owner: "I want all three"), the two `both` lines above; PICK_DEPTH_EV=7 now applies to the ud arms
  # by construction (pick_args); MINTED 2026-09-29 as prodpick-sep29-headmajor-ud (f16 shas = the fixed-depth-3 shas, Turbo4 600 = the controller arm abc0c5af7300, replay-gated 0 desync). The ud record before the pick: spec-verify-narrow.md section 10: on the UD line the controller is a wash (widths {3,7}: corpus +1.1%, JSON +13%, math +5%, free-form -3..-7%; hybrid -2..-4%) because the UD width-8 round is 1.72x its width-4 round (178 vs 103 ms; q4 1.42x) - the lever on ud is the width-6..8 verify path, not the controller; owner decides (with LLAMA_SPEC_EV_WIDTHS=3,7); RE-PRICED 2026-09-25 (section 12, after the Sep 18 deep-round levers + the chat lineage): ud corpus +5.7% clean (math +6.5, JSON +23.7, free-form -2..-3%), Turbo4 benchprompt +3% at 300 / a wash at 600, f16 +2..3% over fixed 3 at both lengths, the ud deep round 1.5x the width-4 round; owner decides
  # --- Turbo4 cache line (KV) + its byte-identical FA forms ---
  "TURBO_AUTO_ASYMMETRIC=0|KV|both|pick|turbo4-fa-gqa-reuse.md (symmetric pick)"
  "GGML_FA_GQA_HEADS=4,6|BI|both|pick|turbo4-fa-gqa-reuse.md (Turbo4 GQA tile; hash moved at widths 3-4 = a lineage, not a numerics call)"
  "GGML_FA_GQA4_NWG=6|BI|both|pick|turbo4-fa-gqa-reuse.md"
  "GGML_FA_GQA_W3_NWG=13|BI|both|pick|turbo4-fa-gqa-reuse.md"
  "GGML_FA_TR=9|BI|ud|pick|ud-model.md step 16 D (UD waits for decode-fidelity data; owner 2026-09-08)"
  "GGML_FA_Q24=1|BI|both|pick|fa-decode-tile24.md (the 24-row Turbo4 decode FA tile: the GQA6 route's 6 heads x 4 tokens in one threadgroup, each dequantized K/V tile feeds three query tiles, O register-resident; at the pick's split width (TURBO_NWG=20, the default it inherits) it is BYTE-IDENTICAL end to end - canonical sha reproduced - at -18% per decode FA call at 96K, -17% at 24K, -13% at 8K; 2026-09-16)"
  "GGML_FA_Q24_QR=0|BI|both|pick|fa-decode-tile24.md (no register head on the 24-row tile: three query tiles per dim tile make qr 8 a 144 B spill and slower)"
  "GGML_FA_Q24_ROWS=12|BI|both|pick|fa-decode-tile24.md widths section (owner 2026-09-16: 'bring this to prod', for adaptive speculation) (the tile at every GQA6 width, per-width plan: width 3 = one 24-row tile -17.5% per call at 96K / -14% at 8K, width 5 = two 16-row O-resident tiles -18% / -15%, width 6 = 24 + 16 -9% / -11%; bitwise identical to the pick's routes in both classes, depth-2/4/5 e2e shas equal; inert at the pick's width 4; 2026-09-16)"
  # value 8 until 2026-11-12, superseded by the =16 entry below (widths 7-8 route unchanged): GGML_FA_GQA_WMAX=8|BI|both|pick|fa-w8-gqa-tile.md (PICKED 2026-09-30 evening, owner: 'I will adopt it'; MINTED prodpick-sep30-faw8-{q4,ud}: every fixed-depth sha on record, the Turbo4 300 controller arms moved to known texts and replay-gated 0 desync both lines, replaygate-0930-faw8) (the GQA tile at verify widths 7-8 - the plain batched kernel's six KV passes per KV head become two 24-row tiles, in each line's own class (qtl4w24 / qtnw24); per call at 200K -21% ud / -15% q4, at 8K -17% / -11%; e2e ud 200K pinned width 8: round 301.4 -> 271.7 ms (-9.9%), +10.9% t/s, sha 3051842f2cc4 x4 identical, FA bucket 151.8 -> 121.3 ms, everything else flat; 8K depth-7 shas canonical on BOTH lines (ud ce826d8a3cbd, q4 86213d038a29); inert below width 7 and on f16 caches (the drafter's route untouched); the controller's width-8 rounds at long context are the beneficiary; owner decides)"
  "GGML_FA_GQA_WMAX=16|BI|both|pick|fa-w16-gqa.md + fa-w8-gqa-tile.md (PICKED 2026-11-12, owner: 'Raise the cap btw, I don't see a downside to it'; MINTED 2026-11-12 evening, prodpick-nov12-dspine-ks8; was 8 since 2026-09-30, record in the comment above; the GQA tile at verify widths 7-16; new at widths 9-16 - 96 rows = four 24-row tiles = 4 KV passes per KV head against the plain route's 12; per call at width 16 -14% q4 / -19.5% ud at 200K, -11% / -16% at 8K; ud 200K pinned width 16: round -52 ms (-8.7%), same sha; bitwise identical 4915/4915 seeded dumps per line; at widths <= 8 the route is the =8 pick's; prefill ubatches of 9-16 tokens (prompt tails, multi-slot splits) take the tile too, same bytes)"
  "GGML_FA_TURBO_NWG=20|BI|both|pick|longctx-inventory-sep15.md (split-K width for every Turbo4 batched FA route: -21% per decode FA call at 96K, verify round -6.8% at 96K / -0.8% at 8K; the reduce sums the partials with simd_sum so the Turbo4 shas move = a lineage, kernel numerics unchanged; f16 routes and prefill untouched; 2026-09-15; owner 2026-09-16: 'I'll take the flag' - in the pick, mint prodpick-sep16-nwg20)"
  "GGML_FA_TR=7|NUM-PP/TG|q4|pick|q4-fa-folded-pick.md (owner 2026-09-08: take the faster folded form for q4_0; accuracy mixed, new output lineage)"
  # --- the multi-stream GQA width rule (per-slot-ctx.md, 2026-09-24): a multi-slot round under the slot budget verifies the
  #     long stream at width 1-2, where the old route [the VEC kernel, mislabelled '8-row tile at gqah=1' until the evening] streams each KV head once per query head; these two
  #     flags route multi-stream FA calls over 8K cells at widths 1-2 onto the GQA tiles (gqah=6). One-slot calls keep the
  #     width >= 3 rule (every one-slot sha holds by construction); multi-slot width-1/2 text over 8K cells MOVES: pairwise
  #     0.0022 / 98.9% same-top vs the old route, but the f64 node reference (1.9e-4 vs 3.4e-4) and the exact-f16-cache KLD
  #     (0.0090 vs 0.0107) both put the new route CLOSER to the truth. q4: PICKED 2026-09-24 (owner: "I'll go with your
  #     recommendations"); ud: PRICED the same afternoon (its TR=9 tile: the same class, indistinguishable paired) and taken by the owner
  "GGML_FA_GQA_WMIN_MS=1|NUM-TG|q4|pick|per-slot-ctx.md (96K coordinator + 3 executors: mix round 225 -> 146 ms, coordinator 7.5 -> 11.5 t/s, executors 7.8 -> 12.1 per stream; 5 slots at width 1 +35%; executors alone and solo byte-identical; gate = run-multislot-gate.sh LONG=1, REF_LONG_Q4 = the flags row)"
  "GGML_FA_GQA_WMIN_KVMIN=8192|NUM-TG|q4|pick|per-slot-ctx.md (the rule applies over 8K cells only: keeps the short-extent multi-slot arm on its references; 0 would take +0.7% at 512 cells and move them)"
  "GGML_FA_GQA_WMIN_MS=1|NUM-TG|ud|pick|per-slot-ctx.md (ud PRICED 2026-09-24 afternoon, owner: 'Take them on ud': pairwise 0.00238 / 98.77% vs the old route = the q4 class; vs the f16 cache old 0.0105 -> new 0.0091 by the perplexity tool, paired over the same 12,276 positions -0.0001 +/- 0.0006 = indistinguishable, the body favours the tile by 12%, same-top slip = 81 vs 59 discordant tie-margin flips at p ~ 0.06; 32K mix +5% coordinator / +11% executors)"
  "GGML_FA_GQA_WMIN_KVMIN=8192|NUM-TG|ud|pick|per-slot-ctx.md (with GGML_FA_GQA_WMIN_MS=1; owner 2026-09-24)"
  #   GGML_FA_GQA_WMIN=1 (2026-09-24 evening, owner: "Just go for it", then "I don't see the point in reserving it for turbo4"):
  #     the GQA tile from width 1 on EVERY cache, stream count and extent. The one-stream width-1/2 route it replaces is the
  #     VEC kernel (GGML_FA_VEC_MAX=3 sends ne01 < 3 there) - NOT the 8-row tile at gqah=1 as the comment above and the note's
  #     morning sections say: no fa-route line = the vec getter; the 8-row tile at gqah=1 is byte-identical to the GQA tile at
  #     widths 2 and 4 (per-slot-ctx.md "Resolution"). Per call, one stream, Turbo4: 8K w1 287 -> 74 us, w2 537 -> 125;
  #     100K w1 3752 -> 800, w2 6972 -> 1335 (both lines within 10%); the tile is the closer kernel to exact (2.0e-4 vs
  #     3.7e-4 relRMS per layer: the vec kernel dequantizes through a half table). f16 timed the same evening (the note).
  "GGML_FA_GQA_WMIN=1|NUM-TG|both|pick|per-slot-ctx.md Resolution (one-stream widths 1-2 leave the vec kernel for the GQA tile: per call 0.19-0.28x on Turbo4 at 8K/100K, the closer kernel to exact; the width-2 class was priced in the morning (pairwise 0.0022 / 98.9% vs the vec route, closer to the f16 cache), width 1 and f16 priced in the evening; one-slot no-spec and depth-1 shas move = a lineage on those arms)"
  # --- refused / declined, listed so pick_check knows them ---
  "GGML_MM_SKINNY_GEN=6|NUM-TG|ud|pick|w6-verify-cliff.md (the generic skinny MMA tile over the stored SoA rows at verify widths 6-8: round -24% at 8K, -15% at 96K; FIXED 2026-09-16 night - the pipeline had left the stored q4_K reader's exact-scale constant unset (upstream's half-quotient form, 5e-4 pairwise); with it set the tile is the pick's own decode class: 2.5e-5 mean / 99.910% same-top vs the width-4 base = the reader's 99.914; not byte-identical (the half A tile); paired bf16 a wash; owner 2026-09-16 night: 'Pick it' - the depth-5 text = the depth-3 canonical sha 9128633c6cfa)"
  "GGML_MM_SKINNY_KS=8|NUM-TG|both|pick|splitk-single-op.md (PICKED 2026-11-12, owner: 'All looks good I think. Merge and mint' - MINTED the same evening, prodpick-nov12-dspine-ks8; merged with the DSpine mint as decided on 2026-11-11 ('combine it with something that already changes the lineage'); split-K, mode 2, for the 5120-row matmuls that run alone in their group at widths 6-8 (ffn_down, the out projections; K >= 6144, slices on the grid, partials to a scratch behind dst, summed in slice order); a K summation-order change: pinned width-8 round -4.2% q4 / -3.0% ud, pairwise decode KLD at -b 8 7e-6 / 99.984% (q4), 1.3e-5 / 99.967% (ud), paired against bf16 +1.8e-5 +- 2.1e-5 / +6.1e-5 +- 7.5e-5 = indistinguishable; unset = the old pipelines byte for byte (1676/1676 seeded dumps per line, re-proved on the merged build); widths <= 5 and 9-16 untouched)"
  # PICKED on ud 2026-11-13 (proposed 2026-11-12 night; owner: "Then I'm very happy to merge all of it"), merged e593992f7, NOT MINTED: the ud line at
  # 9..16 columns (a draft depth past 7, a multi-slot verify past the slot budget of 8, a prefill tail of 9..16 tokens).
  "GGML_MM_SKINNY_GEN_N16=1|BI|ud|pick|ud-skinny-n16.md (PICKED 2026-11-13, not minted; the 16-column generic skinny tile for the stored ud formats and the block formats the ud file keeps: bitwise identical to the 64x32 mul_mm tile it replaces on 1852/1852 seeded MUL_MAT dumps, flag off = prod on 1676/1676; per call 0.62-0.70; pinned width 16 at 8K 348.6 -> 216 ms per round (-38%), width 12 344 -> 205, width 9 340 -> 200, text ce826d8a3cbd on every arm; three slots at 12 and 15 columns the same text per slot)"
  "GGML_MM_SKINNY_N16=1|BI|ud|pick|ud-skinny-n16.md (PICKED 2026-11-13, not minted; the q4_0 SoA 16-column tile; on the ud line it serves only the drafter's rows - no Q4_0_SOA row in the ud target's profile - and is bitwise identical under the ud env, 28/28 seeded dumps at 9..16 columns; it was on in BOTH arms of every measurement of the entry above; parallel-streams.md 2026-09-04, dspine.md. On the q4 line it moves the TARGET's 9..16-column numerics off the acch mul_mm tile: not proposed there)"
  # PICKED on ud 2026-11-13 (the same owner line), NOT MINTED: the wide slot budget from three generating slots on (needs the two tile entries above).
  # Back to budget 8 for an A/B: LLAMA_SPEC_SLOT_BUDGET_WIDE=8 after the pick env.
  "LLAMA_SPEC_SLOT_BUDGET_WIDE=16|SPEC|ud|pick|ud-skinny-n16.md 'The slot budget, re-priced' (PICKED 2026-11-13, not minted; aggregate t/s while every stream generates, ud Turbo4 cold prompts: 3 slots 38.3 -> 43.0, 4 slots 50.0 -> 57.9, 5 slots 50.7 -> 59.1, 6-8 slots +5..+13%; the worst-predicted stream runs ~10% slower; two slots and one slot unchanged)"
  "LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3|SPEC|ud|pick|ud-skinny-n16.md (PICKED 2026-11-13, not minted; the slot count from which the wide budget applies; server default 4)"
  "GGML_FA_TR=6|NUM-TG|none|refused|ud-model.md step 16 C (folded norm, KLD a wash; owner took =9)"
  "GGML_KQ_SOA_EXACT=0|NUM-PP|none|refused|ud-model.md step 15 (=0 is the upstream half-division tile; the exact tile is the default, owner)"
)
# The Turbo4 cache itself (KV class), priced: q4 same-top 98.3% own text / KLD 0.006-0.008 (turbo4-quality.md);
# ud same-top 96.58 -> 95.83 (-0.75 pt), mean KLD 0.0135 -> 0.0173 (ud-model.md step 16). Owner 2026-09-07: on
# for both lines by default; the UD spend is the context it buys.

# NOT ON LOCAL DISK since 2026-12-24 (owner: keep the ud line, archive q4): restore from /Volumes/offload/play-archive/models/ first - README "Workspace state since 2026-12-24"
PICK_MODEL_Q4=/Users/troff/play/Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf
# -SOA-V3 since 2026-10-01 (owner: "I think I'll take it"): V2 + the Q6_K vocab head stored as Q6_K_SOA
# (`llama-gguf-repack --head`, ud-soa-head.md): pairwise decode KLD vs the native head < 5e-7 mean at widths 1/2/4/5/8,
# corpus +0.8% under the controller, texts unchanged. V2 = `--reverse` V3 + a plain repack.
PICK_MODEL_UD=/Users/troff/play/Qwen3.8-27B-UD-Q4_K_M-SOA-V3.gguf
# DSpine since 2026-11-12 (owner: '1-3 but hold the mints for now'; perf/dspine.md): tencent/Qwen3.8-27B-DSpine-b16 requantized
# pure Q4_0, SoA repack, folded lattice from the ud head (used on both lines). +4.5% ud / +4% q4 over DFlash2 under the
# controller on the session replay. MINTED 2026-11-12 evening (prodpick-nov12-dspine-ks8). Before: Qwen3.8-27B-DFlash2-pureQ4_0-SOA-V1.gguf (with LLAMA_DRAFT_WINDOW=1024)
PICK_DRAFTER=${PICK_DRAFTER:-/Users/troff/play/Qwen3.8-27B-DSpine-b16-pureQ4_0-SOA-V1-FOLD-UD.gguf}  # override = a drafter experiment, never a pick measurement
PICK_DEPTH=${PICK_DEPTH:-3}  # DFlash depth of a fixed-depth line (verify width 4, Turbo4's best width)
PICK_DEPTH_EV=${PICK_DEPTH_EV:-7}  # the block cap of a line that picks the LLAMA_SPEC_EV controller (verify widths up to 8)
# PICK_SPEC_EV=0 leaves the controller's flags out of PICK_ENV and keeps PICK_DEPTH: the fixed-depth arm of a
# controller experiment (run-spec-ev-ab.sh, run-specev-tax.sh, the gate's fixed arms), never a pick measurement.
PICK_CTX_TURBO4=102400
PICK_CTX_F16=10240

# Benchmark prompts are chat-templated since 2026-09-17 evening (owner: "the benchprompt is a clear question and what
# we want is its answer"; perf/benchprompt-framing.md): raw greedy completion of an instruction + material is the
# regime where the instruct model restarts and loops, and the prompt's own positions score as unlikely text.
# pick_prompt <raw file> renders one user turn, thinking off, exactly as the server's /apply-template does for this
# model's template (verified byte-identical, the rendered file through /completion reproduces the chat endpoint's
# text), into $PICK_CHAT_DIR/<basename>, and echoes that path. PICK_CHAT=0 echoes the raw path (the pre-Sep-17 lineage).
PICK_CHAT=${PICK_CHAT:-1}
PICK_CHAT_DIR=${PICK_CHAT_DIR:-/Users/troff/play/kvquant-experiments/data/chat}
pick_prompt() {  # pick_prompt <raw prompt file> -> path of the prompt to send (rendered, or raw under PICK_CHAT=0)
  local raw=$1
  if [ "$PICK_CHAT" = 0 ]; then echo "$raw"; return 0; fi
  mkdir -p "$PICK_CHAT_DIR"
  local out="$PICK_CHAT_DIR/$(basename "$raw")"
  # the template trims the message content (Jinja trim = strip both ends); a file's trailing newline must go too
  { printf '<|im_start|>user\n'; python3 -c "import sys; sys.stdout.write(open(sys.argv[1]).read().strip())" "$raw"; printf '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'; } > "$out"
  echo "$out"
}

_pick_line_has() {  # $1 = entry lines field, $2 = line
  case "$1" in both|"$2") return 0 ;; esac; return 1
}

pick_env() {  # pick_env <q4|ud> [f16]  -> PICK_ENV
  local line=$1 kv=${2:-turbo4} e cls lines status
  PICK_ENV=()
  for e in "${PICK_MANIFEST[@]}"; do
    IFS='|' read -r flag cls lines status _ <<<"$e"
    [ "$status" = pick ] || { [ "$status" = proposed ] && [ "${PICK_PROPOSED:-0}" = 1 ]; } || continue
    _pick_line_has "$lines" "$line" || continue
    case "$flag" in LLAMA_SPEC_EV=*|LLAMA_SPEC_EV_*) [ "${PICK_SPEC_EV:-1}" = 0 ] && continue ;; esac
    if [ "$kv" = f16 ]; then
      case "$flag" in TURBO_AUTO_ASYMMETRIC=*|GGML_FA_GQA_HEADS=*|GGML_FA_GQA4_NWG=*|GGML_FA_GQA_W3_NWG=*|GGML_FA_TR=*) continue ;; esac
    fi
    PICK_ENV+=("$flag")
  done
}

pick_args() {  # pick_args <q4|ud> [f16] -> PICK_MODEL, PICK_ARGS, PICK_SPEC
  local line=$1 kv=${2:-turbo4}
  case "$line" in q4) PICK_MODEL=$PICK_MODEL_Q4 ;; ud) PICK_MODEL=$PICK_MODEL_UD ;; *) echo "pick_args: unknown line $line" >&2; return 1 ;; esac
  if [ "$kv" = f16 ]; then
    PICK_ARGS=(-c "$PICK_CTX_F16" -fa on -ctk f16 -ctv f16)
  else
    PICK_ARGS=(-c "$PICK_CTX_TURBO4" -fa on -ctk turbo4 -ctv turbo4 -ctkd f16 -ctvd f16)
  fi
  local depth=$PICK_DEPTH e flag cls lines status
  if [ "${PICK_SPEC_EV:-1}" != 0 ]; then
    for e in "${PICK_MANIFEST[@]}"; do
      IFS='|' read -r flag cls lines status _ <<<"$e"
      [ "$flag" = LLAMA_SPEC_EV=1 ] && [ "$status" = pick ] && _pick_line_has "$lines" "$line" && depth=$PICK_DEPTH_EV
    done
  fi
  PICK_SPEC=(-md "$PICK_DRAFTER" --spec-type draft-dflash --spec-draft-n-max "$depth")
  PICK_DEPTH_LINE=$depth
}

pick_check() {  # pick_check <q4|ud> : the process environment must not carry a NUM/KV flag outside the line's manifest
  local line=$1 e flag cls lines status name val bad=0 known="" allowed="" lineflags="" refused=""
  for e in "${PICK_MANIFEST[@]}"; do
    IFS='|' read -r flag cls lines status _ <<<"$e"
    name=${flag%%=*}; known="$known $name:$cls"
    if [ "$status" = refused ]; then refused="$refused $flag"; continue; fi
    if _pick_line_has "$lines" "$line"; then allowed="$allowed $name"; lineflags="$lineflags $flag"; fi
  done
  while IFS='=' read -r name val; do
    case "$name" in GGML_*|LLAMA_*|DFLASH_*|TURBO_*) ;; *) continue ;; esac
    cls=$(printf '%s\n' $known | grep -m1 "^$name:" | cut -d: -f2)
    if printf '%s\n' $refused | grep -qx "$name=$val"; then
      echo "pick_check($line): $name=$val is a REFUSED form (see the manifest record)" >&2; bad=1
    elif [ -z "$cls" ]; then
      echo "pick_check($line): note: $name=$val is not in any manifest (experiment flag)" >&2
    elif ! printf '%s\n' $allowed | grep -qx "$name"; then
      case "$cls" in
        NUM-*|KV) echo "pick_check($line): $name=$val is class $cls and NOT in the $line manifest" >&2; bad=1 ;;
        *)        echo "pick_check($line): note: $name=$val ($cls) is not in the $line manifest" >&2 ;;
      esac
    elif ! printf '%s\n' $lineflags | grep -qx "$name=$val"; then
      echo "pick_check($line): note: $name=$val differs from the manifest value" >&2
    fi
  done < <(env | grep -E '^(GGML_|LLAMA_|DFLASH_|TURBO_)')
  if [ $bad = 1 ]; then
    if [ "${PICK_ALLOW_EXTRA:-0}" = 1 ]; then echo "pick_check($line): PICK_ALLOW_EXTRA=1, continuing" >&2; return 0; fi
    echo "pick_check($line): REFUSED - unset the flag or set PICK_ALLOW_EXTRA=1 for an experiment" >&2; return 1
  fi
  return 0
}

pick_print() {  # pick_print <q4|ud>
  local line=$1 e flag cls lines status rec
  echo "pick manifest, line $line (model $( [ "$line" = q4 ] && echo "$PICK_MODEL_Q4" || echo "$PICK_MODEL_UD" ), Turbo4 cache, DFlash depth $PICK_DEPTH):"
  for e in "${PICK_MANIFEST[@]}"; do
    IFS='|' read -r flag cls lines status rec <<<"$e"
    _pick_line_has "$lines" "$line" || [ "$status" = refused ] || continue
    printf '  %-28s %-7s %-9s %s\n' "$flag" "$cls" "$status" "$rec"
  done
}
