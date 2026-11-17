# DSpine drafter (tencent/Qwen3.8-27B-DSpine-b16) on the fork (2026-11-11, owner: "I would like to try this ... I would rather you wrote the new code")

Addendum, 2026-11-16 (the status lines below stand): **an F16 drafter file raises acceptance by about 0.8%** (committed per round against the pick's Q4_0 file on 64K paired tokens, interval +0.3 .. +1.4%; no single cell above +1.2% except a 2.9K-token one) **and costs 9-10 ms per round, so it is 3-5% slower.** The published BF16 file run as it is (2026-11-17) is the F16 file to within 0.1%. Also 2026-11-17: a Q4_0 drafter quantized in one step from BF16 is level with the pick file (-0.1%), and the drafter's round time is broken down by component - the target's output head is 26-37% of it. Last section. Sections "Drafter weight precision" and "The Q4_0 drafter quantized in one step ..." at the end; merged to prod 2026-11-17, and the owner closed the line there ("I think that concludes this line of exploration"): no drafter-side head built, no file adopted.

Status, 2026-11-12 evening: **MINTED** (owner: "All looks good I think. Merge and mint."), together with the GQA cap at 16 and split-K: `prodpick-nov12-dspine-ks8-{q4,ud}`, prod `28b2529f1`. The table is in `perf/README.md` "The prod pick". In one line: thinking on, the picks are +11% (q4) / +14% (ud) over the Nov 11 DFlash2 readings; thinking off, ud Turbo4 +8% and q4 Turbo4 600 1-4% below DFlash2's record; every multi-slot and vision arm passes on the references re-recorded that evening (`perf/splitk-single-op.md` section 10).

Status, 2026-11-12 afternoon (superseded by the line above on the mint only): **ADOPTED as the pick's drafter on both lines, ~~NOT MINTED~~ (owner: "1-3 but hold the mints for now"). The manifest (`perf/pick.sh`) names the Q4_0 SoA DSpine file, `LLAMA_DRAFT_WINDOW=8192` and `LLAMA_DRAFT_EVICT_FIRST=1`; the controller's widths stay {3,7}. Gates run without a mint: slot save/restore == in-process reuse on both lines, prefix saves made by the server (ud), multi-slot short + long on both lines (one q4 mixed-phase text moved with the drafter, reference updated). A slot-save defect found on the way is fixed: the drafter sidecars now record their drafter and a foreign one is dropped. Section "Adoption" at the end. Everything below is the record that led here.**

Status, 2026-11-11 evening (supersedes the line struck below; superseded by the line above): **PORTED on `exp/dspine`, lossless at every depth 1..15, and on the agent session with thinking on it reproduces the model card: at equal depth it is level with DFlash2 (4.19 vs 4.12 committed per round at depth 7), at the full block with its trained 8192 window +23% (5.07 vs 4.12; the card's agent rows: +15..+31%). It is not faster here because a width-16 round costs ~400 ms against 163 ms at width 8: pinned depth 15 runs at 12.7 t/s against 25.6. Priced: tuned width 9..16 kernels on the existing slope (273 ms) and a PERFECT per-round depth choice = about +10% over DFlash2's perfect choice on that session; a real controller keeps a fraction. The conv-carry fix is on prod (`7d72a559c`). A second defect of this port (a causal drafter aborted at the first window re-injection) is fixed (`5a466a314`). Section "The session replay" below; open items at the end.**

~~Status: **PORTED on `exp/dspine` (worktree `~/play/llama.cpp-dspine`), runs on both lines, output = the no-speculation text at every depth 1..15. First acceptance numbers are in (eight cold prompts, one run): at equal depth DSpine sits a few percent UNDER DFlash2, its gain is the block past 7, and that block is not worth its round today (width 9..16 costs a flat ~300 ms against 144 ms at width 8). A prod defect found on the way is fixed on this branch (`d9006a401`, below) and is the owner's to pick onto prod. Nothing merged. Open items at the end.**~~ (the equal-depth deficit is a property of the short thinking-off prompts, not of the drafter)

## What DSpine is, in the terms of this tree

Same target, same drafter skeleton as DFlash2 (5 layers, n_embd 5120, the target's embeddings and head, target features from 5 layers through `fc`), with these differences:

| | DFlash2 (the pick's drafter) | DSpine b16 |
|---|---|---|
| block | 8 (draft depth <= 7) | 16 (draft depth <= 15) |
| attention inside the block | non-causal | causal (`dflash.attention.causal = true`) |
| window | 2048 | 8192 |
| target layers (GGUF ids) | 6, 20, 34, 48, 62 | 2, 17, 32, 47, 62 |
| position coupling | grouped conv in every layer + rank-256 selector lattice | code bridge after every layer + serial refinement of the last write |
| extra weights | conv proj, selector tables | codebook [1024, vocab], read [5120 -> 1024] and write [512 -> 5120] per layer, three 1024 -> 512 gates |

The code bridge, after layer l (so nobody needs to re-read Tencent's source): every row reads a unit code `c = sqrt(1024) * normalize(read_l * x / rms(x))`; the anchor row uses `sqrt(1024) * codebook[token]` instead; draft row t gets `msg(t) = sigmoid(Wg c(t) + Wp c(t-1) + b) * Wv c(t-1)` and `x(t) += rms(x(t)) * write_l * msg(t)`. The serial refinement redoes the LAST layer's write of row t with the exact code of each top-16 candidate of row t-1 (codebook row instead of the predicted code) and scores the top-16 candidates of row t: the same `[cand (16), scores (16 x 16, predecessor-major)]` lattice DFlash2 hands to `common/speculative.cpp`, so the consumer, the confidence signal and the controller plumbing are unchanged.

## What was built (`8e2f538e2` + the kill switches after it)

- `src/models/dflash.cpp`: loader (`dspine_*` tensors, names as in the published GGUF), `build_dspine_write` (per layer), `build_dspine_lattice` (in `build_post_sampling`, where the DFlash2 lattice lives).
- `common/speculative.cpp`: the drafter context takes `dflash.attention.causal` from the GGUF (it was hard-coded non-causal). `DFLASH_CAUSAL=0|1` overrides for an A/B.
- **The folded lattice.** The straightforward form gathers rows of the target's output head (`get_rows`), which the pick files cannot do (the heads are `Q4_0_SOA` / `Q6_K_SOA`). The refined state is linear in the message, so `score(k | j) = logit(k) + (rms_pre / rms_out) * T[k] . (msg(j) - msg_predicted)` with `T = head * diag(output_norm) * write_last`, a [512, vocab] F16 table. `tools/dspine-fold` (`llama-dspine-fold <target.gguf> <draft.gguf> <out.gguf>`) computes T from one target file's head and appends it as `dspine_head_write.weight` (6.5 s, +254 MB). The loader refuses a DSpine file without it. Per round this is rank-512 dot products on 16 x n_pos rows instead of a 512 -> 5120 write + norm + head gather on them. Approximation: the change of the output-norm denominator between candidates' predecessors is dropped (the argmax per predecessor is exact, the confidence is off by that ratio; Tencent's own confidence uses the pre-write rms, the same class).
- No left pad (prod's Metal PAD rejects it, each would be a CPU round trip per layer): fill + concat, the form `build_dflash2_conv` already uses.
- `perf/pick.sh`: `PICK_DRAFTER` can be overridden (a drafter experiment, never a pick measurement).
- Kill switches: `LLAMA_DSPINE_WRITE=0` (no bridge writes), `LLAMA_DSPINE_REFINE=0` (lattice = first-pass logits).
- NOT ported: the HF -> GGUF converter path (`conversion/qwen.py`). The published GGUF (aj9o9, Q4_K_M with the bridge projections kept BF16) loads as is after the fold; a pure-Q4_0 SoA drafter file needs the converter or a requant from the published BF16.

Files (BOTH DELETED 2026-11-17 evening, owner: "Only keep what we plan to use going forward" - the pick's pure-Q4_0 SoA file below is the one DSpine file on disk; the published file is `aj9o9/Qwen3.8-27B-DSpine-b16-GGUF`, sha256 `0c6c984ac18611288d7b8f497bc347c4921e8231b1b6abf28650481eaf35ff55`, the folded one is a `llama-dspine-fold` away from it): `~/play/Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf` (published, 1.26 GB), `~/play/Qwen3.8-27B-DSpine-b16-Q4_K_M-FOLD-UD.gguf` (+ the table from the ud file's Q6_K head; used on both lines here - a drafter only proposes).

## The defect it exposed: `GGML_SSM_CONV_WB=1` loses recurrent state from draft depth 8 (`d9006a401`)

First depth-15 run: the text changed ("check for each prime number less than 100" in a docstring), a different sha at every depth 8..15 on both lines, acceptance erratic (ud depth 9: 32%). Deterministic (rerun = same sha). The hunt, per the divergence skill: no pick env = the reference text; strip by group (MM / MV / FA / GDN+SSM / rest) = the GDN+SSM group; one at a time = `GGML_SSM_CONV_WB`. Ten 20-second runs.

Cause: the copy side skips every CPY that matches the conv-carry predicate (it allows conv widths up to 16); the op side absorbs at most `GGML_METAL_SSM_CONV_WB_MAX = 8`. A conv carries one copy per verify row + 1, so 9+ from depth 8: the slots past the eighth were never written (and the fused cat form declines above 8 copies, which is what sends depth 8+ to this path). DFlash2 clamps the depth to 7, so no mint could see it; MTP at `--spec-draft-n-max 8` and up had it too (README "Depth must stay <= 7" recorded only the cost). Fix: the copy side drops a copy only when it is one of the 8 nearest to the conv - the set the op side takes; the rest stay plain copies. Depth <= 7 is untouched by construction. After: ud depth 9/12/15 and q4 depth 8/15 = the no-speculation sha.

## Acceptance against DFlash2 (ud, Turbo4, the eight cold prompts of `run-depth-corpus.sh`, 300 tokens, thinking off, controller off, ONE run per point; TAGs `dspine-acc-nov11-ud-{dflash2,dspine}`)

Committed tokens per round (accepted + 1):

| prompt | DFlash2 d3 | DSpine d3 | DFlash2 d7 | DSpine d7 | DSpine d15 |
|---|--:|--:|--:|--:|--:|
| 01-code-explain | 3.00 | 3.03 | 4.17 | 3.70 | 4.05 |
| 02-prose-creative | 2.40 | 2.14 | 2.46 | 2.31 | 2.31 |
| 03-chat-support (15 rounds) | 2.53 | 2.15 | 2.87 | 2.53 | 2.53 |
| 04-math-derivation | 3.66 | 3.49 | 5.66 | 5.17 | 7.14 |
| 05-json-boilerplate | 3.90 | 3.85 | 7.50 | 7.50 | 13.04 |
| 06-algorithms | 3.23 | 3.16 | 4.55 | 4.17 | 4.76 |
| 07-shell-script | 3.30 | 3.23 | 4.29 | 4.62 | 5.17 |
| 08-story | 2.14 | 1.88 | 2.27 | 1.92 | 1.92 |

- **At equal depth DSpine is under DFlash2 on 7 of 8 prompts at depth 7 (-0..-15%) and 7 of 8 at depth 3 - ON THESE PROMPTS (cold, short, thinking off). On the agent session it is level (below).** Position 1 survives about equally; the gap opens at position 2.
- **Past depth 7 it gains only where survival stays high**: JSON 7.5 -> 13.0, math 5.2 -> 7.1; prose, chat and story gain nothing.
- Consistent with the model card, which compares DSpine at block 16 against DFlash2 at block 8: GSM8K 7.20 vs 5.69 there, 7.14 vs 5.66 on the math prompt here. The card never claims equal-depth parity. Every row of the card is reasoning on (`low` / `xhigh`), 4096+ tokens, BF16; its lowest DFlash2 row is 3.89 - the free-prose prompts here (DFlash2 at ~2.4) are a regime the card does not contain.
- Every depth-7 and depth-15 text equals DFlash2's depth-7 text (same sha, all eight prompts). The depth-3 shas differ between the drafters on four prompts, as DFlash2's own depth-3 and depth-7 shas do: the width-4 numerics class with different round boundaries, not a DSpine property. Not chased.

Is the gap the port or the model? Kill-switch arms, depth 7, four prompts (TAGs `dspine-abl-nov11-*`), committed per round:

| prompt | full | no refinement | no bridge write | non-causal | no drafter window |
|---|--:|--:|--:|--:|--:|
| 01-code-explain | 3.70 | 3.57 | 2.08 | 3.57 | 3.70 |
| 04-math-derivation | 5.17 | 5.17 | 2.56 | 5.17 | 5.17 |
| 06-algorithms | 4.17 | 4.00 | 2.19 | 4.23 | 4.17 |
| 07-shell-script | 4.62 | 4.35 | 2.27 | 4.62 | 4.62 |

The bridge carries the model (without it 2.1-2.6), the refinement adds 0-6%, the causal mask and the pick's `LLAMA_DRAFT_WINDOW=1024` are neutral at these context lengths. Every piece pulls the right way and the full-block math number matches the card. **What this does not prove**: that the port is numerically the reference. That check is Tencent's own runner (`dspine_mlx/` in github.com/Tencent/DSpine) on the same prompts - it needs a 15 GB MLX target download, not done.

## Cost: the drafter, and the round past width 8

- Drafter (lattice sync, the drafter's GPU wait): depth 3 10.8 ms (DFlash2 10.4), depth 7 15.3 ms (13.7), depth 15 34.3 ms. The bridge adds ~25 small dispatches per layer; unfused, uncensused.
- Round, ud Turbo4, short context: depth 3 95.5 ms, depth 7 144 ms (both drafters), **depth 9 / 12 / 15: 327 / 340 / 344 ms** (f16 KV smoke; `dec_syn_tg` 299 / 299 / 301 ms against 121 ms at depth 7). Width 9..16 is one flat cost: the skinny routes stop at `ne11 <= 8` and everything lands on the prefill tiles.

What tuned wide kernels would have to deliver, from the per-round accepted counts (`.rounds` files; DSpine's draft at depth k is the prefix of its depth-15 draft - causal block, serial chain - so the depth-15 run prices every cap). t/s as best fixed depth / per-round oracle, round cost linear between the measured depth 3 and 7:

| | DFlash2, cap 7 | DSpine, cap 7 | DSpine, cap 15, round cost today | DSpine, cap 15, the width 4..8 slope kept (241 ms at width 16) |
|---|--:|--:|--:|--:|
| mean of the eight prompts | 34.3 / 41.1 | 32.2 / 39.2 | 32.2 / 39.2 | 32.9 / 42.4 |
| 05-json-boilerplate | 53.9 / 55.0 | 52.6 / 54.3 | 52.6 / 54.3 | 58.1 / 64.4 |
| 04-math-derivation | 40.6 / 49.3 | 37.2 / 47.2 | 37.2 / 47.2 | 37.2 / 53.9 |

This is arithmetic on measured components, not a measurement. Reading: with today's kernels DSpine is -5..-6% against DFlash2 and the deep block is never worth its round. With width-16 kernels on the existing 12 ms-per-row slope and a per-round oracle, DSpine reaches +3% over DFlash2's oracle on this corpus, all of it on JSON (+17%) and math (+9%). The break-even for a deep round is `cost(16) / cost(8) < E[committed at 15] / E[committed at 7]`, about 1.8 at 97% per-position survival: under ~260 ms where the route costs ~345 today.

## The session replay: the card's regime (2026-11-11 evening, owner: "I'm surprised it didn't do better though?")

`run-session.sh` replay of `pilot10` (37 assistant turns, context 0.6K -> 43K, thinking on at xhigh, ~16K generated), ud Turbo4, pinned depths, ONE pass, `LV=5`; TAGs `dspine-sess-nov11-ud-dflash2`, `dspine-sess-nov11b-ud-dspine`, `dspine-sess-nov11b-ud-dspine-w8192`. Teacher-forced: every arm sees the same prompts; texts fork inside a turn, so per-segment numbers carry that noise. Committed tokens per round (segment tokens / (tokens - accepted)):

| arm | thinking | prose | code | tool calls | all | t/s all |
|---|--:|--:|--:|--:|--:|--:|
| DFlash2 d7 | 3.95 | 3.94 | 7.12 | 4.36 | 4.12 | 25.6 |
| DSpine d7 | 3.95 | 4.08 | 6.70 | 4.64 | 4.19 | 25.6 |
| DSpine d15, the pick's `LLAMA_DRAFT_WINDOW=1024` | 4.78 | 4.42 | 10.24 | 4.38 | 4.83 | 12.2 |
| DSpine d15, `LLAMA_DRAFT_WINDOW=8192` (as trained) | 5.27 | 4.66 | 11.65 | 3.87 | 5.07 | 12.7 |

- **Equal depth: level.** Conditional survival by position, DFlash2 d7 `82 79 78 78 80 80 82`, DSpine d7 `82 78 78 80 81 82 82`.
- **Full block: +17% at window 1024, +23% at window 8192** against DFlash2 d7. The card's agent rows at xhigh: DFlash2 4.00-4.29, DSpine 4.77-5.49 (+15..+31%). Both drafters land in the card's ranges, so the port is not losing acceptance on this evidence (still not a numerical comparison against Tencent's runner).
- The trained window is worth +5% at depth 15 (survival past position 6 rises 2-5 points); the drafter's lattice sync 34.5 -> 36.1 ms. Not measured at depth 7. The pick's 1024 was fitted to DFlash2.
- Survival RISES along the block (81 at position 1, 85-88 at positions 10-15): a round that got that far is on predictable text. 5% of depth-15 rounds accept all 15.
- **The cost.** ms per round from decode seconds / rounds: 163 (DFlash2 d7), 165 (DSpine d7), 400 (DSpine d15), 403 (w8192). Pinned depth 15 is half the speed of pinned depth 7.

Pricing from the per-round accepted counts (the depth-15 runs price every cap), round cost 108 ms at width 4 (the October session's pinned depth 3: 28.5 t/s at 3.07 per round - not re-measured today), 163 at width 8, linear between and beyond; t/s under a PERFECT per-round depth choice (an upper bound for a controller - the Sep/Oct controller realises roughly a fifth of its {3,7} headroom on this session):

| depths | width-16 round | DFlash2 | DSpine w1024 | DSpine w8192 |
|---|--:|--:|--:|--:|
| {3,7} | | 32.2 | 31.5 (its d7 run: 32.5) | 32.2 |
| {3,7,11,15} | 400 ms (today) | | 31.5 | 32.2 |
| {3,7,11,15} | 273 ms (the width 4..8 slope kept) | | 34.1 | 35.3 (+10%) |
| {3,7,11,15} | 240 ms | | 35.1 | 36.4 (+13%) |
| {3,7,11,15} | 200 ms | | 36.3 | 37.9 (+18%) |

The perfect choice sends 11-13% of rounds deep at 273 ms. Fixed deep depths never pay (d15 at 273 ms: 17.4 t/s).

### Later the same evening: the window at depth 7, and the 16-column tile that already exists

**DSpine d7 with `LLAMA_DRAFT_WINDOW=8192`** (owner: "Is there any reason to think dspine at d7 with 8192 window would do better?"; TAG `dspine-sess-nov11c-ud-dspine-w8192`, same replay, one pass):

| arm | thinking | prose | code | tool calls | all | t/s | survival by position | drafter sync |
|---|--:|--:|--:|--:|--:|--:|---|--:|
| DFlash2 d7 | 3.95 | 3.94 | 7.12 | 4.36 | 4.12 | 25.6 | 82 79 78 78 80 80 82 | 13.7 ms |
| DSpine d7, window 1024 | 3.95 | 4.08 | 6.70 | 4.64 | 4.19 | 25.6 | 82 78 78 80 81 82 82 | 15.4 ms |
| DSpine d7, window 8192 | 4.23 | 4.24 | 7.05 | 4.94 | 4.44 | 26.5 | 83 80 81 82 84 85 87 | 16.4 ms |

+6% committed per round over window 1024 (the cap-7 cut of the depth-15 pair predicted +2.7%), +8% over DFlash2, +3.4% t/s over DFlash2 at pinned depth 7 with today's kernels. The round is ~7 ms longer than DFlash2's (168 vs 161 ms from decode s / rounds); 2.7 ms is the drafter, the rest not attributed. The published drafter is a mixed K-quant against DFlash2's pure Q4_0 SoA file. Not a comparison against the pick (the controller).

**Widths 9..16 have a tuned matmul kernel on q4 - I had this wrong above ("no tuned kernels", "everything lands on the prefill tiles").** `GGML_MM_SKINNY_N16=1` (prod, default off, `parallel-streams.md` 2026-09-04: built for 4+ slots) routes 9..16 columns of `Q4_0_SOA` weights to a fused 16-column skinny tile. Under DFlash2 a single stream never passed 8 columns; DSpine is its first single-stream consumer. q4, f16 KV, `prime.txt`, 300 tokens, DSpine (scratch runs `n16-q4-*`):

| arm | ms / round | `dec_syn_tg` | committed / round | t/s | sha |
|---|--:|--:|--:|--:|---|
| no speculation | 64.3 | 63.4 | 1.00 | 15.5 | `8ce1773bc9df` |
| d7 | 115.8 | 96.6 | 5.26 | 45.3 | `8ce1773bc9df` |
| d15, generic route | 293.1 | 271.9 | 6.52 | 22.2 | `cd03f16041a8` |
| d15, `GGML_MM_SKINNY_N16=1` | 186.9 | 157.8 | 6.52 | 34.8 | `8ce1773bc9df` |
| d11, `GGML_MM_SKINNY_N16=1` | 177.7 | 149.5 | 5.88 | 33.0 | `8ce1773bc9df` |

- The wide round is **1.61x the width-8 round** with the tile (2.5x without). It is flat over 9..16 columns, so the depths that make sense are 7 and 15, nothing between.
- Pinned depth 15 still loses to pinned depth 7 (34.8 vs 45.3 on this prompt): the deep round has to be a per-round choice.
- Applying 1.61x to the ud session's acceptance (a proxy: the tile is q4-only, the acceptance is ud's): perfect per-round choice over {3,7,15} = 35.1 t/s with window 8192 against DFlash2's 32.2 over {3,7} (+9%), deep on 10% of rounds; 34.1 (+6%) with window 1024.
- On q4 the generic route at width 16 left the reference text (`cd03f16041a8`): the fork token's top two are 0.19 log-prob apart ('.' -0.604, ',' -0.798) and widths 9..16 run the prefill-class kernels there (the q4 line's half-accumulate class). Consistent with that class, not proven to be it. With the tile the text is the reference at d11 and d15.
- ~~ud has no 16-column tile: its skinny kernel is the generic-format one, capped at 8 columns.~~ Built 2026-11-12 night (`perf/ud-skinny-n16.md`, `GGML_MM_SKINNY_GEN_N16=1`, branch `exp/ud-skinny-n16`, ~~not picked~~ merged and PICKED on ud 2026-11-13, prod `e593992f7`): bitwise identical to the route it replaces.
- Registers: the notes' register walls are at widths 6..8 for the register-tile kernels (`ext-at-width7-refuted.md`: 32 accumulators at 8 columns spill, 1.63x worse than skinny; `decode-width-frontier.md`: scalar width 6, 22% stall) and for taller FA tiles (`fa-w8-gqa-tile.md` Form B). The 16-column skinny tile was read as issue-bound, not register-bound.

### Night of 2026-11-11 (owner: "I think that sounds fantastic. Go for 1-3"): the Q4_0 SoA file, and DSpine against the pick under the controller

**The pure Q4_0 SoA drafter file** (`~/play/Qwen3.8-27B-DSpine-b16-pureQ4_0-SOA-V1-FOLD-UD.gguf`, 1.46 GB, sha256 `9ffb28f23a331b2fa61a58ac14f43fe0175e3d786df804339de3fc56823c980b`; since 2026-11-17 the only copy of a DSpine file here - its Q4_K_M source is deleted, a rebuild starts with a download): the DFlash2 recipe (`drafter-quant-routing.md`) on the published file - `llama-quantize --allow-requantize --pure ... Q4_0` (the `dspine_*` projections stay BF16, the codebook goes Q4_0), `llama-gguf-repack --verify --exclude 'dspine_'` (26 tensors to `Q4_0_SOA`; the codebook must stay plain, `get_rows`), `llama-dspine-fold` with the ud target. benchprompt (8297 tokens), ud f16, depth 7, window 8192: lattice sync 16.3 -> 13.9 ms (DFlash2 13.4), accepted 222 -> 221 of 300, `9c53aaade052` both. Used for everything below.

**DSpine against the pick, both under the controller** (`run-session.sh` arm `ev`, `pilot10`, Turbo4, LV=3, two alternating passes per line; DSpine = that file + `LLAMA_DRAFT_WINDOW=8192`, the pick's widths {3,7} and seeds unchanged; binary `exp/dspine` 11-11 17:44 for both; TAGs `dspine-ev-nov11-{ud,q4}-{dflash2,dspine}-p{1,2}`):

| line | arm | t/s all (p1 / p2) | acceptance | thinking | prose | code | tool calls |
|---|---|--:|--:|--:|--:|--:|--:|
| ud | the pick (DFlash2) | 29.68 / 29.75 | 66% | 27.8 / 27.4 | 28.9 / 29.9 | 44.7 / 43.7 | 40.0 / 40.0 |
| ud | DSpine | 31.01 / 31.10 | 70% | 28.6 / 28.5 | 30.3 / 30.6 | 46.5 / 45.1 | 46.2 / 45.6 |
| q4 | the pick (DFlash2) | 33.74 / 33.74 | 64% | 30.8 / 30.7 | 33.1 / 33.4 | 46.7 / 46.3 | 48.0 / 47.5 |
| q4 | DSpine | 34.99 / 35.15 | 66-67% | 31.7 / 31.7 | 34.6 / 34.7 | 51.7 / 51.8 | 55.6 / 55.7 |

**+4.5% on ud, +3.7 / +4.2% on q4, every segment ahead on both lines, each arm repeating within 0.5%.** With today's kernels and no controller change.

**The window's per-request rebuild.** Each request starts by clearing the drafter cache and re-injecting sink + window from the feature ring (`begin()` resets `windowed`, the next `apply_window()` rebuilds). Timed from the log timestamps of the pinned depth-7 session runs: 0.065 s per rebuild at window 1024 (35 per session, 2.3 s, both drafters), **0.52 s at window 8192** (28, 14.5 s = 2.4% of the decode time). It is inside every window-8192 number above. The ring holds raw features, 25600 floats a row: ~845 MB per slot at 8192 against ~110 MB (arithmetic, RSS not checked). Why it exists: the KV cache frees cells without moving anything and attention spans up to the highest used cell; a request's new prompt rows are appended past the end BEFORE the old ones are evicted. Fix written on `exp/drafter-evict-first` (off prod, `LLAMA_DRAFT_EVICT_FIRST=1`, default off): evict before each injection, so the new rows take the freed cells. Not built or tested as of this entry.

### Item 3: a deep tier in the controller, q4 with the 16-column tile - built, does NOT pay (2026-11-12 small hours)

Code: `exp/dspine-ev15` (`d0362fae6`, worktree `~/play/llama.cpp-dspine-ev15`): `LLAMA_SPEC_EV` gets a third block size (the full block is drafted only after a round that verified >= `LLAMA_SPEC_EV_BBIG`=7 and accepted all of it), an 8+ calibration group, a 1.6x cost seed past depth 7. Inert with `--spec-draft-n-max <= 7`: control arm on that binary 34.97 t/s against 34.99 / 35.15 on the old one. Config: `PICK_DEPTH_EV=15 LLAMA_SPEC_EV_WIDTHS=3,7,15 GGML_MM_SKINNY_N16=1 LLAMA_DRAFT_WINDOW=8192`.

**Live, q4, `pilot10`, one pass each (TAGs `dspine-ev15-nov12-q4-{ctl,deep}-p1`; the repeat was stopped): {3,7} 34.97 t/s, {3,7,15} 33.65 t/s = -3.8%.** Thinking 31.6 -> 30.2, prose 34.4 -> 32.9, tool calls 55.2 -> 53.7, code 50.7 -> 57.9 (+14%). Picks (block, verify): (15,15) 176, (15,7) 293, (15,3) 178 - 647 deep drafts for 176 deep verifies. Learned costs: 102 / 144 ms at depth 3 / 7 without the tier, 106 / 154 / 247 with it (a deep draft is ~+9 ms on whatever it precedes).

The flag is not the cost: `GGML_MM_SKINNY_N16=1` at pinned depth 3 and 7 = 43.0 / 49.1 t/s against 43.3 / 48.4 without (same accepted counts, same text).

**Why, from the trace.** `dspine-calib-nov11-q4` = pinned depth 15 with the tile and `DFLASH_CONF_LOG=1`, 3189 rounds: 228 ms per round (width 8: 144, ratio 1.58), 4.97 committed per round, **all 15 accepted in 5.9% of rounds, 7 or more in 21.7%**. A wide round has to keep about 11 of 15 to beat a width-8 round. The drafter's confidence is honest and holds at depth - acceptance given the prefix was accepted:

| confidence | position 1 | 2-3 | 4-7 | 8-15 |
|---|--:|--:|--:|--:|
| >= .999 | 1.00 | 1.00 | 0.99 | 0.99 |
| .99-.999 | 0.97 | 0.96 | 0.95 | 0.95 |
| .9-.99 | 0.93 | 0.84 | 0.85 | 0.83 |
| .7-.9 | 0.80 | 0.65 | 0.64 | 0.61 |
| .5-.7 | 0.64 | 0.51 | 0.46 | 0.46 |

(the number at position i is conditional on the drafter's own choice at i-1: one exact step through the lattice row, the earlier positions only through predicted codes; in the rounds that matter the chosen prefix IS the accepted prefix.) but the product of eight more of them is rarely high enough.

**Priced offline** (`perf/spec-ev-sim.py` on that trace: the controller's rule replayed with its online calibration; round boundaries are the trace's, so only differences between rules mean anything - it reads today's rule at 31.6-31.8 t/s where live is 35.0). Gain of {3,7,15} over {3,7}:

| width-16 round | 247 ms (learned live) | 228 (pinned run) | 210 | 190 | 170 | 150 (= width 8) |
|---|--:|--:|--:|--:|--:|--:|
| deep block after a full 7 | +1.4% | +2.1% | +3.0% | +3.9% | +5.0% | +6.4% |

Stricter triggers (two or three full rounds in a row, a confidence floor on the previous round) are all worse than the plain one: they save wasted drafts and lose more deep rounds. A margin on the deep score kills the tier. Finer confidence bins do nothing for {3,7} (+0.1-0.2%). The seed of the 8+ group matters: with the 4-7 seed copied (top bin .86) a fresh request never verifies deep, never relearns, and only pays for the drafts (-1.4%); the fitted seed (top bin .94) is in the commit. Perfect per-round choice on this trace: {3,7} +11% over today's rule, {3,7,15} +21%.

**Reading.** The offline model is about five points kinder than the live run (+1.4% against -3.8%), and even a wide round as cheap as a width-8 round reads only +6% offline. The ceiling I quoted earlier (+9% for a perfect choice) is not reachable from the confidence signal: on agent text the long runs are too rare. **Parked: no deep tier, and no reason on this evidence to build a 16-column kernel for ud.** What could reopen it: a workload dominated by code blocks or boilerplate (code was +14% here, JSON committed 13 per round on the cold prompt).

### Evict-first measured, and where the deep tier DOES pay: file-writing tool calls (2026-11-12, 01:00-02:00)

**`LLAMA_DRAFT_EVICT_FIRST=1`** (`exp/drafter-evict-first` `fdd376566`, cherry-picked here as `ff3443196`):
- Functional, the pick's drafter, ud, pinned depth 7, `pilot10` turns 0-14, LV=5 (`evict-nov11-ud-{off,on}`): rebuilds 13 -> 0, lattice sync 13.63 ms both, 27.97 -> 28.31 t/s, accepted counts identical on 11 turns and off by one on 3, text identical on 14 of 15 turns (the last differs; margin at the fork NOT checked).
- Functional, DSpine window 8192, turns 0-19 (`evict-nov12-ud-dspine-fn`): 0 rebuilds, lattice sync 13.0 -> 13.8 ms as the window fills, draft call 14.6 ms = sync + submit (the 4 ms per round that was the amortized rebuild is gone).
- Under the controller, DSpine window 8192, ud, two alternating passes (`evict-nov12-ud-dspine-{off,on}-p{1,2}`): off 31.13 / 30.84, on 31.62 / 32.08 t/s = **+2.8% on the means** (the rebuild was 2.4% of the decode time; passes vary ~1%). With it DSpine is ~31.9 t/s against the pick's 29.7 on this session. Not measured on q4, nor with the pick's own drafter under the controller. Not gated: no mint arms, no multi-slot, no slot restore.

**The editing session at pinned depth 15** (`dspine-calib-nov12-q4-edit11`: q4, DSpine, the 16-column tile, `DFLASH_CONF_LOG=1`, 46 turns, 24042 tokens). Rounds assigned to a segment by counting committed tokens inside each turn (approximate):

| segment | rounds | committed / round | all 15 accepted | 11 or more |
|---|--:|--:|--:|--:|
| thinking | 2369 | 5.60 | 9.8% | 14.1% |
| prose | 500 | 5.59 | 8.4% | 15.0% |
| inside a turn's `write_file` / `edit_file` calls | 502 | 12.92 | 66.9% | 73.3% |
| other tool calls | 90 | 11.82 | 44.4% | 63.3% |

Share of generated characters by session (from the scripts): fenced code 7% / 3% / 1% of `pilot10` / `edit11` / `long29`, tool-call arguments 4% / 20% / 8% (`write_file` alone 12101 and 17230 characters in the two editing sessions), thinking 56% / 65% / 80%. **Agents write code through tool-call arguments, not fences**: a fence gate would switch on for 1-3% of the output; the file-writing rounds are 15% of `edit11`'s rounds and 27% of its tokens.

Priced offline on this trace (`perf/spec-ev-sim.py` form, live costs 102 / 144 / 247 ms): {3,7} 37.2 t/s; the deep tier as built 41.1 (+10%; +13% at 228 ms; halves +5.6 / +13.9%); the deep tier only inside tool calls 40.2 (+8%; file-writing rounds 50.5 -> 58.6 t/s). The same simulator read +1.4% on `pilot10` where live gave -3.8%, and its optimism was in thinking and prose - the reason to prefer the gated form. Detection is exact at the token level (`<tool_call>` ... `</tool_call>` and the tool name); nothing in the server does it today (`session.py` counts fences client-side; the server's output parser knows reasoning / content / tool call but the decode loop does not see it). ~~Live check queued~~ **LIVE (`dspine-ev15-nov12-q4-edit11-{ctl,deep}-p{1,2}`, q4, two alternating passes), t/s by segment:**

| arm | thinking | prose | code | tool calls | all |
|---|--:|--:|--:|--:|--:|
| {3,7} | 36.3 / 37.0 | 36.5 / 36.2 | 52.4 / 51.7 | 55.9 / 55.7 | 40.82 / 40.99 |
| {3,7,15}, the tier as built | 36.2 / 37.9 | 34.9 / 35.0 | 52.3 / 51.5 | 60.6 / 59.9 | 41.87 / 42.42 |

Tool calls +8.0% (both passes), prose -3.9%, thinking and code flat. The "all" column is not a fair pair: the deep arm's texts carried more tool-call tokens (8.4-8.6K against 6.3-6.6K) and tool calls are the fast segment. On the control's token mix: **+1.8% as built, +1.6% gated to tool calls** (the gate removes the prose loss and the small thinking gain that is probably noise). The offline +8-10% was a mirage of its baseline: {3,7} already runs tool calls at 55.8 t/s with 91% acceptance where the simulation had 50.5. **So on an editing session the deep tier is worth about 2%, on a read-and-explain session it loses 4%.** The gate is not written.

**How good the confidence is** (the `pilot10` depth-15 trace, 15664 positions whose prefix was accepted): AUC 0.87 (0.86-0.89 by position group, no fade with depth); mean confidence 0.868 against 0.808 accepted (ECE 0.060; position 1 0.021, positions 2+ ~0.07); worst band 0.8-0.95 (-13..-14 points), top bin >= .999 = 0.994. Raw products overpredict (all 7: 0.34 vs 0.22; all 15: 0.12 vs 0.06) - the controller's table lookup removes that; with rates fitted per fine bin the product is right on average (all 15: 0.059 vs 0.059; all 7: 0.214 vs 0.217), so the independence in the chain holds. Round-level AUC for "all 7" / "11+ of 15": product 0.91 / 0.94, mean 0.91 / 0.94, min 0.88 / 0.87, min top-2 margin 0.85 / 0.84.

### What a width-16 round looks like: the census (2026-11-12, owner: "We should at least know what it looks like")

`census-nov12-w16` (`run-w8-decomp.sh`, benchprompt 8K, Turbo4, DSpine pinned depth 15 / 7, `GGML_MM_SKINNY_N16=1 LLAMA_DRAFT_WINDOW=8192`; texts = the pinned depth-7 records on both lines, q4 `86213d038a29`, ud `ce826d8a3cbd`). Round = GPU wait + draft call: q4 129 -> 206 ms (width 8 -> 16), ud 160 -> 363 ms.

Serialized GPU ms per verify round by bucket (m1 = target, m2 = drafter):

| bucket | q4 w8 | q4 w16 (tile) | ratio | ud w8 | ud w16 (generic) | ratio |
|---|--:|--:|--:|--:|--:|--:|
| target large matmuls | 92.1 | 144.7 | 1.57 | 119.0 | 285.0 | 2.39 |
| target attention | 6.0 | 12.6 | 2.12 | 5.9 | 13.4 | 2.28 |
| target vocab head | 4.0 | 6.6 | 1.68 | 5.9 | 13.0 | 2.19 |
| target recurrent (GDN) | 5.6 | 9.4 | 1.67 | 5.7 | 9.9 | 1.75 |
| target small matmuls (plain formats) | 9.6 | 9.6 | 0.99 | 11.2 | 20.8 | 1.86 |
| target elementwise + state copies | 6.0 | 10.6 | 1.77 | 6.2 | 11.6 | 1.89 |
| drafter (matmuls + head + attention) | 14.6 | 23.3 | 1.60 | 16.6 | 29.9 | 1.80 |
| TOTAL | 137.8 | 216.9 | 1.57 | 170.4 | 383.7 | 2.25 |

Against the memory rate (`census-groups.py`, group walls from `GGML_METAL_PROFILE=2`, floor = the round's bytes at 252 GB/s):

| | q4 w8 | q4 w16 | ud w16 |
|---|--:|--:|--:|
| bytes moved per round | 25.1 GB | 26.0 GB | 28.4 GB |
| sum of group walls | 123.9 ms | 204.0 ms | 374.6 ms |
| byte floor / walls | 0.80 | 0.51 | 0.30 |
| aggregate rate | 203 GB/s | 127 GB/s | 76 GB/s |
| large matmul groups, floor / wall | 0.52-0.76 | 0.37-0.45 | 0.15-0.25 |
| serialized / walls (what concurrency hides) | 1.11 | 1.06 | 1.02 |

Per call, q4 width 8 -> 16: the 5120x17408 pair 554 -> 930 us (1.68x), 17408x5120 350 -> 531 (1.52x), 6144x5120 138 -> 196 (1.41x), the vocab head 3.78 -> 6.39 ms (1.69x), attention 359 -> 766 us (2.13x; floor / wall 0.10 -> 0.05, compute-bound), 595 plain conv-state copies per round at 5 us (3.0 ms; 48 convs absorb 8 each).

Reading: **the wide round is the matmuls (two thirds of it) and they are no longer near the memory rate.** At width 8 the tile streams weights at 130-190 GB/s; the 16-column tile reads the same bytes at 94-114 GB/s because it does twice the arithmetic per byte. Nothing beside it is a cheap win (attention +6.7 ms, state copies + conv +5, GDN +3.8). On ud the generic tile at 16 columns runs at 37-63 GB/s: a ud 16-column tile at q4's efficiency would take the ud wide round from ~365 to roughly 250 ms. (Built the same night, `perf/ud-skinny-n16.md`: 348.6 -> 216 ms on that day's control, bitwise identical.) ~~The per-kernel layer is queued.~~

**The per-kernel layer** (`kernel-census.sh`, `CENSUS_DECODE_WMAX=16`, snapshot `kvquant-experiments/census/census-nov12-w16-q4-dec/`; 14 of 16 rows captured - the GDN row partial, CPY has no case filter; perf cases at 16 columns added in `5db61e70f`):

| row | kernel | ms / round | us / call | TFLOPS | x roof | instr / GFLOP | issue / stall | regs | spill |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 5120x17408 | `mul_mm_skinny_q4_0_soa_n16_f32` | 63.0 | 492 | 5.63 | 1.24 | 6.54 | 93 / 7 | 64 | 0 |
| 17408x5120 | same | 34.0 | 531 | 5.23 | 1.33 | 5.10 | 87 / 13 | 64 | 0 |
| 5120x10240 | same | 14.2 | 295 | 5.47 | 1.27 | 6.54 | 91 / 9 | 64 | 0 |
| 6144x5120 | same | 12.5 | 196 | 5.13 | 1.36 | 5.13 | 87 / 13 | 64 | 0 |
| 5120x6144 | same | 9.4 | 196 | 5.01 | 1.39 | 5.84 | 88 / 12 | 64 | 0 |
| vocab head 5120x248320 | same | 6.4 | 6377 | 6.20 | 1.12 | 4.68 | 97 / 3 | 64 | 0 |
| attention, 16 rows, kv 8448 | `flash_attn_ext_qtnw_turbo4_dk256_dv256` | 6.6 + 5.8 | 769-778 | 4.4-4.5 | 1.54-1.58 | 2.8-3.4 | 84 / 16 | 96 | 32 B |
| 5120x48 (GDN a/dt) | `mul_mm_skinny_q4_0_f32` | 6.8 | 71 | 0.12 | 59x floor | 4.98 | 19 / 81 | 61 | 0 |
| conv, 19 rows | `ssm_conv_f32_f32_rows` | 3.1 | 65 | | 8.8x floor | | 99 / 1 | 21 | 0 |

The fused tile is **issue-bound (87-97% of its time issuing, 3-13% stalled), spill-free at 64 registers, and already at 5.0-6.2 TFLOPS: 12-39% over the matmul roof.** It spends 1.7-2.3x the instructions per GFLOP of the best matmul kernel (the dequantization is amortized over 16 columns, not 512). If every tile row reached the roof the round would lose about 25 of its 217 ms: **~12% is the ceiling of tuning this tile**; a real pass would get a fraction. The attention kernel at 16 rows is the only spiller (32 B) and sits 1.55x over its roof, on 12 ms.



**A profiler defect found on the way (`7f68bd448`):** `GGML_METAL_PROFILE=1` stopped ENCODING a command buffer after 2048 ops (its sample buffer's capacity), so the rest of the range never ran - garbage text at verify width 16, where a command buffer passes that. Sample buffers are chained now. `metalprof-buckets.py` takes `CENSUS_DECODE_WMAX=16` (the decode / prefill split was a fixed 8 columns; `census-groups.py` and `kernel-census.py` follow it).

### The defect the replay found: a causal drafter aborted at the first window re-injection (`5a466a314`)

Turn 2 (context 1580 > sink 64 + window 1024): `init: sequence 0 positions are not continuous`, then `GGML_ASSERT(rc == 0 && "DFlash: sink+window re-injection failed")`. `llama_decode` allowed position gaps only for NON-causal embedding batches (`pos_gaps_ok`); DSpine sets causal attention on the drafter context. A DFlash drafter's embedding batches only project and inject K/V, no attention runs, so the gap is harmless either way: `pos_gaps_ok` now also holds for `LLM_ARCH_DFLASH`. The cold prompts (< 1088 tokens) never reached the window; the first run of the smoke prompt list should have included an 8K prompt. After: benchprompt (8297 tokens) ud f16 depth 7 = `9c53aaade052`, the mint's text.

## Open

1. ~~**The owner's decision: is the wide-verify kernel work (widths 9..16, target <= ~270 ms on ud) wanted?**~~ The ud kernel is built (2026-11-12 night, `perf/ud-skinny-n16.md`: 216 ms, ~~proposed, not picked~~ PICKED on ud 2026-11-13); the controller widths past 7 are still open. The question as it stood: ~~The session corpus replay is the measurement that would say~~ DONE (above): the acceptance is there (+17..23% per round at the full block); the ceiling with tuned kernels and a perfect controller is about +10% on `pilot10`, a real controller less; it needs BOTH the kernels and controller widths past 7. One pass, one session, ud only.
2. Fidelity against Tencent's runner (above).
3. ~~`d9006a401` onto prod~~ DONE 2026-11-11 (`7d72a559c`, full gate both lines + q4 replay gate; prod README 2026-11-11 entry).
4. If DSpine stays: the controller's widths and cost table re-priced for it ({3,7} was fitted to DFlash2), a pure-Q4_0 SoA drafter file against the published Q4_K_M (drafter rows at K-quant routes), the bridge's small ops censused and fused, the converter path, the drafter window re-priced (8192 as trained: +5% committed per round at depth 15 on the session, +1.6 ms drafter; depth 7 and DFlash2 at 2048 not measured).

## Adoption (2026-11-12, owner: "1-3 but hold the mints for now")

1 = DSpine as the drafter, 2 = evict-first gated and adopted, 3 = the profiler fix on prod. `exp/dspine` merged to prod (`50c5b5f3a`), then this section's commits. **The mint ran the same evening (`prodpick-nov12-dspine-ks8`, status line at the top).** ~~No mint has run:~~ At the time of this section: the references of the controller arms and the t/s record are still DFlash2's.**

**The manifest.** `PICK_DRAFTER` = `Qwen3.8-27B-DSpine-b16-pureQ4_0-SOA-V1-FOLD-UD.gguf` (both lines; the folded table is from the ud head), `LLAMA_DRAFT_WINDOW=8192` (was 1024), `LLAMA_DRAFT_EVICT_FIRST=1` (new). `LLAMA_SPEC_EV_WIDTHS=3,7` and `PICK_DEPTH_EV=7` unchanged: the block of 16 is not used past depth 7 (the deep tier is parked on `exp/dspine-ev15`). Back to the old drafter for an A/B: `PICK_DRAFTER=<DFlash2 file>` plus `UNSET_ENV="LLAMA_DRAFT_WINDOW LLAMA_DRAFT_EVICT_FIRST"` and `LLAMA_DRAFT_WINDOW=1024` in the environment (the harnesses that take `UNSET_ENV`), or `EXTRA_ENV` after the pick env.

**What the window costs.** The feature ring is 8256 rows x 25600 floats = **845,447,481 bytes per slot** (the size of a saved `.spec`; 111 MB at window 1024), the drafter's KV 168 MB. A slot save's sidecars are 1.27 GB against ~0.43 GB; a prefix save made by the server is 0.4-1.3 GB (the seven saves of the prefix gate: 6.1 GB; the live `slots/serve-*` directories hold 2.3 GB each today). A layer save writes the whole ring too.

**A defect found by the restore gate: the sidecars did not know their drafter.** DFlash2 taps target layers {6,20,34,48,62}, DSpine {2,17,32,47,62}, both at row width 25600 and the same KV shape. A DFlash2-era `.spec` passed the only check there was (row width) under DSpine and would have fed it features of the wrong layers, with DFlash2's KV from the `.dft` beside it: harmless to the text, a silent acceptance loss for as long as those rows stay in the window. Fixed (`6c43e4ea8` + the commit of this section):
- the ring state's header is now `'DFR2'` + `llama_model_size` of the drafter + its target layers; on a mismatch, or on an old `'DFRG'` state, `common_speculative_set_state_full` returns false and the server clears the drafter KV and says so (`the drafter sidecars belong to another drafter - ignored`). The target state and the checkpoints are still restored; the drafter starts cold.
- `LLAMA_DRAFT_STATE_LEGACY=1` takes a `'DFRG'` state: every save made before today is DFlash2's (`slots/ud-200k`, `ud-8k*`), and a DFlash2 arm that restores one needs it to reproduce its record.
- a prefix save's `.meta` identity now names the drafter file and its size, so `LLAMA_PREFIX_AUTO` skips the old saves and writes new ones (same names) instead of restoring them with a cold drafter. **The live `slots/serve-q4` and `slots/serve-ud` saves are DFlash2's: under the new pick each prefix is prefilled cold once and re-saved.**

| restore (8K benchprompt, Turbo4, pinned depth 3, `slotid-nov12-*`) | drafter state | acc | sha |
|---|---|--:|---|
| ud, DSpine: fresh / in-process reuse / restore | restored | 77.4 / 77.4 / 77.4% | `ce826d8a3cbd` x3 |
| q4, DSpine: fresh / in-process reuse / restore | restored | 67.0 / 67.0 / 67.0% | `86213d038a29` x3 |
| ud, the DSpine save under DFlash2 | foreign, dropped | 69.9% | `d180ae89f168` |
| ud, a pre-identity DFlash2 save under DSpine | no identity, dropped | 70.7% | `ce826d8a3cbd` |
| ud, the same save under DFlash2 | no identity, dropped | 69.9% | `d180ae89f168` |
| ud, the same save under DFlash2, `LLAMA_DRAFT_STATE_LEGACY=1` | restored | 72.3% | `ce826d8a3cbd` |
| q4, the DSpine save under DFlash2 | foreign, dropped | 58.5% | `86213d038a29` |

`d180ae89f168` is the ud line's other known text of this prompt (the Turbo4 300 controller arm's record): a cold DFlash2 drafter at pinned depth 3 lands on it. Not looked into; it is the reason the saves carry the drafter state at all.

**Gates under the new manifest** (binary of this section's commit, no mint):
- Slot save/restore: the table above, both lines.
- Prefix saves made by the server (`run-prefix-auto-gate.sh`, ud, `PHASES="refs make restart"`, `prefix-auto-nov12-ud`): 12 restored or resumed arms, every one identical to its fresh reference in tokens with max |dlogprob| 0.0000.
- Multi-slot (`run-multislot-gate.sh LONG=1`, `msgate-nov12-dspine-*`): ud short and long PASS on every reference. q4 short PASS; q4 long: executors alone, solo and the three executors of the mixed phase on their references, **the coordinator's mixed-phase text moved `64a49312d01f` -> `eeffe5ac0857`, the same in three runs.** Isolated on this build: DFlash2 + window 1024 gives `64a49312d01f` with evict-first off AND on, so the move is the drafter (a different acceptance pattern composes the mixed rounds differently), not evict-first. Reference updated in the harness.
- Evict-first, the one text fork of last night (`pilot10` turn 14, ud, DFlash2, pinned depth 7): the texts part in the reasoning at "...prevents short tasks from" (' occupying' / ' grabbing'). Teacher-forced on a no-speculation server: ' grabbing' -1.031, ' occupying' -1.119, **0.09 apart**; and the evict-OFF configuration started cold on that turn takes ' grabbing' as well. A tie on the drafter's state, not evict-first.

**Multi-slot speed with the new drafter** (the long arm's t/s, pinned depth 1, 32K coordinator + 3 executors, one run per cell except the q4 DSpine column = three):

| phase | ud DFlash2 | ud DSpine | q4 DFlash2 | q4 DFlash2 + evict-first | q4 DSpine |
|---|--:|--:|--:|--:|--:|
| coordinator alone | 24.98 | 29.16 | 23.69 | 24.88 | 27.0-27.1 |
| executors alone (1 / 2 / 3) | 15.0 / 13.8 / 11.6 | 15.3 / 13.0 / 11.5 | 16.5 / 16.1 / 13.9 | 16.5 / 16.1 / 13.9 | 16.9-17.0 / 14.6 / 14.5-14.6 |
| mixed: coordinator | 13.37 | 13.63 | 17.29 | 17.38 | 15.6 (another text) |
| mixed: executors | 11.3 / 10.5 / 10.7 | 11.1 / 10.4 / 10.5 | 12.6 / 12.9 / 12.7 | 12.6 / 12.9 / 12.6 | 13.0 / 11.3 / 13.0 |

One stream gains 14-17%, evict-first alone 5% (the 32K coordinator no longer rebuilds). Several streams at depth 1 are flat on ud and mixed on q4 (executor 2 is 9-12% slower on the same text, executor 3 5% faster): 16-token streams, small samples, not a verdict - but nothing here says DSpine helps a multi-stream mix.

**The mint's benchprompt arms under this manifest, a sha probe, not a mint** (`ctrlsha-nov12-{ud,q4}`, prod `65627769c` = this manifest + the FA cap at 16, `run-prod-pick.sh` with `ARMS=` the f16 and Turbo4 300/600 arms and the two no-speculation arms, `MULTISLOT=0 VISION=0`, one run per arm; the owner asked "All fixed width shas we've seen are unchanged?" while deciding on the split-K branch):

| arm | ud sha | ud t/s (Nov 10 mint) | q4 sha | q4 t/s (Nov 10 mint) |
|---|---|--:|---|--:|
| f16 300 (controller) | `9c53aaade052` = record | 30.25, first arm (32.3-32.4) | `d2953fccfb41` = record | 33.16 (32.7-33.2) |
| f16 600 (controller) | `86b6e9b02cf0` = record | 32.21 (32.2-32.3) | `441120c66064` = record | 35.34 (34.4-34.5) |
| f16 no speculation | `9c53aaade052` = record | 12.99 (13.20) | `d2953fccfb41` = record | 14.19 (14.60) |
| Turbo4 300 (controller) | `d180ae89f168` = record | 34.02 (32.56) | **`86213d038a29`** (record `f07b0f8c58e6`) | 33.56 (34.64) |
| Turbo4 600 (controller) x2 | **`b455b01ab841`** / `abc0c5af7300` = record | 32.76 / 32.56 (30.40 / 30.43) | **`61c00439a03a` x2** (record `801cb0758d4e`) | 32.16 / 32.07 (34.36 / 34.36) |
| Turbo4 no speculation | `d180ae89f168` = record | 12.80 (13.07) | `7c5254d01b12` = record | 14.10 (14.47) |

- **No pinned or no-speculation text moved; the f16 controller arms hold on both lines.** The Turbo4 controller arms moved on q4 to texts already on record (`86213d038a29` = the pinned-depth text and the Sep 19 mint's 300 text; `61c00439a03a` = the 600 arm's fork partner of 2026-09-23), and fork between runs on ud at 600 (`b455b01ab841` is new). Controller arms are statistical (README, `mint-controller-arm-is-statistical`); the next mint re-records them on both lines whatever else rides with it.
- **q4 Turbo4 at 600 reads 6.5% under the DFlash2 record, ud 7.4% over.** The no-speculation arms read 2-3% under Nov 10 on both lines the same hour (machine state), so about -4% and +10% net. q4: acceptance 59.6% (64.1% under DFlash2, on another text), `k hist [3:95 7:94]` against `[3:93 7:87]`; ud: 71.8 / 70.4% (65.9%), `[3:58 7:98]` against `[3:92 7:86]`. One run per arm on a thinking-off prompt: consistent with the equal-depth table at the top (DSpine under DFlash2 on cold thinking-off text, level on the agent session), not a verdict on q4 - the q4 session replay under this manifest is still not run.

**The q4 session replay under this manifest (2026-11-12 afternoon, owner: "Yeah, run the q4 session replay").** `run-session.sh` arm `ev`, `pilot10`, q4 Turbo4, LV=3, prod `50a0d928a` (binary 11-12 10:44) for both arms, two alternating passes: the manifest as it stands (DSpine, window 8192, evict-first, FA cap 16) against the previous pick on the same build (`PICK_DRAFTER=` the DFlash2 file, `LLAMA_DRAFT_WINDOW=1024 LLAMA_DRAFT_EVICT_FIRST=0`; server log: `window=1024 evict_first=0`). TAGs `q4sess-nov12-{dflash2,dspine}-p{1,2}`:

| arm | t/s all (p1 / p2) | acceptance | thinking | prose | code | tool calls | 0-8K | 8-16K | 16-32K | 32-64K |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| previous pick (DFlash2) | 33.16 / 32.61 | 64.3 / 63.0% | 30.2 / 29.7 | 32.6 / 31.9 | 46.0 / 46.1 | 47.2 / 46.8 | 37.2 / 37.2 | 38.0 / 37.6 | 32.5 / 32.0 | 32.6 / 32.0 |
| this manifest (DSpine) | 35.54 / 34.74 | 67.7 / 66.5% | 33.1 / 32.4 | 33.8 / 33.7 | 49.8 / 44.7 | 53.6 / 54.1 | 39.1 / 38.9 | 41.1 / 41.1 | 34.9 / 33.3 | 35.2 / 35.1 |

**+7.2% / +6.5% by pass, +6.8% on the means** (Nov 11 without evict-first: +3.7 / +4.2%). Thinking +9%, tool calls +15%, prose +5%, every context band ahead in both passes; code is a 0.9-1.5K-token segment and mixed (+8% / -3%). The passes spread 1.7-2.3% inside an arm (the texts fork: 16.1-17.8K generated), wider than yesterday's 0.5%; the gap is three times that. So the q4 benchprompt reading above (-4% net at 600 tokens) is the thinking-off regime of the table at the top, not the line: on the agent session q4 gains more than ud did.

**Not done.** ~~The mint (held).~~ (minted 2026-11-12 evening.) ~~The session replay of this exact manifest on q4~~ (done, above). A re-fit of the controller's tables on DSpine's confidences or on thinking-on text. The agents' prefix saves (they re-make themselves on first use; the old files stay on disk until overwritten).

## Drafter weight precision: an F16 drafter against the Q4_0 pick file (2026-11-16)

Owner: "I suspect it won't necessarily be a tok/s win, but if we run the dspine drafter at f16, does the acceptance go up?"

**By about 0.8%. With the as-trained weights the drafter commits +0.82% more per round than with the pick's twice-quantized Q4_0 file (five cells pooled, 64K paired tokens, interval +0.28 .. +1.38%); the three large cells read +0.5%, +0.4% and +1.2%, and only the last one's interval excludes zero. Its draft call costs 9-10 ms more per round, so it is 3-5% slower. The drafter's quantization is not what limits acceptance.** Branch `exp/drafter-f16` (this note and the tool; no code change).

**The file.** `~/play/Qwen3.8-27B-DSpine-b16-F16-FOLD-UD.gguf` (4.3 GB; DELETED 2026-11-17, owner: "we can get rid of the f16" - ten seconds to regenerate) from the published BF16 GGUF (`aj9o9/Qwen3.8-27B-DSpine-b16-GGUF`, `Qwen3.8-27B-DSpine-b16-BF16.gguf`, sha256 `ae8b72aefb2a6bc41feb8472c8f5f38adecd2d4cda865ee9ce10e657223bc35b`, 4.06 GB; ~~kept at `~/play/`~~ DELETED 2026-11-17 evening, owner: "might as well get rid of that too" - download it again and check the sha before rebuilding any file below): `llama-quantize <bf16> <f16> F16` (37 weight tensors to F16, the 13 `dspine_*` projections stay BF16 as in every other file), then `llama-dspine-fold` with the ud target. Checked against the source: 103,745 of 1.98e9 values differ (bf16 values under the f16 subnormal range, 560 flushed to zero), no overflow, max |w| 5.75 - these are the trained weights. Checked against the pick file: the fold table, the `dspine_*` projections and every norm are bit-identical, so the two files differ in the 37 quantized tensors only (26 `Q4_0_SOA` + 11 `Q4_0`, 1.06 GiB, against 3.8 GiB of F16). The pick file is Q4_K_M requantized to pure Q4_0 (`drafter-quant-routing.md`); the published Q4_K_M ran as a third arm.

**The measurement.** `run-session.sh`, ud, prod `092711741` (binary 11-13 08:18), pinned depth (`ARMS=d7` / `d15`), `LV=5`, one pass per arm, only `PICK_DRAFTER` differs. TAGs `drafterf16-nov16-{q40,f16,q4km}` (pilot10, Turbo4), `drafterf16-nov16-edit11-{q40,f16}` (edit11, Turbo4), `drafterf16-nov16-kvf16-{q40,f16}` (pilot10, `KV=f16 CTX=49152`). Read with `perf/drafter-pair.py <depth> q40=<TAG> f16=<TAG>`. The server logs are on the offload share since 2026-11-17 (owner: "why not compress and offload the logs?"): `/Volumes/offload/play-archive/kvquant-experiments/drafterf16-nov16/`, one `.server.log.zst` per arm (363 MiB -> 19 MiB, sha256 in `MANIFEST.txt`) beside a copy of each `.json`; the tool reads them in place with `OUT=<that directory>` (same output as from the local logs, checked before they were removed). The `.json` / `.txt` files are also still in `kvquant-experiments/results`.

A pinned depth does not pin the text across drafter files (below), so the paired number is taken on the tokens both arms committed before their texts part in a turn - same tokens at the same positions, rounds counted by their start position, interval from a bootstrap over 128-token blocks:

| session, KV, depth | generated, Q4_0 / F16 | paired tokens | turns with one text | Q4_0 pick | F16 | delta | 95% |
|---|--:|--:|--:|--:|--:|--:|---|
| edit11, Turbo4, 7 | 22,253 / 22,253 | 22,207 | 46 / 46 | 5.231 | 5.260 | +0.54% | -0.26 .. +1.35% |
| pilot10, f16 KV, 15 | 16,358 / 16,345 | 13,643 | 34 / 37 | 5.327 | 5.346 | +0.35% | -0.89 .. +1.67% |
| pilot10, Turbo4, 7 | 15,247 / 15,604 | 3,672 | 18 / 37 | 4.844 | 4.883 | +0.80% | -1.50 .. +3.18% |
| pilot10, Turbo4, 15 | 17,055 / 16,466 | 2,903 | 16 / 37 | 5.841 | 6.023 | +3.11% | +0.58 .. +5.81% |
| edit11, Turbo4, 15 | 21,921 / 21,921 | 21,875 | 46 / 46 | 7.002 | 7.088 | +1.23% | +0.16 .. +2.33% |
| **pooled** | 92,834 / 92,589 | 64,300 | | | | **+0.82%** | +0.28 .. +1.38% |

(generated = tokens each arm produced over the whole session, 46 turns of edit11 or 37 of pilot10; paired = those of them, less the first token of each turn, that both arms committed before their texts parted; the last four columns are committed per round on the paired tokens. The pooled row is one bootstrap over all 594 blocks, 11,185 rounds against 11,094 - the cells share text across depths and KV types, so its interval is a little narrow.) The +3.1% of the 2.9K-token row did not repeat on 13.6K tokens of the same session at the same depth. The editing session at depth 15 is the one cell that stands on its own: its gain is spread thin over thinking and prose (5.80 -> 5.88, 5.39 -> 5.50 on the whole session), not in the deep code rounds (tool calls 13.23 -> 13.28). Conditional acceptance by position, Q4_0 / F16: edit11 depth 7 `88 86 87 86 89 89 91` / `88 86 86 86 89 89 90`; edit11 depth 15 `87 84 84 86 88 88 88 91 90 92 93 93 94 95 95` / `87 84 85 86 88 88 88 91 91 92 93 93 95 95 94`; pilot10 f16 KV depth 15 `82 76 81 82 82 83 84 82 83 88 88 85 90 91 89` / `81 77 81 82 82 83 86 83 85 87 87 85 90 88 89`. The published Q4_K_M against the pick file (pilot10, Turbo4, depth 7, 2,652 paired tokens): 5.090 / 5.090, +0.00% (-2.4 .. +2.6%).

**The published BF16 file as it is (2026-11-17, owner: "for completeness, we should run it with the 'pristine' BF16 as well, but any substantial difference would be very unexpected").** `llama-dspine-fold` on the BF16 GGUF directly, no conversion (all 50 weight tensors BF16); edit11, Turbo4, depths 7 and 15, TAG `drafterf16-nov17-edit11-bf16`, against the Nov 16 arms (same commit and binary). One text on 46 / 46 turns at both depths again:

| edit11, Turbo4 | generated | paired tokens | rounds Q4_0 / F16 / BF16 | BF16 against Q4_0 | 95% | BF16 against F16 | 95% |
|---|--:|--:|--:|--:|---|--:|---|
| depth 7 | 22,253 each | 22,207 | 4,245 / 4,222 / 4,225 | +0.47% | -0.33 .. +1.28% | -0.07% | -0.20 .. +0.04% |
| depth 15 | 21,921 each | 21,875 | 3,124 / 3,086 / 3,084 | +1.30% | +0.21 .. +2.35% | +0.06% | -0.07 .. +0.24% |

Two or three rounds apart in three to four thousand: the 103,745 values the F16 conversion moved do nothing, as expected. Draft call 22.95 ms at depth 7 and 32.98 at depth 15 (F16: 23.50 / 31.96), 32.36 and 28.71 t/s (F16 31.65 / 28.41, Q4_0 33.34 / 29.25; the BF16 arms ran a day later).

**The cost.** `spec-prof draft_call` per round: depth 7 14.4 ms (Q4_0) / 17.4 (Q4_K_M) / 23.5 (F16), depth 15 22.0 / 32.0-32.1. Round from decode s / rounds: 158.3 -> 167.2 ms (pilot10 depth 7), 155.6 -> 164.7 (edit11 depth 7), 241.1 -> 251.5 (pilot10 f16 KV depth 15), 236.5 -> 246.3 (edit11 depth 15). On the pairs with one text: 33.34 -> 31.65 t/s (edit11 depth 7, -5.1%), 29.25 -> 28.41 (edit11 depth 15, -2.9%), 21.94 -> 21.05 (pilot10 f16 KV depth 15, -4.1%). The round grows 4-6% for 0.8% more tokens. The F16 drafter was not tuned (its weights run the f16 matmul routes as they are); break-even needs its draft call within ~1.3 ms of the Q4_0 file's (0.8% of a 160 ms round) while reading 3.6x the bytes.

**Reading.** Acceptance at 44-53% on thinking and prose is the drafter model and what it is given (five layers on features of a 4-bit target), not rounding in its own weights: 4.5 bits and 16 bits propose the same tokens to within a percent. A clean BF16 -> Q4_0 quantization of the drafter (item 3 of `drafter-quant-routing.md`, now possible from the BF16 file) has at most that 0.8% to recover at no round cost - the one cheap thing left here, not built. Not measured: the q4 line, the controller arm, a BF16 TARGET (the card's setting - the drafter was trained on bf16 features; that would be the next place to look for acceptance, and a 27B bf16 target does not fit this machine's 48 GiB).

**A pinned depth does not pin the text across drafter files.** pilot10 on Turbo4: the F16 and Q4_0 arms part on 19 of 37 turns at depth 7 (21 for Q4_K_M, 21 at depth 15), typically 10-100 tokens into the turn (a line number in a tool call, ` lines` / ` the`). The same session with an f16 KV cache: 3 of 37. edit11 on Turbo4: 0 of 46 at depth 7 and 0 of 46 at depth 15, with different round boundaries on 37 of the 46 at depth 7. The whole-session number on each arm's own text is then worthless for a 1% question: Q4_K_M reads -3.8% against Q4_0 there and +0.0% on the paired tokens; F16 -2.2% and +0.8%. Not explained here. In 5 of the 19 the two arms had identical round boundaries inside the turn up to the parting token, so the difference came in with the turn's history (the cache a turn starts from was written by the previous turns' verify rounds, whose boundaries depend on the drafter) - consistent with the known Turbo4 controller-arm forks, but no margin was measured at any parting token and nothing says why edit11 holds. Open.

## The Q4_0 drafter quantized in one step, and where the drafter's round time goes (2026-11-17)

**A single-step Q4_0 file is level with the pick file** (owner: "Whats unclean about the Q4_0 drafter we have now?", then "Yeah, build it and run the editing session"). The pick file is the published Q4_K_M requantized to Q4_0; `~/play/Qwen3.8-27B-DSpine-b16-pureQ4_0-fromBF16-SOA-V1-FOLD-UD.gguf` (DELETED 2026-11-17 on the owner's order with the line closed; about a minute to rebuild once the BF16 source is downloaded again) is the same recipe from the BF16 source (`llama-quantize --pure <bf16> <out> Q4_0`, `llama-gguf-repack --verify --exclude 'dspine_'`, `llama-dspine-fold`; same size, same tensor types). Weight error against BF16, relative RMS over the first 4.2M values of each of the 37 quantized tensors: **8.75% in one step, 10.90% for the pick file (1.25x; 1.15-1.28x by tensor kind)** - the two roundings add about in quadrature (6.5% from the Q4_K_M step). Acceptance, edit11, Turbo4, TAG `drafterf16-nov17-edit11-q40bf` against the Nov 16 pick-file arms:

| depth | generated, pick / one step | paired tokens | turns with one text | rounds, pick / one step | delta | 95% |
|---|--:|--:|--:|--:|--:|---|
| 7 | 22,253 / 22,253 | 22,207 | 46 / 46 | 4,245 / 4,250 | -0.12% | -1.01 .. +0.78% |
| 15 | 21,921 / 21,914 | 15,936 | 41 / 46 | 2,510 / 2,512 | -0.08% | -1.33 .. +1.20% |

Accepted over drafted at depth 7: 59.8% (pick) / 59.7% (one step) / 60.1% (BF16). Nothing to adopt: a quarter less weight error does not show, consistent with all of it being worth 0.8%. The depth-15 arm is the first edit11 run whose text parted from another drafter's (5 turns; on its own text it reads -4.6%), so "edit11 holds one text" is not a rule. The owner used the machine during these two runs: the counts do not depend on load, the arm's timings are not quoted.

**Where the drafter's time goes** (owner: "find out what the drafter round time is and how it's distributed"). `run-w8-decomp.sh`, `LINES="ud q4" DEPTHS="7 3" STEPS="anchor metalprof metalgroups"`, TAG `drafter-round-nov17`, prod `247456561` (binary 11-13 08:18), the pick's drafter, benchprompt (8.3K tokens, thinking off, the drafter window full), Turbo4, 300 tokens, an idle machine. The round, unprofiled (`anchor`):

| line, depth | round ms | verify (`dec_syn_tg`) | drafter (`draft_call`) | drafter share | of it: lattice sync (the GPU wait) | noise decode (encode + submit) |
|---|--:|--:|--:|--:|--:|--:|
| ud, 3 | 95.7 | 84.5 | 11.1 | 11.6% | 10.43 | 0.67 |
| ud, 7 | 141.1 | 126.8 | 14.3 | 10.1% | 13.44 | 0.79 |
| q4, 3 | 85.6 | 75.8 | 9.8 | 11.4% | 9.12 | 0.67 |
| q4, 7 | 113.6 | 101.1 | 12.5 | 11.0% | 11.68 | 0.75 |

(outside `draft_call`, per round: feature encode 0.06 ms + inject and sync 0.15-0.18 ms.) The drafter's GPU time by component, `GGML_METAL_PROFILE=1` (one encoder per op, so serialized: the parts sum to 12-22% more than the wall above), ms per round, read with `perf/drafter-ops.py`:

| component | ops per round | ud, 3 | ud, 7 | q4, 3 | q4, 7 |
|---|--:|--:|--:|--:|--:|
| output head (the TARGET's `output.weight`, 248,320 rows) | 1 | 4.35 (37%) | 5.46 (35%) | 2.97 (28%) | 3.71 (26%) |
| ffn up / gate / down | 15 | 3.22 | 4.54 | 3.28 | 4.41 |
| attention q / k / v / o | 31 | 1.40 | 2.32 | 1.40 | 2.34 |
| attention over the 8448-key window | 5 | 0.83 | 1.26 | 0.84 | 1.26 |
| `fc` (feature fusion, 25600 -> 5120) | 1 | 0.36 | 0.47 | 0.36 | 0.46 |
| bridge projections (BF16) | 25 | 0.49 | 0.63 | 0.49 | 0.62 |
| top-k | 1 | 0.08 | 0.13 | 0.08 | 0.13 |
| small ops | 186 | 1.00 | 1.03 | 1.32 | 1.30 |
| **sum (serialized)** | | **11.72** | **15.82** | **10.74** | **14.22** |

- **The head is the largest item and it is the target's.** The drafter file has no head (the owner: "I'm pretty sure we didn't keep a Q6_K head in the dflash2 drafter" - neither drafter file ever carried one); the graph takes `model_other->output` unless the drafter file has its own `output.weight` (`dflash.cpp`, "lm_head from the target model"). On ud that is the Q6_K SoA head, 1.05 GB per call; on q4 the Q4_0 SoA head, 0.72 GB. **The whole ud - q4 difference in drafter time is that one matmul** (5.46 - 3.71 = 1.75 ms serialized, 13.44 - 11.68 = 1.76 ms of wall at depth 7). The target runs its own head pass as well (ud 5.6 ms): a ud round reads the Q6_K head twice, ~11 ms of 141.
- **At depth 3 the drafter's large matmuls sit on the byte floor** (group walls, `GGML_METAL_PROFILE=2`: head 241-243 GB/s = 0.96-0.97 of the 252 GB/s floor, ffn 226-244 GB/s); at depth 7 they run at 0.74-0.77 of it (head 192-195 GB/s, ffn 167-186). The head's group holds nothing else: its wall is its serialized time.
- The body (ffn + attention projections + `fc`) is 43-51% of the sum, the 186 small ops 7-12%, the bridge 4%.
- Once per cold prompt, not per round: injecting the 8.3K-token context into the drafter window, 600-670 ms serialized (16 batches of 512 through `fc` and the k/v projections).
- **Not built, owner's area** (`drafter-graph-count.md` item 5 said the same of DFlash2 at ~30%): a cheaper head on the drafter side. The loader already takes a drafter-file `output.weight`; a Q4_0 SoA head there would put ud's drafter at q4's head cost (-1.75 ms per depth-7 round, -1.4 ms per depth-3 round, 1.2-1.4% of the round) for 0.72 GB more memory and an acceptance question nobody has measured (q4 runs exactly that pairing today: Q4_0 head, ud fold table). A reduced draft vocabulary (`d2t`) exists for DFlash files; the DSpine loader refuses it.
