---
name: metal-divergence-hunt
description: Localize a wrong-output, NaN, zero-acceptance or GPU-hang defect in the fork's Metal backend to the node and the code gate behind it, without a commit bisect - a known-good anchor build under the current pick, pick-flag stripping, single-slot shape probes, op-level matmul dumps, the per-node activation-trace diff, and the sync guard for hangs. Use when a sha moves, drafts collapse, text goes garbage, or a server hangs the GPU under a configuration a one-slot mint never exercised (several slots, unusual batch shapes, a new KV type or file), or when "which kernel is wrong" has to be proven rather than guessed.
---

# Hunt a divergence in the Metal backend

The method that took the 2026-09-23 multi-slot defect from "speculation at 3 slots hangs the GPU
or emits garbage" to one wrong gate in `ggml-metal-ops.cpp` in an afternoon, with about forty
40-second trials and no commit bisect. Numbers and the full trial table: `perf/slot-mix.md`
("Resolution"). Each step below answers one question; stop as soon as the answer names the code.

Assume a fork checkout as cwd; the harness is `perf/run-slot-mix.sh` (multi-slot) or
`perf/run-prod-pick.sh` (single slot), both source `perf/pick.sh` and must run under **bash**.

## Step 0 - Make the machine and the symptom trustworthy

- `ps -axo pid,stat,command | grep llama-server`: a pid in state `E` holds GPU memory and a
  wedged context - reboot before any GPU trial. A killed server that is NOT `E` has released
  everything (SIGTERM may be ignored for 30 s; SIGKILL frees it; check `ioreg -r -c
  AGXAccelerator -d 1 | grep 'Alloc system memory'`).
- Arm the sync guard: `GGML_METAL_SYNC_TIMEOUT=12` (the harness's `SYNC_TIMEOUT`). A hung
  command buffer stalls WindowServer too and launchd kills the login session after 40 s; the
  guard dumps the graph in flight and SIGKILLs the server first. Fresh `PORT` per trial.
- Make garbage visible: `GGML_TOPK_STREAM=0` (the streaming top-k turns garbage drafter logits
  into `Invalid input batch` rejections - a symptom of a symptom); record each stream's TEXT,
  not only its sha (`slot-mix-driver.py` writes `text`). Sixteen tokens in sixteen characters,
  a repeated syllable, or a first token that is `,` on every slot is garbage; a first-token
  flip on `01-code-explain` alone is the known tie, not a bug (check the top-2 margin first).
- Determinism: rerun the reproducer; then `GGML_METAL_CONCURRENCY_DISABLE=1`. Same shas =
  deterministic, not a race - the rest of this skill applies. Shas that move between runs =
  the race skills (`perf/small-op-fusion.md`, the alias guard) instead.
- `GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1` and equal-vs-unequal prompt lengths change the graph's
  memory layout: a symptom that flips between garbage and a hang under them is a bad ADDRESS
  (an unreserved scratch, an over-read), not arithmetic.

## Step 1 - Find a good anchor under the CURRENT pick

Build an older prod commit in its own worktree and run it under today's pick env and prompts:
`BIN=<old tree>/build/bin bash perf/run-slot-mix.sh ...` (the old tree has no `pick.sh`; the
harness takes this tree's). A clean anchor turns a "bug" into a "regression with a date" and
bounds every later step. The Sep 6 build (0623a06a5) was clean; the Sep 9 build hung.

Do NOT reach for `git bisect run` next: its steps run guard-less builds, one hang costs 30
minutes, and the answer it gives (a merge commit) is coarser than Step 2's (a flag). Keep it
as the last resort, with a watchdog step (build, wait for the GPU to be idle, 300 s limit,
`exit 125` on timeout) - the pattern is in `perf/slot-mix.md`.

## Step 2 - Strip the pick one flag at a time

`UNSET_ENV="GGML_MM_F16B ..." bash perf/run-slot-mix.sh ...` drops names from the pick env.
Presence-based flags cannot be turned off with `=0` (README trap 2026-09-02), so unsetting is
the only clean A/B. Strip the whole group of suspects first (the flags that landed after the
anchor date, or that route the ops the symptom implicates), then one at a time. Read the
result on the TEXT: a flag whose removal changes the shas but keeps the garbage is numerics
noise (acc-half), not the cause; the cause is the one whose removal restores the anchor's shas.

### Step 2b - A new lever ships with one kill switch per layer it touches

A lever that adds a graph input AND a kernel path (the per-stream KV extent, 2026-09-24: an I32
input on the FA op, kernels that stop at it) gets two env switches before its first run: one
that leaves the graph exactly as it was (`LLAMA_ATTN_KV_LEN=0`, the input is not created) and
one that keeps the graph but makes the kernels ignore it (`GGML_FA_KVLEN=0`). When the first
smoke moved every sha, the kernel switch alone restored the reference: the graph change was
harmless, the kernels read an UNSET buffer - `llm_graph_input_mem_hybrid::set_input` sets the
attention inputs itself instead of delegating to `llm_graph_input_attn_kv::set_input`, so a new
attention input has to be set in BOTH (a `-lv 5` DEBUG line in the setter, grep count 0, named
it). One run split the hypothesis space; without the switches it is a bisect of the lever.

### Step 2c - A mix-phase sha only counts when it recurs

`run-slot-mix.sh`'s mix phase composes each round from whichever executors' next requests have
landed, so its ubatch sequence (and with it the width class each marginal text is verified
under) is a race against the round period. At 32K the prod binary forked from its own rerun on
2 of 7 mix texts and the "new" binary matched itself three times; at 96K (slower rounds) both
matched on all 14. Compare binaries on the deterministic phases (executors alone, solo), and
read a mix fork as evidence only when it recurs on the same binary (memory `owner-race-evidence-bar`).

## Step 3 - Shape probes on one slot

Any prefill column count N can be reproduced on ONE slot with `EXTRA_ARGS="-ub N"`. If the
single-slot text is unchanged at every N the multi-slot graph produces (12, 19, 20, ...),
the kernel at that width is fine and the defect is an interaction between ops or a layout
problem. Equal-length prompts across slots (`EXEC_PROMPTS` with the same file three times)
remove the unequal-split ubatches and are the second axis.

## Step 4 - Op-level: is this matmul route wrong?

`LLAMA_MM_DUMP=<dir> LLAMA_MM_DUMP_NT=<N> LLAMA_MM_DUMP_TYPE=q4_0_soa LLAMA_MM_DUMP_N=12` dumps
the first 12 matching MUL_MAT nodes (a, b, dst) from the eval callback; run it under both
configurations and `references/mm-dump-diff.py dirA dirB`. `b` differs = the corruption
entered upstream of this op; `dst` differs with `b` equal = this route's kernel. Byte-identical
everywhere = the route is innocent, go to Step 5. (`perf/mm-dump-compare.py` is the f64
reference form for pricing one route's numerics; this is the two-route A/B.)

### Step 4b - Two routes disagree and neither is "the bug": which one is right?

A pairwise KLD between two kernel routes (0.002 here) says how far apart they are, not which one is
wrong. Answer that with a reference that is exact by construction, at two levels (per-slot-ctx.md
2026-09-24, the width-2 GQA route): (1) op level - `LLAMA_FA_DUMP=<dir>` (with `_NT`, `_NS`, `_KVMIN`
selectors for the token count, stream count and extent) dumps one FA node's inputs and output under
each route; `perf/fa-dump-ref.py` recomputes it in float64 from the dumped Turbo4 blocks and reports
each route's relative RMS from exact (old 3.4e-4, new 1.9e-4: the NEW route was the accurate one - and the
OLD route was the vec kernel, not the 8-row tile it was labelled for a whole night, see the rule below);
(2) logit level - `run-quant-kld.sh` with `REF=<the same model> REF_KV=f16` and each route as a test
arm under `KV=turbo4` (same `-b W -ub W` on both arms) gives each route's distance from the exact
cache; the direction must agree with (1). Only then is the move a numerics class with a sign, not a
defect. Do not price a decode route with the prefill-shaped KLD line (README rule).

**Name the kernel from the `fa-route:` line, never from the routing code you believe applies.** `GGML_FA_DEBUG=1`
prints one `fa-route: kernel_flash_attn_ext_...` line per new tile pipeline (device.cpp, the tile getter only): a
shape with NO line went to the vec getter (`kernel_flash_attn_ext_vec_*`), which does not print. The 2026-09-24
width-2 "old route" was written up as the 8-row tile at `gqah=1` in three documents and the pick manifest; it was
`kernel_flash_attn_ext_vec_turbo4` (`GGML_FA_VEC_MAX=3` sends ne01 < 3 there, whatever the stream count or extent),
found the next afternoon by the missing line. The gqah=1 tile is byte-identical to the GQA tile at every width
(per-slot-ctx.md Resolution). Before writing "route X vs route Y", force each route explicitly (`GGML_FA_VEC_MAX=1`,
`GGML_FA_GQA_HEADS=1`, `GGML_FA_Q16=0 GGML_FA_Q24=0`) and quote its line. Residual structure (`perf/fa-residual.py`:
cosine of `out - exact` with each single-key direction and the explicit mask-row-shift hypotheses) tells rounding
(aligned with the heaviest keys, no key index shared across heads) from an off-by-one (one key, |cos| ~ 1, every head).

## Step 5 - Node-level: the first divergent computed op

`LLAMA_TRACE_DUMP=<dir> LLAMA_TRACE_MAX_MB=64` under both configurations (about 2 minutes per
run for a 400-token workload: the callback syncs every node), then
`references/trace-nodediff.py dirA dirB [first_graph] [last_graph]`. Rules the tool encodes:

- skip VIEW/RESHAPE/TRANSPOSE/PERMUTE: they hash memory nobody wrote yet, which differs
  between layouts (the first false alarm of the hunt);
- skip GATED_DELTA_NET outputs by default: the tensor carries unwritten padding behind the
  state and kept-input regions, so its hash differs while every consumer view is identical
  (the second false alarm); `NODEDIFF_SKIP_OPS=` to include it;
- `graphs.tsv` tells which graph is which (n_tokens, n_seqs, seq ids, positions): read the
  prefill graphs of the failing request, not the warm-up.

The first differing computed op is the victim. The culprit is usually the op right BEFORE it
in encode order whose writes are not part of any node - a scratch behind dst, a twin, a
fused kernel's carry - and the `data` column of the idx gives the addresses to check. Then
open the two places that decide such a route: the alloc-size query
(`ggml_metal_op_mul_mat_extra_src1f16` via `ggml-metal.cpp` `get_alloc_size`) and the encode
route (`ggml_metal_op_mul_mat` / `_impl`), and check they see the SAME tensor shape.

## Step 6 - Reading a hang

The guard dump lists every node of the graph in flight and each command buffer's status. A
buffer that is `scheduled` with GPU start 0.000 while the GPU is cool and idle never launched:
that is a bad address the driver refused (an unreserved scratch reaching unmapped memory, an
over-read), not a spinning kernel. Hundreds of zero-row nodes (`GET_ROWS ne=[.., 0]`, the
replay tensors at n_rep = 0) are normal and skipped by the encoder. A live hung process (no
guard) sits in `waitUntilCompleted` (`sample <pid>`), still answers `/health`, and reads 100%
Device Utilization - treat it as a specimen, not an emergency, unless it goes to state `E`.

## The rule that came out of it

**A route that takes scratch behind dst must be decided by ONE function, on the same
(folded) shape, at alloc time and at encode time.** The mv side learned it on 2026-09-04
(7415209e2: the [K,1,S] fold and the f16-y scratch); the mm side on 2026-09-23 (6ed433a2f: the
[K,T,S] fold and the GGML_MM_F16B scratch). Single-sequence graphs never fold, so a one-slot
mint cannot see this class: every gate of a scratch-taking route needs a multi-slot arm.

It happened a third time on 2026-11-12 (split-K partials, `perf/splitk-single-op.md` section 10): the branch was priced and
parked on one-slot gates only, and the first multi-slot run after the merge gave garbage on ud and a hang on q4. What made
the hunt ten minutes instead of an afternoon, and what to check when adding such a route:

- **Read the guard's graph dump for a 3D `src1` first.** `grep MUL_MAT` on the dump: a row like
  `src0=q4_0_soa[6144 5120] src1=f32[6144 3 2 1]` is a folded op. Then compare what the alloc query does with the graph's
  3D node against what the encoder does with the fold (`ggml_metal_op_mul_mat` passes `&dstf` to `_impl`).
- **An encode-side assert on the alloc query proves nothing.** `assert(extra_xxx(op) != 0)` inside `_impl` asks about the
  fold - the encoder's own view - and passes by construction; release builds drop it anyway. The alloc query itself must
  fold (`ggml_metal_mul_mat_soa_folds` / `ggml_metal_mul_mat_fold`), as `ggml_metal_op_mul_mat_extra_src1f16` does.
- **The multi-slot gate goes in the take-up list of any parked kernel route**, next to the kernel suite and the pinned
  round, and it runs BEFORE the mint (the mint's multi-slot arm would have caught it an hour later, mid-mint).
- **A gate must fail on missing rows.** `run-vision-multislot.sh` printed PASS over zero concurrent rows while the q4
  server was hung (no sync guard in that harness, 1800 s driver timeout per phase). Both fixed 2026-11-12; when a gate
  takes an hour that normally takes five minutes, read its results file before its verdict.
- The process does not crash: no CPU thread touches the bad address. The symptom is garbage (the scratch landed on live
  tensors) or a never-launched command buffer (past the buffer), per line and per layout - the two lines showed one each.

## After the fix

Gate the configurations that showed each symptom (unequal prompts, equal prompts, the KV type
that hung, the full pick with the controller and top-k on, and one slot as the unchanged
control), write the resolution at the TOP of the perf note with the evidence table and strike
the stale status, add the arm to the mint, and update this skill.

## NaN from a value-range overflow, not a race or an address (2026-10-05, antares-1b)

A deterministic NaN at `-ub > 8` that is clean at `-ub 1` and on CPU (BLAS) is a range overflow in a prefill tile, not a
layout defect - skip Steps 1-3. Recipe that named it in four runs: `llama-eval-callback` (prints every node; the first
`sum = nan` / `inf` row is the victim, e.g. `ffn_out-4` row 0 = BOS), then `LLAMA_MM_DUMP=<dir> LLAMA_MM_DUMP_TYPE=f16
LLAMA_MM_DUMP_NT=<prompt tokens> LLAMA_MM_DUMP_N=<index+1>` for the full a/b/dst, max |b| per node, and a float64
recompute of the failing row with b exact and with b rounded to half. Here b held -150129 (a massive activation)
and `kernel_mul_mm` stages b as `S1 = half` for f16/q8_0 (bfloat for bf16, which is why bf16 survives). Fix and
numbers: `exp/mm-token-scale`. Two traps: test-backend-ops cannot judge an f16-weight overflow case, because the CPU
reference casts the activations to half as well and overflows itself (use q8_0 cases, whose CPU path quantizes per
block); and the decode-side mv_ext f16y path (widths 2-8) casts the same way, but only for weights at or above its
size gate (`ne00*ne01 >= 16M` elements for q8_0 and the other `is_t4` types, 8M otherwise): antares-1b's 8.4M layer
matrices stay f32 and decode clean, a 4096x4096 q8_0 amax case fails at widths 2/4/8. Check the gate before calling a
width safe or unsafe.

## A route no pick ever ran: drop side and absorb side with different caps (2026-11-11, `GGML_SSM_CONV_WB`)

A new drafter (DSpine, block 16) drove the verify width past 8 for the first time and the text changed at every
draft depth 8..15 on both lines, acceptance erratic, deterministic. Steps 0 and 2 alone named it in ten 20-second
runs: rerun = same sha; the full pick env stripped = the no-speculation text; strip by group (MM / MV / FA /
GDN+SSM / rest), then one flag at a time = `GGML_SSM_CONV_WB`. Cause: the copy side skipped every CPY matching the
conv-carry predicate, the op side absorbed at most 8 (`GGML_METAL_SSM_CONV_WB_MAX`); a conv carries verify rows + 1
copies, so the ninth slot was never written (fix `d9006a401` on `exp/dspine`, on prod as `7d72a559c`: the copy side counts the same way).

- **The reference for a spec defect is the no-speculation text of the same prompt, and "strip everything" is the
  first trial, before any group.** If the bare env reproduces the reference, the cause is a flag and Step 1 (an
  anchor build) is not needed.
- **A fusion that drops nodes on one side and absorbs up to N on the other needs the count on BOTH sides.** The
  skill's rule for scratch routes ("one function, same shape, alloc and encode") has this sibling: one predicate is
  not enough when the absorbing side has a cap. Grep the other absorbers for a `< MAX` in the op-side loop that the
  drop side does not repeat before trusting a width the mints never ran.
- **Any width, depth or slot count above what the mint exercises is unverified, not just slow.** README's "Depth
  must stay <= 7" recorded the cost and missed that the output was wrong. When a new model or flag lifts a clamp,
  the first run is a sha ladder against the no-speculation text across the newly reachable range.
- A single-request harness for this kind of ladder (one server, one prompt, f16 KV, `UNSET_ENV` / `NOENV`, depth 0 =
  no speculation) is ~40 lines over `pick.sh`; `run-prod-pick.sh` prefills the 8K benchprompt per arm, which is a
  minute per trial where 15 seconds do.

## A diagnostic mode can drop work itself: the per-op profiler past 2048 ops (2026-11-12)

The width-16 census's `GGML_METAL_PROFILE=1` arm generated garbage ("does not match the expected Content-only format",
0.3% acceptance on ud) while the unprofiled run and `GGML_METAL_PROFILE=2` gave the recorded text. The profiler's loop
ended the ENCODING of a command buffer when its 4096-sample buffer was full (2048 ops): the rest of the range never
ran. Width 16 passes that (one conv-carry copy per row and conv); no pick width does. Fixed on `exp/dspine`
(`7f68bd448`, chained sample buffers), NOT on prod as of this entry.

- **Before trusting a profile, check the profiled run's sha and acceptance against the unprofiled anchor** - the
  harness prints both on adjacent lines (`run-w8-decomp.sh`); a profile of a run that computed something else is not
  a profile of the round.
- The isolation that named it: bare env + the profiler = garbage, bare env alone = the reference, pick env + the
  profiler on a short prompt = the reference (fewer nodes: the fusion absorbs the copies). A fault that tracks the
  NODE COUNT of a command buffer, not a flag, points at a fixed-size table in the instrument.
- The census tools split decode from prefill at 8 columns: `CENSUS_DECODE_WMAX=16` for a depth-15 drafter (on
  `exp/dspine`), or the width-16 rows are filed under prefill and "rounds" reads 3.

## A text fork inside an agent-session turn: the margin, teacher-forced (2026-11-12)

Two replays of one session turn part (a drafter-side change, a restore, a controller arm). Before any hunt, the margin at
the fork token (memory `check-logit-margin-before-hunting`): within ~0.3 log-prob it is rounding.

- Regenerating the turn with `logprobs` on a speculating server does not work: accepted tokens come back with
  `logprob 0.0` and an empty `top_logprobs` (1 of 1286 tokens had them). A no-speculation server parts from both
  texts earlier (width-1 numerics), so it never reaches the fork on its own.
- Teacher-force instead, on a NO-SPEC server under the same pick env: `POST /apply-template` with the turn's
  `messages`, `tools` and `chat_template_kwargs` (the script's effort) returns the rendered prompt ending in
  `<|im_start|>assistant\n<think>\n`; append the reasoning text up to the fork (strip the trailing space: it belongs
  to the next token) and `POST /completion` with `n_predict 1, n_probs 5`. Check `prompt_n` against the replay's
  `prompt_tokens` + the fork's token index. If the fork is in the answer, append `reasoning + "\n</think>\n\n" + content`
  (verify the join against a turn where the texts agree).
- Find the fork on `reasoning_content` and `content` separately; a diff of the dumped message finds the first
  DIFFERENT FIELD in dump order, not the first different token.
- Second witness, free: start the UNCHANGED configuration cold on that turn. If it lands on the "changed" arm's
  token, the fork follows the drafter's state, not the change (2026-11-12: evict-first, `pilot10` turn 14, 0.09 apart).

## A drafter swap is a routing change for every saved artifact (2026-11-12)

The drafter cannot change the text, so a swap looks safe to gate by shas alone. What it does change: (1) which target
layers the feature ring holds - two drafters with the same row width accept each other's saved ring silently (fixed:
the `'DFR2'` state carries the drafter's size and layers); (2) the drafter KV saved beside it; (3) prefix saves, whose
`.meta` identity now names the drafter; (4) every gate reference that depends on the acceptance pattern (the
multi-slot mixed phase, the controller arms). Before adopting a drafter: grep for what is keyed on it, run
`run-slot-save-gate.sh` (fresh / reuse / restore, and a restore of a save made by the OTHER drafter),
`run-prefix-auto-gate.sh`, and `run-multislot-gate.sh LONG=1` on both lines; isolate any moved text with the old
drafter on the SAME build before calling it the drafter's.

## The text is right and the drafts are not: an acceptance collapse (2026-11-13, `perf/ud-skinny-n16.md`)

A drafter defect never moves a sha, so no text gate sees it. Two were in prod on 2026-11-13: per-token feature rows stored in
ubatch order (wrong rows for every sequence after the first when lengths differ) and the DSpine drafter reading slot 0's cells
in ~~every mixed-size~~ a `--ctx-seq-sizes` layout with a slot under the drafter's window cells beside a larger one (4 of 201 drafts
accepted; the mint's gate printed PASS).

**State the works/fails rule as a prediction and run both sides before writing the cause down.** The first write-up said "DFlash2
has no sliding window, so it takes the other attention path" - never checked against the file, and wrong: both files declare one
(2048 against 8192) and build the same graph. The window's size decides whether the drafter cache's per-slot size list is mixed.
Two arms on the unfixed binary settled it in four minutes: the failing drafter with slots large enough to make the list uniform
(fine), the "exempt" drafter with slots small enough to make it mixed (collapsed). A fix that works does not prove the story
about why the other configuration was fine; dump the GGUF keys (`gguf-py` `GGUFReader`) and the `-lv 4` cache-size lines
(`creating SWA KV cache`, `per-stream context sizes`) instead of inferring them.

What worked in the hunt, in order:

1. **Read the accepted / drafted pair per slot, not the aggregate** (`draft_n_accepted / draft_n` in every result JSON, `draft
   acceptance` in the server log). A slot at 3% beside a slot at 80% names the axis; "the first slot is fine, the others are
   not" is a row-order or offset signature. `run-multislot-gate.sh` fails an arm under 25% since that day.
2. **Short executor-only arms** (`perf/udn16-harness/execacc.sh`: three executors, 200 tokens, 3.5 minutes): walk the layout
   (split / classes / equal classes), then the drafter (window, evict-first, the previous drafter file, the cache type), then
   one sequence alone. Identical counts across two arms that should differ (cache type f16 vs q8_0) mean the drafter is not
   reading what the arm changed.
3. **A probe that removes the suspect structure** before reading its code: clearing the drafter's size list restored
   acceptance in one run and put the defect in the drafter's packed cache.
4. **`DFLASH_TRACE=1`**: feature hashes in, lattice hash and draft ids out, per round. Equal inputs and a different first draft
   = the drafter's own graph. **`LLAMA_TRACE_DUMP`** on that one graph then names the node - but align the two dumps BY NODE
   NAME: two cache layouts build different node counts and `trace-nodediff.py` (positional) reports every node after the first
   extra input as different.
5. **`GGML_FA_DEBUG=1`** prints one `fa-route:` line per distinct pipeline even at `-lv 3`: a pipeline name without
   `_kvl=1_kvo=1` on a mixed-size cache is the whole finding.
6. When acceptance is lost on some slots only with every single op verified, suspect what differs between slots in ONE call:
   token counts (the cache's `split_equal` makes several ubatches, and anything indexed by batch position is then in another
   order) and draft block sizes (`LLAMA_SPEC_EV_BMIN=<cap>` makes every slot draft the same block: the discriminator).
7. A workaround that restores the number is not the cause. The first report of the -14% stopped at "a cap the controller can
   verify reads +12%"; the cause was a defect that also cost the pick's own two-slot arm 6%.


## An abort or a quiet state error that needs two slots in one batch (2026-12-07, fork issues #1-#3)

Three defects in one hunt, none reachable with one slot, none seen by the multi-slot gate (split mode, depth 1, 16 tokens).
What worked, in order:

1. **Read the launch line of the failing server before the code.** `n_slots = ..., kv_unified = ...` in the log: a launch
   without `-np` is 4 slots on a UNIFIED KV cache, where a multi-slot batch is one ubatch (`split_simple`); every gate and
   mint is split mode (`split_equal`). Issue #1 lived only there.
2. **Turn "it happened once in 43 minutes" into a batch shape.** The last slot lines give it: which slot was how many
   tokens from the end of its prompt (the server ends every prompt with a 4-token batch) or of `max_tokens` (`n_remaining()
   - 1` caps the draft depth, so the last 3 tokens of a stream draft a shorter block), and which slot had a rollback
   pending. Check the arithmetic against the timestamps of the report before believing the cause.
3. **Reproduce at the library level, not through the server**: two sequences, one decode of the shape, a `(tokens of the
   other seq, tokens rolled back)` matrix. The tiny generated models (`build/bin/test-llama-archs -o <dir>`,
   `qwen35-dense.gguf`) run an assert-class defect in a second. They are useless for a wrong-VALUE defect unless you compare
   the recurrent state blob (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) with a relative tolerance: their logits move by 1 ulp for
   a wrong token. Always include a one-changed-token arm to prove the comparison can see anything.
4. **On the real model, single-factor control arms** (`perf/rs-arms.cpp`): one reference batch, then arms that each add
   ONE thing (split, second seq in the ubatch, rollback alone, cells swapped). Route noise on the ud pick is max |dlogit|
   ~0.1 / KL ~1e-4, one wrong token 2.6 / 1e-1; a defect that is "a little wrong" (KL 1e-2, different every run = a race)
   sits between and is only visible against the controls. One context alive at a time: four 27B contexts run the GPU out
   of memory and everything after the first OOM line is garbage.
5. Then Step 2 (flag stripping) on the one arm that is off. `LLAMA_RS_VIEW=0` (gather instead of the in-place state view),
   `GGML_GDN_FUSE_WB` unset and `LLAMA_GDN_REPLAY=0` are the three kill switches of the recurrent-state path.

The rule: an in-place read beside a fused write-back is safe only when every reader reads rows it alone writes.
"Consecutive rows" is not that condition.
