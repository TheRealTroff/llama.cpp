# perf/ - start here

Small-batch Metal decode and speculative-decoding work on Qwen3.8-27B, M4 Pro (20-core
GPU, 273 GB/s), macOS 27.3 (26C62) + Xcode 27.3 / Metal Toolchain 27C47 since 2026-12-15 (27.2.1 + Xcode 27.2 / 27B47
from 2026-11-10, 26.5.2 before that; the OS history is in `kernel-census.md`).

**Prediction experiments:** [prediction-lab.md](prediction-lab.md) defines a bounded calibration, frozen prediction, and held-out measurement workflow. The [October 27 pilot](prediction-pilot-oct27.md) rejected additive and proportional models for the combined cache/allocation probe; graph transfer is prepared separately.

**Ranked history of what moved single-stream decode: `what-moved-the-needle.md`**
(2026-09-05). Read it before proposing a lever - it lists what paid, what was closed, and
the two decisions that mattered as much as the kernels.

## Workspace state since 2026-12-24: the ud line on disk, the rest on offload

Owner 2026-12-24: "Realistically, what we're going to get going forward on qwen3.8-27b is going to be bug fixes",
then "Let's keep the UD line. The performance difference just isn't big enough. That said, archive the model files for
the q4 line so we can launch them if we want to." Nothing in either pick changed; this is where things are.

- **The q4 weights are not on local disk.** `Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf` (14.3 GiB) is at
  `/Volumes/offload/play-archive/models/` with its `.sha256`. Before `perf/serve.sh q4`, a `LINE=q4` arm or a q4 mint:
  `cp /Volumes/offload/play-archive/models/Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf ~/play/` (about 10-20 min over WiFi),
  then check the sha256. The ud weights, the DSpine drafter (both lines) and the projector stayed
  local; a verified copy of each is in the same offload directory. The DFlash2 drafter (the drafter before DSpine) is
  there too and was removed locally.
  **Trap: several harnesses still default to q4** (`run-prod-pick.sh` `LINE=q4`, `run-specev-replay-gate.sh`
  `PICK_LINES=q4`): pass `LINE=ud` / `PICK_LINES=ud`, or the server dies on a missing model file.
- **Experiment output is on offload.** `~/play/kvquant-experiments/results`, `census`, `profiles` and the harness slot
  saves `slots/ud-200k*` and `slots/ud-8k*` (26 GiB) are in
  `/Volumes/offload/play-archive/kvquant-experiments/cleanup-dec24/` as `results.tar.zst`, `census.tar.zst`,
  `profiles.tar.zst` and `slots-harness.tar.zst` (11.3 GiB), paths relative to `kvquant-experiments/`. Beside each:
  `<name>.files.txt`, the `tar -tv` listing - grep it before unpacking anything - and `MANIFEST.txt` (sha256, entry
  counts). Every `kvquant-experiments/results/...`, `census/...` or `profiles/...` path a note cites from before this
  date is in there. Restore one directory:
  `cd ~/play/kvquant-experiments && zstd -dc /Volumes/offload/play-archive/kvquant-experiments/cleanup-dec24/results.tar.zst | tar -xf - results/<dir>`.
  The three directories exist locally, empty, and the harnesses write new output into them as before. `data/` (prompts,
  chat renders, agent prompts), `logs/`, `slots/serve-ud` and the loose scripts stayed local (`slots/serve-q4` was deleted, no copy: the server
  makes prefix saves again); the
  scripts the notes cite are also in the tree at `perf/kvquant-experiments/`.
- **Every local branch is on the fork** (`TheRealTroff/llama.cpp`), parked and refuted experiments included. The five
  side worktrees were removed, branches kept; `exp/turbo4-fa-accuracy` now carries its 2026-09-08 working tree
  (`8268ffe81`: the float-centroid Turbo4 attention forms, the FP64 accuracy harness, `perf/turbo4-fa-accuracy.md`),
  which had never been committed. Two trees remain: `~/play/llama.cpp` (it holds the `.git` directory of every worktree
  - never delete it) and `~/play/llama.cpp-prod`. Resume an experiment with
  `git -C ~/play/llama.cpp-prod worktree add ../llama.cpp-<name> exp/<name>`.
- **Merged the same day** (owner): the six `exp/m4-*` branches of the Oct 27-29 prediction campaign (notes, probes and
  harnesses under `perf/`, no source file: `dependent-loads.md`, `prediction-lab.md`, `metal-measurement.md`,
  `skinny-footprint-oct28.md`, `skinny-prefetch-study.md` / `-results.md`, `skinny-pingpong.md`,
  `prefetch-window-results.md`; the conclusions are in `kernel-perf-model.md`) and `exp/prefix-refresh`
  (`prefix-slot-saves.md`, last section). Every other experiment branch stays parked on the fork, `exp/mm-token-scale`
  (the antares-1b f16 overflow fix) included.

## Only one build is the right build

**`/Users/troff/play/llama.cpp-prod/build`.** It is now the only llama.cpp build directory
under `~/play`, and it should stay that way.

On 2026-08-22 there were four others - `llama.cpp/build`, `build-perf`, `build-metal` and
`build2` - each with a runnable `llama-bench` and `test-backend-ops` built from
`metal-mv-wideload`, 85 commits behind prod, two of them from June. They were deleted.
A stale build fails the same silent way a forgotten env flag does: the binary runs, the
numbers look plausible, and they are wrong.

**A Metal compile error does not fail the build.** `cmake --build` returns 0 with a broken
shader in the embedded library, and you find out at run time as `ggml_metal_init: error: failed
to initialize the Metal library`, which `test-backend-ops` then reports as a null backend. To see
the actual error, compile the generated source by hand:
`xcrun -sdk macosx metal -O3 -std=metal3.0 -I ggml/src -I ggml/src/ggml-metal -c
build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed.metal -o /tmp/x.air` (2026-08-24).

The `run-*.sh` harnesses are safe because they hardcode the prod path. **Ad-hoc commands
are not** - `./build/bin/...` means whatever directory you happen to be in. Rebuild after
switching branches in a worktree, too: a stale binary from another branch is the same trap
one level down, and it bit the `GGML_MV_EXT_V2` work on 2026-08-22.

## The prod pick

**2026-12-15 (owner: "macOS update, how does our GPU tool chain look?", then "I'll let you run those"): macOS 27.2.1 -> 27.3
(26C62) and Xcode 27.2 -> 27.3 (27C47, Metal Toolchain 27C47, metal 32023.928). No pick change, no manifest change, no rebuild
(prod `cc8534bce`, binary 12-08 10:50): the gate for the 27.3 OS shader compiler, and the first mint on a binary that carries
the Nov 13 ud merge and the Dec 8 fixes. Mint `prodpick-dec15-os273-{ud,q4}` (10:29-11:42, a throwaway warm-up pair per line
first, `osupd-dec15-warm-*`), against `prodpick-nov12-dspine-ks8-*`: ud 14/14 shas equal; q4 13/14 equal, and the 14th
(turbo4-n3-600-r2) is the other text of that controller arm's Nov 12 pair (`61c00439a03a` x2 today, `61c00439a03a` /
`f1fb571522e4` then); 0 `fuse-alias` hits in every log; multi-slot split + classes PASS (short + long extents), vision one-slot
+ multi-slot PASS, both lines. The Nov 12 shas stay the records.** t/s against Nov 12: ud -0.5..0.0% on every arm; q4 Turbo4
arms -0.8..+0.1% but turbo4-n3-600 r1 (32.85 -> 33.96 on the same text, +3.4%; that arm read 32.85 / 33.92 on its two
texts on Nov 12); q4 f16 arms +3.1..+4.4% (300: 34.85 / 34.83, 600: 37.08 / 36.97, partial 20.59, MTP 24.45, b1 14.89). That
is a low Nov 12 read, not a change: the two drafter-free q4 f16 arms on Nov 10 / Nov 12 / today are b1 14.92 / 14.29 / 14.89 and
MTP 24.58 / 23.57 / 24.45 (cause of the Nov 12 read not measured; they were the first arms of that evening). With rounds ~4%
cheaper the controller took depth 7 one block less often at 300 (block hist 3:48 7:45 -> 3:49 7:44, 205 accepted of 335 -> 327
drafted), which is the whole 61.2 -> 62.7% acceptance move - same text. Not checked: whether any arm of the mint runs a verify
width above 8 (the Nov 13 16-column tile). Before the mint: `test-backend-ops test -b MTL0` 15034/15034 under each line's Turbo4
pick env (`osupd-dec15-tbo-{ud,q4}.log`), and the 5-row ud width-8 census twice (`census-1215-os273-ud-w8-dec` on the 27.2
toolchain, `census-1215-xc273-ud-w8-dec` on 27.3; details in `kernel-census.md`).

**GPU frequency state during decode, measured for the first time (same mint; `perf/powermetrics-arms.py`).** The owner ran
`sudo powermetrics --samplers gpu_power,cpu_power,thermal -i 1000 -n 7200 -o kvquant-experiments/results/powermetrics-dec15-mint.txt`
beside the mint (so this mint's t/s were taken with a 1 s sampler running; its cost was not measured). The GPU has 15 active
states, 338 -> 1578 MHz (the same table as `ioreg -p IODeviceTree -n sgx` `perf-states`). In all 28 decode windows it sat in the
top state: 91-100% of the window at 1578 MHz (the reads under 99% are window edges - the windows come from server-log times),
23.5-29 W GPU on the speculative arms, 24-24.5 W (ud) and 19.6 W (q4) at batch 1. Over all 4157 GPU-busy samples 99.4% of
active time was at 1578 MHz. Thermal pressure read Moderate for 54% of the mint (first at 10:41, 12 minutes in) and Heavy for
21 s; the share at 1578 MHz was 99.9% under Moderate and 99.1% under Heavy. So GPU DVFS is not a lever, and this run shows no GPU-frequency mechanism for the 1-2% run-to-run t/s offsets. Still
unmeasured: the DRAM frequency / fabric state (powermetrics does not report it), which is what the byte floor would depend on.

**2026-11-12 evening (owner: "All looks good I think. Merge and mint."): MINTED - the DSpine drafter (window 8192,
evict-first), the GQA cap at 16, and split-K (`GGML_MM_SKINNY_KS=8`, merged `61a91c72e` and picked the same evening, NUM-TG,
both lines). Mint `prodpick-nov12-dspine-ks8-{q4,ud}`, prod `28b2529f1`, binary 11-12 19:17, run 20:20-21:31.** These are the
records now; the entries below are history.

| arm | q4 t/s | q4 sha | vs Nov 10 | ud t/s | ud sha | vs Nov 10 |
|---|--:|---|--:|--:|---|--:|
| f16 300 | 33.39 / 33.35 | `d2953fccfb41` (held) | +1.3% | 31.54 / 31.55 | `9c53aaade052` (held) | -2.5% |
| f16 600 | 35.88 / 35.78 | `441120c66064` (held) | +4.1% | 33.70 / 33.73 | `86b6e9b02cf0` (held) | +4.6% |
| MTP depth 1, 300 | 23.57 | `d2953fccfb41` | -2.3% | 20.34 | `9c53aaade052` | +1.4% |
| no speculation, f16 300 | 14.29 | `d2953fccfb41` | -2.1% | 13.43 | `9c53aaade052` | +1.7% |
| Turbo4 300 (controller) | 34.42 | `7c5254d01b12` (was `f07b0f8c58e6`) | -0.6% | 35.02 | `ce826d8a3cbd` (was `d180ae89f168`) | +7.6% |
| Turbo4 600 (controller) | 32.85 / 33.92 | `61c00439a03a` / `f1fb571522e4` (was `801cb0758d4e`) | -4.4% / -1.3% | 32.84 / 32.87 | `7eaeffa2a01e` x2 (was `abc0c5af7300`) | +8.0% |
| Turbo4 no speculation, 300 | 14.76 | `7c5254d01b12` (held) | +2.0% | 13.33 | `d180ae89f168` (held) | +2.0% |
| thinking on, pinned depth 3 | 33.10 / 33.06 | `936bb8d4bda4` / `46551bf29983` (held) | +6% (31.2) | 30.54 / 30.52 | `05d8db2eee6b` / `e9cf1f12776a` x2 (was `b25ab26e0696` / `ce68a3dfa8fc`) | +9% (27.9-28.2) |
| thinking on, the pick | 35.51 | `ac99e7b97bfd` / `8f14527fc757` | +11% (32.0) | 31.27 | `8c56850bfe41` / `3d060cd39130` | +14% (27.2-27.5) |
| thinking on, no speculation | 14.81 | `3e7c0e849940` / `e19e0b5db88a` (held) | +2% | 13.32 | `05d8db2eee6b` / `23eead18837b` (held) | +2% |

"vs Nov 10" = `prodpick-nov10-chainfirst` (thinking arms: the Nov 11 first readings). The partial-env arm reads 19.98 (q4,
`95fb10b8e7da`) and 14.08 (ud). Multi-slot split + classes, short + long: PASS on both lines. Vision one-slot + multi-slot:
PASS on both lines. Both against the references re-recorded this evening (below).
- **Texts.** Every fixed arm that does not reach widths 6-8 holds its text. The Turbo4 controller arms have new texts on
  both lines (a new drafter and a summation-order change at widths 6-8; controller arms fork on timing as before - q4 600
  read two texts in two runs, ud one text twice). The ud pinned thinking-on text moved and is stable x2 (second reading
  `prodpick-nov12-dspine-ks8-thinkr2-*`); its thinking half is now the no-speculation arm's.
- **Speed.** With thinking on, the picks are +11% (q4) and +14% (ud) over the Nov 11 readings and the controller is ahead
  of pinned depth 3 on both lines (+7% q4, +2.4% ud; it was -2.5% on ud). Thinking off: ud Turbo4 +8%; q4 Turbo4 600 is
  1-4% BELOW DFlash2's record - the q4 thinking-off slowdown `perf/dspine.md` reports, which the session replay shows
  reversed on agent sessions (+6.8%). The no-speculation arms moved -2..+2% with nothing changed for them (machine state).
- **Split-K had a defect the pre-mint gate caught** (`perf/splitk-single-op.md` section 10): in a multi-sequence graph the
  folded out projection took the split route with no scratch reserved - garbage on ud, a GPU hang on q4. Fixed in
  `3234007dc` before the mint. The branch had only ever been gated on one slot.
- **References re-recorded** (stable x2 or x3, texts read; `run-multislot-gate.sh`, `vision/run-vision-gate-arm.sh`): the
  gates' rounds are 6-8 columns wide. ud multi-slot slot 2 `a3c90139bbfd`; q4 long arm execs:2 `28ff51768e4d`, execs:3
  `db5040e9fdac`, mix:0 `64a49312d01f`; vision one-slot meal (both lines) and sober (q4); six multi-slot vision texts.
  With the split off the DSpine manifest alone moves q4 mixed/txt-prose and three ud one-slot vision rows (one run).
- `run-vision-multislot.sh` now arms the sync guard and fails on a missing row (it printed PASS over a hung server).

**2026-11-13 morning (owner: "Then I'm very happy to merge all of it"): `exp/ud-skinny-n16` MERGED (prod `e593992f7`) and PICKED on
ud - NOT MINTED (`perf/ud-skinny-n16.md`, section "Merged").** Both lines: the two drafter-side fixes of the entry below and the
multi-slot gate's 25% acceptance floor. ud manifest, four entries flipped to `pick`: the 16-column matmul tile
(`GGML_MM_SKINNY_GEN_N16=1`, `GGML_MM_SKINNY_N16=1`, bitwise identical) and the wide slot budget from three generating slots
(`LLAMA_SPEC_SLOT_BUDGET_WIDE=16`, `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3`: +12..+20% aggregate at 3-5 slots, the worst-predicted
stream ~10% slower). Post-merge gates on prod's rebuilt binary: multi-slot short + long in both layouts on both lines PASS on every
reference (ud mixed phase: executors 12.65 / 9.81 / 10.40 t/s at 64/101, 53/136, 24/54 against 7.5 t/s at 4 of 201 in the Nov 12
mint; coordinator 13.79 against 12.23); pinned one-slot texts = the records (ud `ce826d8a3cbd` at depth 3 and 15, the width-16 round
215 ms; q4 `86213d038a29`). No mint arms were run; the wide budget under f16 KV is on and not priced. **Every multi-slot and
coordinator + executors t/s record before this entry was taken with the defects in.**

**2026-11-13: TWO DRAFTER-SIDE DEFECTS IN PROD, fixed on `exp/ud-skinny-n16`, ~~NOT YET ON PROD~~ merged the same morning (entry above) (`perf/ud-skinny-n16.md`).** Texts are
right in both; only acceptance and speed are hit, which is why every sha gate passed.
(1) **~~Mixed-size `--ctx-seq-sizes` layouts~~ `--ctx-seq-sizes` layouts with a slot under 8704 cells beside a larger one (8192 executors
beside a coordinator; 12288 executors are NOT hit), DSpine drafter (since the Nov 12 adoption, both lines):** every slot but slot 0
drafts from an empty cache - the drafter's sliding-window attention path did not pass the packed cache's per-stream offset. The
file's window (8192; DFlash2's is 2048) sizes the drafter cache per slot, and the adoption made that list mixed-size; DFlash2 has
the same defect under 2560 cells (measured on prod's binary, `ud-skinny-n16.md` "Cause"). ud,
102400 + 3 x 8192: executors 9/189, 10/188, 4/201 accepted at 7.4 t/s (four equal slots: 92/113 at 12.7). The Nov 12 mint's long
multi-slot arm shows it (7.5 t/s, 4 of 201) and printed PASS. Fix `bec50c7a6`; `run-multislot-gate.sh` on the branch fails an arm
under 25% acceptance. One slot and equal-size slots are not affected.
(2) **Per-token feature rows in ubatch order (older; any drafter):** with per-slot caches, sequences of different lengths in one
batch (prompts prefilled together, mixed draft blocks) handed every sequence after the first another token's target features or
lattice row. Fix `8db2c246b`: two slots under the pick draft 716 tokens instead of 870 for the same 358 accepted.

**2026-11-12 night (owner: "I believe we have some work to do at width 9-16 on the UD line"): the ud 16-column matmul tile - BUILT, ~~NOT
PICKED~~ PICKED 2026-11-13 (`perf/ud-skinny-n16.md`, branch `exp/ud-skinny-n16`).** At 9..16 columns every stored ud format ran the 64x32 prefill tile (MMA
work for 32 columns, behind a cast and a concurrency reset per op). `GGML_MM_SKINNY_GEN_N16=1` routes them to a 16-column form of the
generic skinny tile: bitwise identical to that route (1852/1852 seeded dumps; flag off = prod, 1676/1676), per call 0.62-0.70, the
pinned width-16 round at 8K **348.6 -> 216 ms (-38%)**, width 12 344 -> 205, width 9 340 -> 200, the record text `ce826d8a3cbd` on
every arm; three slots at 12 and 15 verify columns give the same text per slot. Two `proposed` ud manifest entries (that flag and
`GGML_MM_SKINNY_N16=1` for the drafter's rows, also bitwise identical under the ud env). With today's pick only prefill tails of 9..16
tokens reach it; what it opens (the slot budget of 8, a deep controller tier on ud) is listed in the note, not built.
**2026-11-13 (owner: "let's do 2"): the slot budget re-priced on ud with that tile - MEASURED, ~~NOT PICKED~~ PICKED 2026-11-13 (same note, same branch).** A
wider multi-slot verify pays from three generating slots on and loses at two. Aggregate t/s while every stream generates: 3 slots
38.3 -> 43.0, 4 slots 50.0 -> 57.9, 5 slots 50.7 -> 59.1, 6-8 slots +5..+13%; two slots at budget 16 lose 13%. The stream the drafter
predicts worst runs ~10% slower, and an equal-length batch finishes no sooner. Built: `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM` (default 4)
and a controller snap of the budget's cap to a depth it can verify (a cap of 4 against widths {3,7} read -14%); defaults unchanged,
two slots reproduce to the token, multi-slot gate PASS. `slot-mix-driver.py` reports the all-streams-generating window (`steady`).

**2026-11-12 (owner: "1-3 but hold the mints for now. I want you to have a look at the wide attention first"): THE PICK'S DRAFTER
IS DSpine - ~~NOT MINTED~~ MINTED the same evening (entry above).** ~~Every t/s record and every controller-arm reference below this entry is DFlash2's until a mint runs.~~
(1) **Manifest (`perf/pick.sh`, prod `09b94f141`)**: `PICK_DRAFTER` = `Qwen3.8-27B-DSpine-b16-pureQ4_0-SOA-V1-FOLD-UD.gguf` on both
lines, `LLAMA_DRAFT_WINDOW=8192` (was 1024), `LLAMA_DRAFT_EVICT_FIRST=1` (new: the windowed drafter cache is no longer rebuilt per
request). Controller widths {3,7} unchanged. Why: +4.5% ud / +4% q4 over DFlash2 under the controller on the session replay
(thinking on, two passes), evict-first +2.8% more on ud. Record and gates: `perf/dspine.md`, section "Adoption".
(2) **Gates run instead of a mint** (binary 11-12 10:44): pinned depth 3 at 8K = the records on both lines (q4 `86213d038a29`, ud
`ce826d8a3cbd`); slot save/restore == in-process reuse on both lines; prefix saves made by the server, 12 arms identical to their
fresh references (ud); multi-slot short + long PASS on ud, on q4 every deterministic phase PASS and the mixed-phase coordinator
text moved with the drafter (`64a49312d01f` -> `eeffe5ac0857`, x3; reference updated in `run-multislot-gate.sh`; DFlash2 on the
same build still gives the old one, evict-first on or off).
(3) **Slot saves know their drafter now.** The two drafters tap different target layers at the same row width, so an old save's
drafter sidecars were accepted silently by the other drafter. The ring state carries the drafter's size and layers (`'DFR2'`), a
foreign or pre-identity state is dropped with a warning (cold drafter, target state intact), a prefix save's `.meta` names the
drafter. `LLAMA_DRAFT_STATE_LEGACY=1` takes a pre-identity state - **needed by any DFlash2 arm that restores `slots/ud-200k` or
`ud-8k*`**. The live `slots/serve-*` prefix saves re-make themselves on first use (about 1 GB each at the 8192 window, was ~0.45).
(4) **The per-op profiler fix is on prod** (`7f68bd448` in the merge: `GGML_METAL_PROFILE=1` stopped encoding after 2048 ops per
command buffer - wrong text at verify width 9 and up, and a profile of a different computation).
(5) **The wide attention** (`perf/fa-w16-gqa.md`): at verify widths 9-16 the decode FA was on the plain 8-row route, 12 KV passes
per KV head where the 24-row GQA tile needs 4. `GGML_FA_GQA_WMAX=16` (no kernel change, bitwise identical on 4915/4915 seeded
dumps per line) takes 14% (q4) / 19.5% (ud) off the call at 200K; the ud 200K width-16 round goes 635 -> 584 ms, same text. At
200K attention is 44% of that round (6% at 8K). ~~`proposed` in the manifest, not picked - the pick has no width above 8 today.~~ **PICKED the same day (owner: "Raise the cap btw, I don't see a downside to it"): the manifest's one `GGML_FA_GQA_WMAX` entry is 16 on both lines, ~~NOT MINTED~~ minted the same evening. Gate `cap16-nov12` + `msgate-nov12-cap16-{ud,q4}` (prod `d3d1e4c8e` + the manifest, binary 11-12 10:44): pinned depth 3 / 7 / 15 at 8K = `86213d038a29` (q4) / `ce826d8a3cbd` (ud) on all six arms, the depth-15 `fa-route:` lines are GQA tiles only, multi-slot short + long PASS on both lines.**
A 32-row plan (3 passes) is built and refuted on `exp/fa-w16-gqa`.

**2026-11-11 (owner: "The fix is a no-brainer"; "Yes" to a thinking-on arm; "I would *love* to have a number where the thinking
about how to summarize the C++ code is included"): two prod changes, no pick change.**
(1) **`GGML_SSM_CONV_WB` conv-carry fix on prod (`7d72a559c`, picked from `exp/dspine`)**: draft depth 8 and up gave wrong text
(section "Depth must stay <= 7" below); depth <= 7 is untouched by construction. Gate `prodpick-nov11-convwb-{ud,q4}` (binary
11-11 16:07, the full harness): every fixed-arm sha = the Nov 10 mint's on both lines, multi-slot split + classes (short + long)
PASS, vision PASS; ud f16 32.20 / 32.48 at 300, 32.26 / 32.36 at 600, Turbo4 32.92 at 300, 30.57 / 30.58 at 600, b1 13.05; q4 f16
32.83 / 32.80, 34.48 / 34.44, Turbo4 34.55, b1 14.45. q4 Turbo4 600 (the controller arm) read `9e49b3d13b31` then the record
`801cb0758d4e`, its known pair; replay gate `replaygate-nov11-convwb` (record on the pre-fix build `cf1082589`, replay x3 on
prod): `10d0f1452d54` x4, 297 picks, 0 desync.
(2) **Thinking-on arms in the mint (`run-prod-pick.sh` under `TURBO=1`, `perf/think-arm.py`).** Until today EVERY arm of the mint,
the depth corpus, the long-context pick and the multi-slot gates rendered thinking off (`pick_prompt` ends with an empty think
block); only the session corpus (xhigh) and live serving (medium) think. The new arms send the raw benchprompt as one chat turn
to a server launched like `serve.sh` (`--reasoning-effort medium`), to the natural stop: `turbo4-think-d3` (pinned depth, the sha
arm), `turbo4-think` (the pick), `turbo4-think-b1` (no speculation). Two shas per arm, thinking / answer. First readings, each
arm run twice with identical shas (TAGs `think-nov11-*`, `thinkarm-nov11-{ud,q4}`):

| arm | ud tokens (think + answer) | ud t/s | ud sha | q4 tokens | q4 t/s | q4 sha |
|---|--:|--:|---|--:|--:|---|
| pinned depth 3 | 453 + 489 | 27.9-28.2 | `b25ab26e0696` / `ce68a3dfa8fc` | 416 + 581 | 31.2 | `936bb8d4bda4` / `46551bf29983` |
| the pick (controller) | 453 + 493 | 27.2-27.5 | `b25ab26e0696` / `8e8c694014c8` | 448 + 519 | 32.0 | `a8c43ad4a252` / `a48ac58ac45b` |
| no speculation | 441 + 474 | 13.0-13.1 | `05d8db2eee6b` / `23eead18837b` | 420 + 516 | 14.5 | `3e7c0e849940` / `e19e0b5db88a` |

Readings: against the thinking-off 600 arms the picks are -6% (q4) to -10% (ud) and acceptance falls from ~65% to 57-59%;
speculation is worth 2.1-2.2x (2.4-2.5x on the thinking-off 300 arms); at medium about half the output is thinking and it
decodes like the answer. **The controller is -2.5% under pinned depth 3 on ud and +2.7% over it on q4, both signs repeated
twice** - its widths and cost table were fitted on thinking-off text; not re-fitted. The ud no-speculation text differs from the
speculative ones (the thinking-off arms agree): the fork token's top two are 0.008 log-prob apart (' start' -1.154, ' always'
-1.162), a tie. One xhigh run on ud (the pick, `think-nov11-ud-ev-xhigh`): 1460 thinking tokens at 25.2 t/s, acceptance 50.7%
(clipped note style), then a 2461-token answer at 32.3 t/s, 69%; all 29.2 t/s. No full mint was run with the new arms.

**2026-11-10 midday (owner: "Agreed" to taking the reorder to adoption on ud): `exp/op-interaction` MERGED (`ef285eba7`) and
`LLAMA_QWEN35_CHAIN_FIRST=1` PICKED on the ud line (BI class; q4 unchanged).** The graph builder expands the two 48-row GDN
projections before the GDN input projection, so the group's short chains are encoded first; dispatches of a concurrency group
start in encode order (`op-interaction.md` section 5), and a chain encoded behind the big member started late. Same nodes, same
kernels, same bytes. ud at the controller config, one recorded pick trace replayed on the same tokens, control and reorder
interleaved x4: 31.47 -> 31.71 t/s (+0.8%, ahead in 4 of 4 adjacent pairs, `dd4dce15de3b` x9, 365 picks, 0 desync); free-running
benchprompt arms, interleaved x2: f16 600 +1.2%, Turbo4 600 +1.0%, Turbo4 300 +1.2%, canonical shas. Not on q4: with the same
order its width-4 GDN block is 5.8 us slower (-0.2% t/s; cause not measured) though width 8 gains 12.8 us. **Mint
`prodpick-nov10-chainfirst-{ud,q4}` (prod `ef285eba7`, binary 11-10 11:52, run 12:25-13:24):** ud f16 32.40 / 32.31 at 300
(`9c53aaade052`), 32.21 / 32.29 at 600 (`86b6e9b02cf0`), partial 14.58, MTP 20.05, b1 13.20; Turbo4 32.56 at 300
(`d180ae89f168`), 30.40 / 30.43 at 600 (`abc0c5af7300` x2), turbo4-b1 13.07. q4 f16 32.73 / 33.16 at 300 (`d2953fccfb41`),
34.40 / 34.47 at 600 (`441120c66064`), partial 22.35 (`95fb10b8e7da`), MTP 24.13, b1 14.60; Turbo4 34.64 at 300
(`f07b0f8c58e6`), 34.36 / 34.36 at 600 (`801cb0758d4e` x2), turbo4-b1 14.47 (`7c5254d01b12`). **Every sha = the small-hours mint's
on both lines, the controller arms included (22/22); 0 `fuse-alias` hits; multi-slot split + classes PASS (short + long
extents), vision one-slot + multi-slot PASS, both lines.** t/s against the small-hours mint: -1.1..-2.6% on EVERY arm of both
lines, the no-speculation arms and the whole q4 line (no pick change) included - the machine at midday against a freshly
rebooted one, cause not measured; this mint is a sha mint, the interleaved pairs above are the speed record. Replay gate
`cfrg-nov10` (record under `LLAMA_QWEN35_CHAIN_FIRST=0`, replay x3 under the pick, 1200 tokens requested, the record's text ended
at 947): `da1adb185635` x4, 315 picks, 0 desync, 0 past-trace (replays 30.05-30.15 vs the old-order record 29.64 t/s on the same
tokens). The same merge carries the group-wall law, the shape and row ladders and `op-interaction.md` section 4c - why "more
threadgroups for the small matmuls" is not a lever (re-measured on both lines, `exp/skinny-r16`, not merged). Serving picks the
manifest up on its next launch. Logs `kvquant-experiments/results/prodpick-nov10-chainfirst-{ud,q4}.log`, `cfrg-nov10.log`,
`fuse-quick/cfud-nov10-*`, `opinteract-nov10/`.

**2026-11-10 small hours (owner: "New updates, both OS and Xcode ... run a smoketest to see if everything is in the same place"):
macOS 27.0.1 -> 27.2.1 (26B131) and Xcode 27.1 -> 27.2 (27B52, Metal Toolchain 27B47, metal 32023.922). No pick change, no
manifest change, no rebuild (binary 10-30 23:21, prod `97f6cffbb`): the served kernels are compiled at run time by the OS, so
this mint is the gate for the OS's shader compiler. Mint `prodpick-nov10-os2721-{ud,q4}` (01:35-02:35, one throwaway warm-up
pair per line first - the page cache and the OS shader cache were cold after the reboot; the cold first arm read 30.35 where
its warm repeat read 32.85):** ud f16 32.85 / 32.85 at 300 (`9c53aaade052`), 32.76 / 32.72 at 600 (`86b6e9b02cf0`), partial
14.93, MTP 20.30, b1 13.45; Turbo4 33.30 at 300 (`d180ae89f168`), 30.85 / 30.94 at 600 (`abc0c5af7300` x2), turbo4-b1 13.41.
q4 f16 33.54 / 33.54 at 300 (`d2953fccfb41`), 35.31 / 35.20 at 600 (`441120c66064`), partial 22.83 (`95fb10b8e7da`), MTP 24.58,
b1 14.92; Turbo4 35.23 at 300 (`f07b0f8c58e6`), 35.00 / 35.03 at 600 (`801cb0758d4e` x2), turbo4-b1 14.72 (`7c5254d01b12`).
**Every sha = the Nov 1 mint's on both lines, the controller arms included (22/22); 0 `fuse-alias` hits in every log; multi-slot
split + classes PASS (short + long extents), vision one-slot + multi-slot PASS, both lines.** t/s against the Nov 1 mint: q4
+0.3..+2.0%, ud 0.0..+2.1% (ud Turbo4 600-r1 +4.1% against a low Nov 1 read); a freshly rebooted machine, cause not measured.
Before the mint: `test-backend-ops test -b MTL0` 14824/14824 under each line's Turbo4 pick env (`osupd-nov10-tbo-{ud,q4}.log`),
and a 5-row ud width-8 census under the Oct 24 env (`census-1110-osupd-ud-w8-dec` on the 27.1 toolchain, `census-1110-xc272-ud-w8-dec`
on 27.2): registers and spill unchanged, skinny rows within 1% of Oct 24 per call, every row joined, and the two toolchains'
translators emit identical machine IR - tooling notes in `kernel-census.md` (2026-11-10) and `agx-backend-access.md`. Logs
`kvquant-experiments/results/prodpick-nov10-os2721-{ud,q4}.log`, `osupd-nov10-warm-{ud,q4}.log`.

**2026-10-31 small hours (owner, Oct 30 night: "I agree with your recommendation, but I assume you'll pull the brakes if something..
breaks"): the half-B skinny lever `GGML_MM_SKINNY_HALFB=1` + the f16 twins `GGML_FUSE_SMALL=63` PICKED on the ud line (BI class;
q4 stays at mask 60), on top of the hazard-tracker fix `a2d0c7217` (both lines, no knob): `ggml_mem_ranges_check` tested half-open
ranges with `>=`, so ABUTTING allocations counted as hazards, and with the twin tails every skinny matmul of the width-8 round ran
alone in its concurrency group - the whole -4.5% that had been read as "mask 63's cost". Manifest `424ac6dba` (the commit messages
and the mint TAG say 11-01: mis-dated, the work ran Oct 30 night into Oct 31; `kernel-perf-model.md` 'The half-B lever, built').**
The width-6..8 skinny tile reads its B operand from src1's f16 twin (half strides, `FC_mul_mm_sk_halfb`) instead of converting f32
in the k-loop: per call -3.6..-5.1%, byte-identical (12/12 seeded dumps); width-8 ud round 28.18 (pick) -> 28.25 (mask 63 alone,
= pick after the fix) -> 29.12 t/s (63 + lever) = +3.3%, sha `ce826d8a3cbd` x9, 0 `fuse-alias` hits, 14824/14824 backend tests;
the lever's kernels run only at verify widths 6-8, so the controller rounds see less. **Mint `prodpick-nov01-halfb-{ud,q4}` (prod
`424ac6dba`, binary 10-30 23:21, run 23:21-00:21):** ud f16 32.28 / 32.25 at 300 (`9c53aaade052`), 32.34 / 32.35 at 600
(`86b6e9b02cf0`), partial 14.84, MTP 20.30, b1 13.41 (`9c53aaade052`); Turbo4 32.62 at 300 (`d180ae89f168`), 29.63 / 30.34 at 600
(`abc0c5af7300` x2), turbo4-b1 13.16 (`d180ae89f168`). q4 f16 32.99 / 32.99 at 300 (`d2953fccfb41`), 34.61 / 34.65 at 600
(`441120c66064`), partial 22.60 (`95fb10b8e7da`), MTP 24.33, b1 14.83; Turbo4 34.91 at 300 (`f07b0f8c58e6`), 34.34 / 34.63 at
600 (`801cb0758d4e` x2), turbo4-b1 14.68 (`7c5254d01b12`). **Every sha = the Oct 26 mint's on both lines, the controller arms
included; 0 `fuse-alias` hits in every log; multi-slot split + classes PASS (short + long extents), vision one-slot + multi-slot
PASS, both lines.** ud f16 +1.0..1.6% over Oct 26 at the controller rounds, Turbo4 +0.9..1.0% at 300/600-r2; q4 (no pick change,
the hazard fix alone) +0.3..+2.1%, machine state not separated. Replay gate `halfbrg-oct31` (record under `GGML_MM_SKINNY_HALFB=0
GGML_FUSE_SMALL=60`, replay x3 under the pick, 1200 tokens requested): ud `d30a59f643c8` x4, 375 picks, 0 desync, 0 past-trace
(replays 30.42-30.66 vs the old-flag record 29.70 t/s on the same tokens); q4 `e3cb684c753a` x4 (= the Oct 25 gate's record sha),
309 picks, 0 desync. **The Sep 10 mask-63 drafter-trace item (`small-op-fusion.md` 'from the drafter's side') was a q4 Turbo4 600
finding (~1 in 20 runs; ud never moved in that series and has not here: 11 mint arms + 4 gate runs canonical); q4 stays at 60 and
the item stays open on q4.** Serving picks the manifest up on its next launch. Logs `kvquant-experiments/results/
prodpick-nov01-halfb-{ud,q4}.log`, `halfbrg-oct31.log`, `perfmodel-oct30/halfb/`.

**2026-10-26 evening (owner: "Might as well mint"): mint `prodpick-oct26-probes-{q4,ud}` (prod `d4b3ab5f8`, binary 10-26 02:17 -
the first mint carrying the Oct 26 merges: the census byte-floor / instructions-per-type columns `c4fa0869d` and the skinny-route
probe knobs `d4b3ab5f8` (`issue-probes.md`), both inert unset; no pick change, no manifest change).** q4 f16 32.75 / 32.83 at 300
(`d2953fccfb41`), 34.51 / 33.93 at 600 (`441120c66064`), partial 21.92 (`95fb10b8e7da`), MTP 24.27, b1 14.71; Turbo4 34.66 at 300
(`f07b0f8c58e6`), 34.20 / 34.47 at 600 (`801cb0758d4e` x2), turbo4-b1 14.62 (`7c5254d01b12`). ud f16 31.87 / 31.94 at 300
(`9c53aaade052`), 31.89 / 31.83 at 600 (`86b6e9b02cf0`), partial 14.79, MTP 19.86, b1 13.42 (`9c53aaade052`); Turbo4 32.30 at 300
(`d180ae89f168`), 29.98 / 30.08 at 600 (`abc0c5af7300` x2), turbo4-b1 13.20 (`d180ae89f168`). **Every sha = the Oct 25 mint's on
both lines, the controller arms included; multi-slot split + classes PASS (short + long extents), vision one-slot + multi-slot
PASS, both lines.** t/s within 1% of the Oct 25 mint on every arm but two (q4 f16 600-r2 -1.6%, ud b1 +2.8%: machine state, not
measured). Logs `kvquant-experiments/results/prodpick-oct26-probes-{q4,ud}.log`.

**2026-10-25 afternoon (owner: "let's adopt what we have right now and we can look at the decode FA at 200k separately"): the
prefill FA levers from the 200K slot save are in the pick on both lines - `GGML_FA_Q16_OR=2 GGML_FA_Q16_KVMIN=0 GGML_FA_Q32=1
GGML_FA_Q32_KVMIN=0` (BI class; merge `1e7f2aa75`, manifest `034f420f3`; `fa-prefill-200k.md`).** The 16-row Turbo4 prefill FA
tile with the O accumulator register-resident, and the 32-row tile on top of it (each dequantized K/V tile feeds four query
tiles; 48 B spill, cheap): per prefill FA call at 98K ud 264 -> 224 ms, q4 253 -> 220; at the 200K end the FA call 550.6 ->
464.3 ms and the prefill ubatch 98.6 -> 88.0 s for 4035 appended tokens (-10.2%, 40.9 -> 45.9 t/s); 8K prompt eval -1.8%.
Bitwise identical 47/47 seeded dump files per class, replay gate `faq32rg-oct25-{ud,q4}` 0 desync. **Mint
`prodpick-oct25-fa200k-{q4,ud}` (prod `034f420f3`, binary 10-25 13:30, a warm afternoon after 2 h of runs):** q4 f16 32.70 /
32.25 at 300 (`d2953fccfb41`), 34.48 / 34.53 at 600 (`441120c66064`), partial 22.08 (`95fb10b8e7da`), MTP 24.22, b1 14.82;
Turbo4 34.82 at 300 (`f07b0f8c58e6`), 34.50 / 34.57 at 600 (`801cb0758d4e`), turbo4-b1 14.70 (`7c5254d01b12`). ud f16 31.95 /
31.83 at 300 (`9c53aaade052`), 31.88 / 31.85 at 600 (`86b6e9b02cf0`), partial 14.77, MTP 19.52, b1 13.06 (`9c53aaade052`); Turbo4
32.28 at 300 (`d180ae89f168`), 30.05 / 30.07 at 600 (`abc0c5af7300` x2), turbo4-b1 13.02 (`d180ae89f168`). **Every sha = its
record on both lines; multi-slot split + classes PASS, vision one-slot + multi-slot PASS, both lines.** Decode t/s at or above
the Oct 1 mint (a prefill-only lever; the Turbo4 600 controller arm read its canonical text in all four runs here, after a
timing fork on the first 8K gate pass that the control arm then reproduced on its own - `mint-controller-arm-is-statistical`).
Serving (`perf/serve.sh`) picks the manifest up on its next launch.

**2026-10-01 evening (owner: "I think I'll take it"): the ud line's file is `-SOA-V3` - V2 with the Q6_K vocab head stored as
`Q6_K_SOA` (`llama-gguf-repack --head`, `6d739adbf`; manifest `43c06ab80`; `ud-soa-head.md`; no q4 change, no code change in
the runtime).** Priced the same day on `exp/ud-soa-head`: pairwise decode-path KLD vs the native head < 5e-7 mean at widths
1/2/4/5/8 (max at the file floor; 1-5 top-token flips of 8192 at widths 2/4/5, none at 1 and 8); head per call -14% at 4
columns, -51% at 5 (the native `r1_5` cliff, gone in both the target and the drafter), -7% at 8, +5-6% at 1-2; e2e fixed
width 4 / 8 +0.3 / +0.4% interleaved, width 5 +6.5%, corpus under the controller +0.8% with the texts unchanged; depth 4 in
the controller set REFUTED on both files. **Mint `prodpick-oct01-soav3-ud` (prod `43c06ab80`, binary 09-30 21:34):** f16
30.97 / 31.48 at 300 (`9c53aaade052`), 31.25 / 31.49 at 600 (`86b6e9b02cf0`); Turbo4 32.07 at 300 (`d180ae89f168`, the known
pair's member), 29.84 / 29.81 at 600 (`abc0c5af7300` x2 = the record); b1 13.26, MTP 19.67 (`9c53aaade052`), turbo4-b1 12.98
(`d180ae89f168`), partial 14.68. **Every sha = its V2 record.** Multi-slot split + long PASS, classes PASS, vision PASS
(one-slot + multi-slot). Replay gate `replaygate-1001-soav3` (record on the V2 file, three replays on V3, 1200 requested /
968 generated): `c837e6f5b159` x4, 323 picks, 0 desync. V2 deleted after the gates (= `--reverse` V3 + a plain repack); the
Oct 1 logs before the rename call the file `V3head`.

**2026-10-01 (owner: "I haven't seen a width sweep in a while"): the fixed-depth verify-width sweep on the pick, both lines -
a measurement, no pick change.** `run-width-sweep.sh` (new: `run-prod-pick.sh` per cell, `PICK_SPEC_EV=0 PICK_DEPTH=d` for the
fixed arms, the manifest's controller for the last row), prod `bb904db04`, binary 09-30 21:34, Turbo4 cache at the 100K
allocation, chat-templated benchprompt, a fresh reboot with one discarded warmup per line, two passes (p1 / p2), TAGs
`wsweep-oct01-{q4,ud}-{w1,d1..d7,ev}-p{1,2}`, log `wsweep-oct01.log`; 0 aborts. t/s, acceptance at 300 / 600:

| q4, verify width | 300 | 600 | acc 300 / 600 | sha 300 | sha 600 |
|---|--:|--:|--:|---|---|
| 1 (no spec) | 14.74 / 14.82 | - | - | `7c5254d01b12` | - |
| 2 | 23.01 / 23.13 | 22.16 / 23.15 | 85.7 / 85.7 | `55d89be28ef2` | `2f3cd31b7ffc` |
| 3 | 30.51 / 30.61 | 30.25 / 30.35 | 79.2 / 77.8 | `86213d038a29` | `9e49b3d13b31` |
| **4** | 33.69 / 34.09 | **34.32 / 34.29** | 66.8 / 66.9 | `86213d038a29` | `9e49b3d13b31` |
| 5 | 32.69 / 32.66 | 33.36 / 33.31 | 54.7 / 56.0 | `f07b0f8c58e6` | `e8572334d851` |
| 6 | 30.09 / 30.19 | 28.55 / 28.70 | 51.9 / 47.8 | `86213d038a29` | `8f9227a252c8` |
| 7 | 32.25 / 32.27 | 30.14 / 30.07 | 48.1 / 43.2 | `86213d038a29` | `8f9227a252c8` |
| 8 | 32.42 / 32.25 | 31.20 / 31.17 | 41.7 / 39.3 | `86213d038a29` | `8f9227a252c8` |
| controller {3,7} | **35.27 / 35.23** | 34.49 / 34.60 | 67.8 / 62.9 | `f07b0f8c58e6` | `d92d9ebd9107` |

| ud, verify width | 300 | 600 | acc 300 / 600 | sha 300 | sha 600 |
|---|--:|--:|--:|---|---|
| 1 (no spec) | 13.46 / 13.43 | - | - | `d180ae89f168` | - |
| 2 | 20.09 / 20.06 | 19.46 / 19.50 | 92.9 / 86.6 | `ce826d8a3cbd` | `64fbb927b28d` |
| 3 | 26.89 / 26.89 | 25.95 / 25.93 | 81.5 / 76.3 | `ce826d8a3cbd` | `7eaeffa2a01e` |
| **4** | 31.33 / 31.36 | **30.43 / 30.39** | 73.5 / 69.5 | `ce826d8a3cbd` | `7eaeffa2a01e` |
| 5 | 28.40 / 28.35 | 27.54 / 27.41 | 62.5 / 59.5 | `ce826d8a3cbd` | `fff0c4979d71` |
| 6 | 25.24 / 25.24 | 25.15 / 25.14 | 57.0 / 56.2 | `ce826d8a3cbd` | `3741a7caadd8` |
| 7 | 26.33 / 26.33 | 26.09 / 26.05 | 51.1 / 49.9 | `ce826d8a3cbd` | `3741a7caadd8` |
| 8 | 28.85 / 28.74 | 27.55 / 27.50 | 50.1 / 46.5 | `ce826d8a3cbd` | `3741a7caadd8` |
| controller {3,7} | **32.30 / 32.38** | 30.14 / 30.10 | 72.4 / 65.5 | `d180ae89f168` | `abc0c5af7300` |

Round cost per width (pass 1, 600 tokens, `-lv 3` spec-prof; pass 2 within ~0.6 ms where checked), verify = `dec_syn_tg`,
draft = `draft_call`, ms:

| width | q4 verify | q4 draft | ud verify | ud draft |
|---|--:|--:|--:|--:|
| 2 | 73.0 | 9.3 | 83.6 | 10.4 |
| 3 | 72.9 | 9.7 | 83.7 | 11.6 |
| 4 | 75.3 | 10.2 | 87.1 | 12.2 |
| 5 | 83.8 | 11.4 | 102.4 | **17.9** |
| 6 | 103.5 | 13.1 | 133.6 | 15.3 |
| 7 | 103.8 | 13.2 | 135.1 | 15.5 |
| 8 | 104.4 | 13.5 | 135.8 | 15.8 |

- **Width 4 is the best fixed width on both lines; the controller is +4% (q4) / +3% (ud) over it at 300 and level at 600**
  (q4 +1%, ud -1%). q4 width 5 is 3% under width 4 at 600; ud width 5 is 10% under and width 6 17% under.
- **Widths 6-8 cost one round** (the same skinny / tile kernels: +24% q4, +30% ud over width 5, then +1..2 ms for two more
  columns), so width 6 is the low point and 8 the best of the three - by construction (owner: "that's how we built it"),
  the Sep 7 shape (`spec-verify-narrow.md` section 2) at ~10% less per round on q4. The controller's {3,7} never runs width 6.
- **Shas:** every 300 sha is on record (ud controller `d180ae89f168` = the known pair's other member, both passes). At 600,
  widths 3-4, ud width 2 (`64fbb927b28d`, the text the ud controller arm's fork also reads) and the ud controller are on
  record; **not found in the notes: q4 width 2 `2f3cd31b7ffc`, widths 5-8 on both
  lines (no earlier 600-token record at those depths; both passes agree, widths 6-8 share one text per line), and the q4
  controller's `d92d9ebd9107` x2** (the statistical arm, `mint-controller-arm-is-statistical`; not checked against its
  known texts).
- **The ud drafter at depth 4 costs 17.9 ms per call** (12.2 at depth 3, 15.3 at depth 5; 17.9-19.0 in all four ud
  depth-4 runs, q4 11.4) **= the q6_K head's 5-column cliff, paid twice per round (owner: "check the drafter").** Per-op
  profile (`run-w8-decomp.sh`, `env LINES=ud DEPTHS="3 4 5" STEPS=metalprof`, TAG `drafter-d4-oct01`, serialized encoders),
  `MUL_MAT q6_K [5120,248320]` us per call by columns:

  | columns | drafter (m2) | target (m1) |
  |---|--:|--:|
  | 4 (depth 3) | 4971 | 4978 |
  | 5 (depth 4) | **9747** | **10060** |
  | 6 (depth 5) | 5963 | 6004 |

  The Sep 18 per-call table (`w8-decomp-sep18.md`, native `mul_mv_ext_q6_K_f16_r1_5` 9413 us) in the graph: the head runs
  at depth+1 columns in both contexts, so ud width 5 pays ~+4.8 ms in the drafter and ~+5.1 ms in the verify round over
  width 4 (~8-9 ms of a ~120 ms round against a smooth 4 -> 6 curve, ~7%). No other drafter row moves (`TOP_K` 80 / 87 /
  103 us). Not a pick item today - fixed depth 3 and the controller's {3,7} never run 5 columns; it prices ud width 5 and
  any controller width set that includes it. **The stored SoA head PRICED the same afternoon on `exp/ud-soa-head`
  (`0f69d4c4b`, note `ud-soa-head.md` on that branch, file `-SOA-V3head`; owner: "Yeah, take a peek"):** pairwise
  decode-path KLD vs the native head < 5e-7 mean at widths 1, 2, 4, 5, 8 (max at the file floor; 1-5 top-token flips of
  8192 at widths 2/4/5, none at 1 and 8), every benchprompt sha unchanged, ud width 5 +6.5% e2e (draft 17.9 -> 13.3 ms,
  verify 102.4 -> 99.6), widths 4 and 8 +0.3 / +0.4% interleaved. Controller set with depth 4 added (`3,4,7`, corpus, two passes, owner:
  "Yes, reprice"): REFUTED - V2 -0.8%, V3head level with {3,7}; the V3head file under {3,7} +0.8% on the corpus, texts
  unchanged. Adoption = owner (a file swap + re-mint for ~+0.3..0.8%; multi-slot / vision / replay gates not run). Not built: the tile for the 5-column head.

**2026-09-30 night (owner: "Go for it"): `exp/skinny-iq4xs-hdr` cherry-picked onto prod (`5ad1809c5`), `GGML_MM_SKINNY_IQ4XS_HDR=1` PICKED
on ud (class BI, `skinny-iq4xs-hdr.md`): the K-quant header-once pair reader ported to the stored iq4_xs skinny tile (widths 6-8);
-6..-8% per iq4_xs call, byte-identical (12/12 dumps on real Metal output), ud 200K pinned width-8 round 271.7 -> 269.4 ms (-1.0%)
from the disk save, the iq4_xs bucket 46.5 -> 44.1 ms with the rest flat; inert below width 6 and on the q4 line (no iq4_xs
tensor: no q4 mint). **Mint `prodpick-sep30-iq4hdr-ud` (prod `cf81a4a3f`):** f16 30.92 / 30.90 at 300 (`9c53aaade052`), 30.88 / 30.77
at 600 (`86b6e9b02cf0`); Turbo4 31.18 at 300 (`ce826d8a3cbd`, the known pair's member as this evening), 29.01 / 29.71 at 600
(`abc0c5af7300` / `64fbb927b28d` - both members of the controller arm's known pair in one mint); b1 13.03, MTP 19.51 (`9c53aaade052`),
turbo4-b1 12.88 (`d180ae89f168`). Multi-slot split + long PASS, classes PASS, vision PASS (one-slot + multi-slot). Replay gate
`replaygate-0930-iq4hdr` (record under `GGML_MM_SKINNY_IQ4XS_HDR=0`, three replays under the pick, 1200 tokens): `76f53a4878b4` x4,
425 picks, 0 desync. CLOSED: byte-identical under the controller's widths; the 600 pair is the picks. The width-8 matmul board
after it: iq4_xs 44 ms at 2.4x its byte floor, q5_K 39, q4_K 28.5 - the cheap items are spent, the rest is a format-specific tile.**

**2026-09-30 late evening (owner: "Prod it"): `exp/slot-save-hybrid` MERGED (`57ff2260b`) - slot saves that survive a process restart on
the hybrid model (`slot-save-hybrid.md`): the GDN checkpoints (`.ckpt`), the drafter KV (`.dft`) and the DFlash feature ring (`.spec`)
as sidecars beside upstream's slot file; no manifest line (server + common, no numerics class). Gate on the prod binary
(`slotsave-prod-*`): 8K ud fresh 30.27 t/s / 73.5% -> in-process reuse 30.01 / 72.3% -> restore in a fresh process 30.02 / 72.3%,
all `ce826d8a3cbd`; save -> restore -> save byte-identical on all three files; pick arms q4 f16 300 `d2953fccfb41`, Turbo4 600
`9e49b3d13b31`, ud f16 300 `9c53aaade052`; the ud Turbo4 600 controller arm read `64fbb927b28d` (its recorded Sep 25 fork, listed
below) - replaying tonight's pre-merge ud pick trace on the merged binary gives `b330f0f0ef86` x3, 330 picks, 0 desync
(`slotsave-prod-replay{1,2,3}`), so the decode path is untouched and the 600 text is the controller's timing. Which sidecars a
prod save needs: `.ckpt` mandatory; `.dft` + `.spec` a pair, optional for a conversation resume (the note's last section).**

**2026-09-30 evening (owner: "I will adopt it"): `exp/fa-w8-gqa` cherry-picked onto prod (`41f802198` + `f415a0336`) - the GQA tile at
verify widths 7-8, `GGML_FA_GQA_WMAX=8` PICKED on both lines (class BI, `fa-w8-gqa-tile.md`).** The plain batched kernel's six KV
passes per KV head at width 8 become two 24-row tiles in each line's own class (`qtl4w24` / `qtnw24`); per call at 200K -21% ud /
-15% q4; ud 200K pinned width-8 round 301.4 -> 271.7 ms (-9.9%, +10.9% t/s) byte-identical x4 from the disk save, FA bucket 151.8 ->
121.3 ms with every other bucket flat; inert at width 4 and on f16 caches; Form B (a 48-row tile) refuted on the threadgroup budget
(56 KB vs 32 KB) and a 336 B spill. **Mint `prodpick-sep30-faw8-{q4,ud}` (prod `f415a0336`, evening, hot ambient = a sha mint; t/s
reference stays `prodpick-sep29-headmajor`):** q4 f16 32.70 / 32.67 at 300 (`d2953fccfb41`), 33.97 / 33.74 at 600 (`441120c66064`);
Turbo4 33.56 at 300 (`86213d038a29` = the fixed-depth-7 chat text; Sep 29 read `f07b0f8c58e6` - the controller arm), 33.25 / 33.35
at 600 (`9e49b3d13b31` x2, the known pair's member); b1 14.19, MTP 23.40 (`d2953fccfb41`), turbo4-b1 14.07 (`7c5254d01b12`). ud f16
30.85 / 30.85 at 300 (`9c53aaade052`), 30.73 / 30.68 at 600 (`86b6e9b02cf0`); Turbo4 31.08 at 300 (`ce826d8a3cbd`, the known
pair's other member; Sep 29 read `d180ae89f168`), 28.98 / 28.95 at 600 (`abc0c5af7300` x2 = the record); b1 13.03, MTP 19.51
(`9c53aaade052`), turbo4-b1 12.90 (`d180ae89f168`). Multi-slot split + long PASS, classes PASS, vision PASS (one-slot + multi-slot),
both lines. Every fixed-depth sha = its record; the two Turbo4 300 controller arms moved to their fixed-depth / known-pair texts
(a faster width-8 round moves the controller's cost EMA = picks, expected). Replay gate `replaygate-0930-faw8` (record under
`GGML_FA_GQA_WMAX=6`, three replays under the pick, per line): q4 `10d0f1452d54` x4 (= the Sep 29 record text), 297 picks, 0 desync; ud `b330f0f0ef86` x4, 330 picks, 0 desync. CLOSED: the route is byte-identical under the controller's widths on both lines; the moved 300 shas are the picks.**

**2026-09-29 evening (owner: "I don't see why I wouldn't want this. Adopt away."): `exp/turbo4-plane` MERGED (`ca5519e90`) - the
HEAD-MAJOR K/V CACHE, `LLAMA_KV_HEAD_MAJOR=1` PICKED on both lines (class BI, `kv-layout.md`).** Per layer and stream the cache is
`[hs, kv, nh]` (each head's cells contiguous - the layout the FA kernels were always timed on: test-backend-ops' FA cases are
head-major, the served cache was cell-major, f16 ~10% slower per call on it). Same bytes, no file or state format touched (the
serializer gathers per head). Gated byte-identical: fixed-depth 8K shas, the 96K sha x8, multi-slot split + long PASS; 96K e2e
f16 decode +2.6% / prefill -1.3%, Turbo4 +0.3% / -0.9% (two reps agree to 0.1%). Uniform stream sizes only: the `--ctx-seq-sizes`
packed layout falls back to cell-major with a warning (its per-stream head stride is not built; DECIDED 2026-09-29 late, owner: not
built - per threadgroup the packed head-major access equals the uniform one, so the per-call table already prices it: Turbo4 0-2.5%/call,
under 1% on the mix round; reopen only for an f16-KV mixed-size server, `kv-layout.md` status). Also in the merge: the Turbo4 norm-plane relayout REFUTED by its ceiling
probe (`GGML_FA_T4_PROBE=1`, timing only, 0.98-1.02x), the cell-major FA perf cases and `run-fa-layout-timing.sh`. **Mint
`prodpick-sep29-headmajor-{q4,ud}` (prod `7204c2901`, evening, the first mint since the Sep 25 one - it also carries the view
slide and the tail prune merged unminted the same day): q4 f16 32.72 / 33.00 at 300 (`d2953fccfb41`), 34.55 / 34.46 at 600
(`441120c66064`); Turbo4 34.40 at 300 (`f07b0f8c58e6` - NEW, the controller arm), 33.65 / 34.02 at 600 (`801cb0758d4e` /
`9e49b3d13b31`, the known pair); b1 14.59, MTP 24.09 (`d2953fccfb41`), turbo4-b1 14.51 (`7c5254d01b12`), partial 22.06. ud f16
31.21 / 31.15 at 300 (`9c53aaade052`), 31.13 / 31.17 at 600 (`86b6e9b02cf0`); Turbo4 31.32 at 300 (`d180ae89f168`, the known
fork), 29.38 / 29.48 at 600 (`abc0c5af7300` x2 - NEW, the controller arm); b1 13.31, MTP 19.80 (`9c53aaade052`), turbo4-b1 13.19
(`d180ae89f168`). Multi-slot split + long PASS, classes PASS (on the cell-major fallback), vision PASS, both lines. Every
fixed-depth sha = its record; the two new shas are both controller arms (statistical: `mint-controller-arm-is-statistical`),
gated by the replay gate (record under `LLAMA_KV_HEAD_MAJOR=0`, three replays under the pick): ud `bd2db0854175` x4, 366
picks, 0 desync (`replaygate-0929-headmajor`); q4 `10d0f1452d54` x4, 297 picks, 0 desync (`replaygate-0929-headmajor-q4`).
CLOSED: the layout is byte-identical under the controller's widths on both lines. (The first two-line gate run showed a q4
"fork" that was the harness: one trace file per tag, the ud record overwrote the q4 trace - fixed `70dfabedc`, one trace per
line.)**

**2026-09-29 afternoon (owner: "Absolutely. Let's merge it."): `exp/graph-reuse-cache` MERGED (`803fb4604`) - the recurrent-state VIEW
SLIDE, a code default (`LLAMA_RS_SLIDE=0` the off-switch, no manifest line: CPU-only, no numerics class).** The decode graph was
rebuilt on ~2 rounds in 3 because the state's source rows (the previous round's rollback) were graph topology; a miss = 0.37 ms
build + 2.2 ms sched alloc with the GPU idle. Now `can_reuse_rs` accepts the row change and `set_input` slides the read view and
its derived views (`rs-view-slide.md`; the byte-range form that also moved the write-back view is recorded there as the trap).
Fixed depth 3 A/B on the branch: q4 +2.0%, ud +1.7%, byte-identical; replay gate 0 desync on 317 picks. **Merged-prod proof
(TAGs `rsslide-prod-fixed-0929-{q4,ud}`, `rsslide-prod-0929-{q4,ud}`): fixed depth 3 q4 `86213d038a29` at 33.46 (`graphs
reused` 98, dec_sub_tg 1.27 ms), ud `ce826d8a3cbd` at 30.91 (91, 1.37); batch1 `d2953fccfb41` / `9c53aaade052`; controller
arms q4 34.51 (`55d89be28ef2` - the statistical arm moved with the cheaper round, as the replay gate predicts; reused 65), ud
31.66 (`d180ae89f168`, the known fork; reused 54); multi-slot short + long PASS, vision arm PASS, both lines.** No mint yet: the
next mint carries this and the tail prune. Tree removed, branch kept.

**2026-09-29 (owner: "take the tail-prune"): `exp/qwen-final-row-prune` MERGED (`c7f560114`) and `LLAMA_QWEN35_PRUNE_EMPTY_TAIL=1`
promoted to BOTH picks (BI).** A zero-output prefill batch stops after the last layer's attention and cache writes; the o-proj, FFN,
final norm and empty head of 8295 of 8299 prompt rows had no consumer (`work-elimination-final-row-prune.md`, Astra's 2026-09-28
branch: -0.96% fresh 8K prefill paired, 18/18 fixed-depth comparisons byte-identical). Gate on the merged prod binary, TAGs
`tailprune-0929-{q4,ud}`: batch1 / turbo4-b1 / turbo4-n3-300 shas canonical on both lines (q4 `d2953fccfb41` / `7c5254d01b12` /
`7c5254d01b12`, ud `9c53aaade052` / `d180ae89f168` / `ce826d8a3cbd`), multi-slot short + long PASS, vision arm PASS (one-slot + multi-slot),
both lines. Prefill on the day: q4 batch1 59.18 s (60.50 at the Sep 25 mint, 60.15 the same morning without the flag), ud 62.50
(64.46). No mint (a prefill-only BI flag; the next mint carries it). The same session's second opinion on the other four
work-elimination branches and the NEW per-round finding (the target graph rebuilt on ~2 rounds in 3, ~2% GPU-idle) are in
`cpu-round-overhead.md`'s 2026-09-29 addendum; the fix is on `exp/graph-reuse-cache`.

**2026-09-25 MERGED (owner: "Bring it onto prod"): per-slot context sizes, the packed KV layout (`exp/kv-size-classes`,
merge `dc02ff4d6`, `per-slot-ctx.md` "the packed layout").** `--ctx-seq-sizes 98304,8192,8192,8192` gives each slot its own
cache: 96K + 3 x 8K = 1980 MiB Turbo4 KV vs 6336 for 4 x 96K (-69%), output byte-identical to the split layout. The mint's
multi-slot call now runs a CLASSES arm (the packed layout, short + long, gated against the split arm's shas). **Mint TAGs
`prodpick-sep25-kvclass-{q4,ud}` (prod `8ccffca2e`, a cool day - the first real t/s mint since the Sep 24 hot-ambient
SHA mints): q4 f16 31.27 / 32.20 at 300 (`d2953fccfb41`), 33.45 / 33.34 at 600 (`441120c66064`); Turbo4 33.22 at 300
(`7c5254d01b12`), 31.63 / 33.78 at 600 (`ae44d18ca4a9` / `9e49b3d13b31` - the known controller fork of Sep 24, second run
canonical); b1 14.41, MTP 23.68; multi-slot split PASS 3/3 + 8/8, classes PASS 3/3 + 8/8. ud f16 28.52 / 28.54 at 300
(`9c53aaade052`), 27.93 / 27.90 at 600 (`86b6e9b02cf0`); Turbo4 29.94 at 300 (`ce826d8a3cbd`), 28.89 / 29.31 at 600
(`7eaeffa2a01e`); b1 13.04, MTP 19.55; multi-slot split PASS + classes PASS, both arms. Every sha = the Sep 18/24 lineage;
t/s at or slightly above the Sep 18 mint on both lines (q4 600 +2%, ud 600 +2%).** Follow-up the same day (owner: "how much
of that is acceptance rates?"), the mint arms decomposed (tok/round = 600/rounds, ms/round from t/s): q4 controller f16
3.44 tok/round at 103 ms vs Turbo4 3.61 at 107 (+5% tokens, +4% cost, net +1%); ud f16 depth 4 3.48 at 125 vs Turbo4 depth 3
3.81 at 131 (+10% / +5%). MATCHED PAIR at fixed depth 3 (`F16_DEPTH=3 PICK_SPEC_EV=0`, TAGs `accpair-sep25-{q4,ud}`): q4 f16
32.97 / 32.93 vs Turbo4 32.85 / 32.96 (acc 65.3 vs 66.9%, tok/round 3.19 vs 3.23, ms/round 96.9 vs 98.3); ud f16 29.60 / 29.68
vs Turbo4 29.37 / 29.32 (acc 68.9 vs 69.5%, tok/round 3.73 vs 3.80, ms/round 125.8 vs 129.5). So Turbo4's rounds cost +1.5%
(q4) / +3% (ud) and its acceptance gives back +1.3% / +1.9%: a wash on q4, -1% on ud - "free" is the acceptance, not the
kernels. FINDING: the ud f16 arm's harness depth 4 (`F16_DEPTH=4`, the n4+w5r4h pick of Aug 28) loses to depth 3 today:
29.6 vs 27.9 t/s (+6%), same sha `86b6e9b02cf0`; the ud f16 pick depth is an open item (`spec-verify-narrow.md`: the
controller was "a wash" on ud against depth 4, not against depth 3). `F16_DEPTH` is now overridable in `run-prod-pick.sh`.


**2026-09-25 afternoon (owner: "then do so now"): the ud verify width re-priced three ways - fixed depth 3 (width 4), the
f16 arm's harness depth 4 (width 5, the Aug 28 n4+w5r4h pick), and the `LLAMA_SPEC_EV` controller (cap 7, widths {3,7});
prod `9e88f1b0f`, binary 04:10, cool day, TAGs `udepth-sep25-{d3,d4,ev}-p{1,2,3}` (f16), `udepth-sep25-{t3,tev}-p{1,2,3}`
(Turbo4), `specev-w37-sep25-ud-*` (corpus, LV 5 tax harness) and `specev-w37clean-sep25-ud-*` (corpus, LV 3).** Three
interleaved passes per arm on benchprompt, `run-prod-pick.sh` ARMS pick-n6-300/600 (f16) and turbo4-n3-300/600, MULTISLOT=0:

| ud, benchprompt, 3 passes | 300 | 600 | shas |
|---|--:|--:|---|
| f16 fixed depth 3 | 29.8 / 29.8 (+ a 27.9 first-server outlier) | 29.3 / 29.3 / 29.2 | canonical both |
| f16 fixed depth 4 (`F16_DEPTH=4`, the harness default) | 27.2 / 27.2 / 28.2 | 27.7 / 27.7 / 27.5 | canonical both |
| f16 controller {3,7} (`F16_DEPTH=7` + `LLAMA_SPEC_EV=1 LLAMA_SPEC_EV_WIDTHS=3,7`) | 30.3 / 30.3 / 30.3 | 30.2 / 29.6 / 30.2 | canonical both, no fork in 6 runs |
| Turbo4 fixed depth 3 (the pick) | 29.9 / 30.0 / 30.0 | 29.0 / 29.0 / 28.9 | canonical both |
| Turbo4 controller {3,7} (`PICK_DEPTH=7` + the two flags) | 30.9 / 30.8 / 30.8 | 28.6 / 29.1 / 29.1 | 300 canonical; 600 forks (`dec1618d2bf6` x1, `64fbb927b28d` x2) |

- **f16: depth 4 is the worst of the three at both lengths.** Depth 3 = +6..9% over it, the controller +9..10%; acceptance
  70.7% at depth 3 vs 65.1% at depth 4 (the width-5 kernel is not the problem - the fourth drafted token is). The controller
  engaged as intended (`n_max=7`, 7-entry cost table, k hist 3:68 7:15 at 300; learned cost[3] 106-108 ms, cost[7] 156-163
  = 1.5x, down from the 1.72x of Sep 17). The f16 controller's shas equal the fixed arms' at both lengths in all six runs.
- **Turbo4 (the pick's cache): controller +3.0% at 300 on the canonical sha, a wash at 600 (28.6 / 29.1 / 29.1 vs 29.0)
  where it forks on timing** - the SPEC-lineage behaviour the q4 mint's 600 arm shows (`mint-controller-arm-is-statistical`).
- **Corpus (the Sep 17 table re-run, 7 prompts, 300 tokens, Turbo4, fixed 3 = mean of two arms):** the tax harness (LV 5,
  `LLAMA_SPEC_EV_DBG=1`, `LLAMA_DECODE_PROF=1`) gives fixed 29.46 vs {3,7} 30.87 = **+4.8%** (Sep 17: +1.1%); the same
  three arms at LV 3 without the debug lines give fixed 29.58 vs {3,7} **31.26 = +5.7%**: benchprompt +2.7, prose -3.2, chat
  -1.9, math +6.5, JSON +23.7, algorithms +3.0, story -1.7. The per-round DBG logging costs the CONTROLLER arm ~5% on
  benchprompt (29.3 vs 30.8) and the fixed arm nothing (29.97 vs 30.04) - the Sep 17 table understated the controller by
  about that. Shas: prose and story fork (as on Sep 17), the other five equal fixed 3.
- **Why it moved since Sep 17:** the ud deep round got cheaper (w8-decomp levers 3+4 and the q6_K head, Sep 18; the conv-carry
  fix at cap 7, Sep 18; TOPK_STREAM, Sep 19) and the chat-template lineage accepts better; free-form still pays 2-3%.

**DECIDED 2026-09-25 (owner: "I want all three. You don't need to run any further benchmarks rn"): (1) the controller PICKED ON UD - the two `LLAMA_SPEC_EV` manifest lines are `both|pick`, the ud proposed entry is a record comment, `PICK_DEPTH_EV=7` applies to the ud arms by construction (the multi-slot gate runs `PICK_SPEC_EV=0` in both arms, its ud refs stand); (2) `run-prod-pick.sh` `F16_DEPTH` default 4 -> 3 (the fixed-depth f16 form; under the controller both arms run cap 7 anyway); (3) the `PICK_ENV` overwrite fixed (`F16_PICK_ENV` saved before the turbo4 call; the header's `env :` line no longer carries `GGML_FA_TR` etc.). NO MINT YET (owner): the next mint is a NEW SPEC LINEAGE on ud (controller arm at 600 forks on timing, as q4's) and may move f16 width-3 shas through the `W3_NWG` fix; the pre-decision text follows.** ~~Decision = owner~~ (a SPEC-class manifest change on ud: the two `LLAMA_SPEC_EV` lines to `pick`, `PICK_DEPTH_EV=7` applies
by construction; the ud decode-kernel union is priced already, section 10). Separately, the harness's f16 reference depth
(`F16_DEPTH` default 4 in `run-prod-pick.sh`) is 6-9% below its own depth-3 form; moving the default to 3 changes the
mint's f16 reference numbers (a harness change, not a pick change).** HARNESS TRAP found on the way, unfixed: `run-prod-pick.sh`
lines 82-83 call `pick_env f16` then `pick_env turbo4`, and the second call overwrites the global `PICK_ENV` - the f16
arms have run under the TURBO4 flag set since 2026-09-07 (the header's `env :` line shows `GGML_FA_TR=9 GGML_FA_GQA_HEADS=4,6
TURBO_AUTO_ASYMMETRIC=0 ...`). `GGML_FA_TR`, `GGML_FA_TURBO_NWG` and `TURBO_AUTO_ASYMMETRIC` are type-gated in the source
(inert on f16); `GGML_FA_GQA_W3_NWG=13` is NOT (it applies to any GQA-reuse call at width 3, so f16 depth-2 / controller
width-3 rounds run nwg 13 instead of `GGML_FA_MM_NWG=8`); `GGML_FA_GQA4_NWG` needs gqa 4 (not this model). Every f16 sha on
record was minted under this env, so the fix (`pick_env f16` into a local, or save before the turbo4 call) is a
potential f16 width-3 lineage move and waits for the owner. Notes: `spec-verify-narrow.md` section 12.


**2026-09-18 MERGED (owner: "I am all for bringing both into prod"): the conv+carry+silu fusion takes 8 carry copies
(`exp/conv-carry-slots`) and the controller's pick-trace record/replay (`exp/spec-ev-replay`).** The q4 pick's block cap 7
had silently turned the fusion off since Sep 17 (n_rs_seq = draft max -> 8 conv-state copies per layer over the 6-source
cap; `spec-verify-narrow.md` section 11 - the "+4 ms target wait" of section 10 was this), ~1.5 ms of GPU per round;
the fixed rewrite fires on prod at depth 7 (`GGML_METAL_FUSION_DEBUG=2` at `-lv 5`: 432 fused dispatches per 9 graphs,
0 guard hits). Byte-identical. `LLAMA_SPEC_EV_TRACE` / `LLAMA_SPEC_EV_REPLAY` (flag table) make a controller run
deterministic for surgery: `run-specev-replay-gate.sh`. **Mint TAGs `prodpick-sep18-merge-{q4,ud}` (prod `1f8f42e2d`):
q4 f16 31.50 / 31.70 at 300 (`d2953fccfb41`), 32.69 / 32.72 at 600 (`441120c66064`); Turbo4 33.51 at 300 (`86213d038a29`),
33.26 / 33.12 at 600 (`9e49b3d13b31`); b1 14.16, MTP 22.60. ud (unchanged binary paths) f16 27.89 / 27.87 at 300
(`9c53aaade052`), 27.40 / 27.42 at 600 (`86b6e9b02cf0`); Turbo4 29.70 at 300 (`ce826d8a3cbd`), 28.80 / 28.71 at 600
(`7eaeffa2a01e`); b1 12.91, MTP 18.75.** Every sha = the Sep 17 chat-lineage mint; q4 Turbo4 600 +1% on the day, the
rest within noise (the controller gives part of the per-round gain back in narrower picks, section 11).

**2026-09-18 afternoon (owner: "merge the last 2"): `exp/iq4xs-lut` and `exp/q6k-head` MERGED (prod `4d4b3de2c` + `fe2d4648a`)
and three NEW flags promoted to the ud pick - `GGML_MM_SKINNY_Q5K=1` (the stored q5_K width-6..8 tile's plane folded into the
in-place integer), `GGML_MM_SKINNY_KQ2=1` (the q4_K/q5_K tiles decode the superblock header once per K-step) and
`GGML_MM_SKINNY_Q6K=1` (the q6_K lm_head tile reads its two tiles per step as a pair with packed wide loads; `w8-decomp-sep18.md`
levers 3+4 and the q6_K head section).** Byte-identical by construction; gated at fixed depth 7: round -3.3% and -0.8%
respectively; inert at the pick's depth 3 (the `-lv 5` route run `merge-0918-route` names `_q5k=1_kq2=1` / `_kq2=1` / `_q6k=1`
at depth 7 and no width-6..8 tile at depth 3). The same afternoon's REFUTED items stay routable: the iq4_xs table forms
(`GGML_MM_SKINNY_IQ4LUT=1..6`, a 64 B constant table is already in its best place) and the q6_K ext wide loads
(`GGML_MV_EXT_Q6K_WIDE=1`, +6% at width 4). **Mint TAG `prodpick-sep18-kqq6-ud` (prod `fe2d4648a`, binary 14:22): f16 27.65 /
28.21 at 300 (`9c53aaade052`), 27.56 / 27.50 at 600 (`86b6e9b02cf0`); Turbo4 29.88 at 300 (`ce826d8a3cbd`), 29.09 / 29.12 at
600 (`7eaeffa2a01e`); partial (fixed depth 7) 21.57 -> 23.22 (+7.7%: the width-8 path is where the flags live), MTP 18.89,
b1 13.08.** Every sha = the morning mint's; the depth-3 arms within the day's noise (Turbo4 600 +1..3%), as expected of
flags that only fire at widths 6-8. The q4 line is untouched (its q4_0 tensors run their own skinny SoA kernel; its q6_K/q8_0
tensors would take the tile at widths 6-8 under the same env - the flags are ud-only in the manifest).

**2026-09-19 (owner: "Go ahead" on the 2026-08-28 TOP_K hold, then "I would pick it"): `exp/topk-stream` MERGED and
`GGML_TOPK_STREAM=1` promoted to BOTH picks** - the drafter selector's `TOP_K [248320, width] -> 16` as a strip scan + one
merge dispatch (`topk-stream.md`): 837 -> 67 us at width 4, 1631 -> 116 at width 8; `draft_call` -0.8 / -1.5 ms, ud +0.6 /
+0.9%, q4 +1.0 / +1.9% at depth 3 / 7, shas canonical on every arm (BI: the op is a set, the text verify-gated). **Mint TAGs `prodpick-sep19-topk-{q4,ud}` (run 2026-09-23 on AC, prod `b2f47235a`, binary 09-19 09:13; the f16 arms ran under the
shared TAG `prodpick-sep19-topk`, server logs renamed per line): q4 f16 32.28 / 31.54 at 300 (`d2953fccfb41`), 34.18 / 33.12 at 600
(`441120c66064`), partial 22.01 (`95fb10b8e7da`), MTP 23.34, b1 14.74; Turbo4 33.09 at 300 (`86213d038a29`), **32.23 / 33.95 at 600
(`61c00439a03a` / `801cb0758d4e` - FORKED, see below)**. ud f16 28.73 / 28.79 at 300 (`9c53aaade052`), 28.35 / 28.27 at 600
(`86b6e9b02cf0`), partial 23.58, MTP 19.30, b1 13.38; Turbo4 30.02 at 300 (`ce826d8a3cbd`), 28.99 / 28.47 at 600 (`7eaeffa2a01e`).
Every sha = the Sep 18 mint's except the q4 Turbo4 600 arm, and that one is THE CONTROLLER, NOT THE KERNEL: (a) its two runs
forked from each other (a kernel change reproduces bit-exactly); (b) the spec-ev block histogram moved (Sep 18 `3:82 7:90`,
today `3:95 7:90` / `3:93 7:87`) with the width-3 block cost 95 -> 91 ms = the top-k saving, a marginal pick flipping kernel
family late in the 600-token text (the 300-token arm holds); (c) the same binary with `EXTRA=GGML_TOPK_STREAM=0` (the old
selector, mint TAG `prodpick-sep19-topk-q4-topk0`) gave `9e49b3d13b31` twice at 33.32 / 32.89; (d) the replay gate
(`run-specev-replay-gate.sh` TAG `topk-replay-0923`, EXTRA_A=GGML_TOPK_STREAM=0): the pick sequence recorded under the old
selector (`91090ee9be13`, 325 picks) replayed twice under the streaming top-k = `91090ee9be13`, 0 desync - byte-identical on the
same tokens; the control record under the old selector free-ran to `35abc5a8312e` (317 picks) and replayed to itself. RULE: a
controller arm's free-running sha is statistical (section 11 of `spec-verify-narrow.md`); a mint that moves ONLY a controller
arm is gated by the replay gate, and a timing win is expected to move it. t/s: both lines' f16 arms +2.5..4.5% on the day vs
Sep 18 (the gate said +1.0 / +0.6% - the rest is the day), ud Turbo4 within 1%. `run-prod-pick.sh` now takes `EXTRA` (env
appended after the pick env) and the replay gate `EXTRA_A` / `EXTRA_B`, both added for this check.**

**2026-09-23 (owner: "obviously we're going to want the fix in prod", then "do 1-3"): `exp/slot-ctx-classes` MERGED (`adea1cc69`) -
the multi-slot speculation fix** (`slot-mix.md` Resolution: the `GGML_MM_F16B` scratch was never reserved for the folded
per-sequence `[K,T,S]` matmuls - garbage logits, NaN drafter caches and the GPU hang at >= 2 slots since 2026-09-07), the Metal
sync guard `GGML_METAL_SYNC_TIMEOUT`, the slot-mix harness, and **the mint's new multi-slot arm** (`run-multislot-gate.sh`, called
by `run-prod-pick.sh`, `MULTISLOT=0` skips: 3 executors on 3 slots, f16, depth 1, per-slot shas vs the line's reference).
Single-sequence graphs never fold, so no one-slot sha can move. **Mint TAGs `prodpick-sep23-multislot-{q4,ud}` (prod `582cae336`,
binary 18:57, AC): q4 f16 32.22 / 32.28 at 300 (`d2953fccfb41`), 33.37 / 33.35 at 600 (`441120c66064`), partial 21.56
(`95fb10b8e7da`), MTP 22.71, b1 14.29; Turbo4 34.11 at 300 (`86213d038a29`), 33.89 / 33.82 at 600 (`9e49b3d13b31` TWICE - the
controller arm that forked on Sep 19 picked the replay-gated text both times); multi-slot arm PASS `fa07afbb6c44` /
`b5639c4c0996` / `68e5283468ff` (acc 75 / 56 / 67%). ud f16 28.19 / 28.20 at 300 (`9c53aaade052`), 27.67 / 27.72 at 600
(`86b6e9b02cf0`), partial 23.09, MTP 18.82, b1 12.98; Turbo4 29.84 at 300 (`ce826d8a3cbd`), 28.96 / 29.09 at 600
(`7eaeffa2a01e`); multi-slot arm `fa07afbb6c44` / `a3c90139bbfd` / `68e5283468ff` (acc 75 / 100 / 75%) = THE UD LINE'S FIRST
MULTI-SLOT RUN, now its reference.** Every one-slot sha = the Sep 19 mint's; the ud pick arms read ~2% under Sep 19 with identical
shas (evening thermal, the Turbo4 arms are on the Sep 19 numbers). The slot-mix baseline (`run-slot-mix.sh`, this branch's
original purpose) ran right after with speculation on - `slot-mix.md`.

**2026-09-24 (owner, after the tradeoff walk-through: "Cache is fine but at the end of the day the quality of the output is what
matters ... we've been using the reference KLD as the proxy. But for now, I'll go with your recommendations"): `exp/ctx-classes`
MERGED (prod `e12330da1`) - the per-slot context work (`per-slot-ctx.md`), and `GGML_FA_GQA_WMIN_MS=1` + `GGML_FA_GQA_WMIN_KVMIN=8192`
promoted to the q4 pick as NUM-TG (proposed on ud until its own KLD pair is priced).** The flags route multi-stream FA calls
over 8K cells at verify widths 1-2 onto the GQA tiles: a 96K coordinator beside 3 executors goes 7.5 -> 11.5 t/s (executors
7.8 -> 12.1 per stream, mix round 225 -> 146 ms), 5 slots at width 1 +35%. Every one-slot call keeps the width >= 3 rule and the
short-extent multi-slot arm runs under the 8K threshold, so no minted sha can move; what moves is multi-slot width-1/2 text over
8K - pairwise 0.0022 / 98.9% same-top vs the old route, but the float64 node reference (1.9e-4 vs 3.4e-4 from exact) and the
f16-cache KLD (0.0090 vs 0.0107) both put the NEW route closer to the truth (skill step 4b = the method). The per-stream KV extent
input (lever 1) is byte-identical and inert, kept as infrastructure. **The mint's multi-slot call now passes `LONG=1`** (a 32K
Turbo4 coordinator + 3 executors, ~4 min per line, `REF_LONG_{Q4,UD}` in `run-multislot-gate.sh`); post-merge on the prod
binary both lines PASS both arms (q4 on the flags row, ud on the old route's row; TAGs `postmerge-0924-{q4,ud}`). **The ud line
PRICED the same afternoon and the flags taken on ud too (owner: "Take them on ud"):** pairwise 0.00238 / 98.77% vs the old route (= the
q4 class), vs the f16 cache old 0.0105 -> new 0.0091 by the perplexity tool, and PAIRED over the same 12,276 positions
(`kld-fisher.py`, three base files) -0.0001 ± 0.0006 = indistinguishable, the body favours the tile by 12%, the same-top slip is
81 vs 59 discordant tie-margin flips (p ~ 0.06); `REF_LONG_UD` = the flags row. **Mint TAGs `prodpick-sep24-gqawmin-{q4,ud}`
(prod `124888856` / `bce0a1335`, binary 11:45, HOT AMBIENT - the box was in a 27-30 C room, a SHA mint): q4 f16 31.54 / 32.31 at
300 (`d2953fccfb41`), 31.93 / 33.43 at 600 (`441120c66064`), partial 21.74 (`95fb10b8e7da`), MTP 22.89, b1 14.48; Turbo4 33.56 at 300
(`86213d038a29`), 32.62 / 33.45 at 600 (`ae44d18ca4a9` / `9e49b3d13b31` - the controller arm forked: the first run's block
histogram [3:106 5:1 7:81] vs the second's [2:1 3:90 7:89], a pick diff before any text diverged; the second run = the replay-gated
text; replay gate TAG `replaygate-0924-gqawmin`, see `per-slot-ctx.md`); multi-slot short arm PASS, long arm PASS on the flags row.
ud f16 28.56 / 28.55 at 300 (`9c53aaade052`), 27.92 / 28.03 at 600 (`86b6e9b02cf0`), partial 23.38, MTP 18.54, b1 12.87; Turbo4 30.32
at 300 (`ce826d8a3cbd`), 29.45 / 29.36 at 600 (`7eaeffa2a01e`); multi-slot short arm PASS, long arm PASS on the flags row
(mix coordinator `ef89fa0c0a9c`).** Every one-slot sha = the Sep 23 mint's on both lines, as the flags' construction requires.

**2026-09-24 evening (owner: "Just go for it", then "I don't see the point in reserving it for turbo4"): `exp/fa-gqa-w12-ss`
MERGED (prod `ee10da4a4`) - `GGML_FA_GQA_WMIN=1` on both lines, the GQA decode FA tile from width 1 on every cache, stream count
and extent.** The morning's "8-row tile at gqah=1" was a mislabel: the one-stream width-1/2 route was the VEC kernel
(`GGML_FA_VEC_MAX=3`; no `fa-route:` line = the vec getter), and the gqah=1 tile is byte-identical to the GQA tile at widths 2
and 4 (`per-slot-ctx.md` Resolution). Per call, one stream: Turbo4 0.19-0.28x, f16 0.20-0.76x of the vec call at 8K/100K; the
tile is the closer kernel to exact (2.0e-4 vs 3.7e-4 relRMS per layer). Gates: FLASH_ATTN_EXT 4869/4869 x4; e2e ABAB x2 both
lines (no-spec f16 +1..5%, MTP depth 1 +3..4%, Turbo4 no-spec +4..8%); KLD width-1 pairs vs the vec route = the width-2 class
(median 1.7-1.9e-4, same-top 98.9%). **Mint TAGs `prodpick-sep24-gqaw12-{q4,ud}` (prod `d4c0d1b64`, binary 17:56, HOT AMBIENT
27 C, evening - a SHA mint): q4 f16 31.99 / 31.07 at 300 (`d2953fccfb41`), 33.10 / 33.05 at 600 (`441120c66064`), partial 21.40,
MTP 23.44, b1 14.32; Turbo4 33.89 at 300 (`86213d038a29`), 33.54 / 33.59 at 600 (`9e49b3d13b31` x2 = the replay-gated text),
NEW ARM `turbo4-b1-300` (the Turbo4 no-spec anchor) 14.13 (`7c5254d01b12`, first record); multi-slot short arm PASS; long arm:
the executors-alone shas MOVED onto the mix-phase shas (`67b0b590dd7b d5fa80109900 eae23bbebec0` - their 512-cell width-2 calls
left the vec kernel too, so the executors' text no longer depends on a long coordinator beside them; `REF_LONG_Q4` re-pinned),
solo and mix held. ud f16 28.12 / 28.03 at 300 (`9c53aaade052`), 27.67 / 27.54 at 600 (`86b6e9b02cf0`), partial 22.97, MTP 18.92,
b1 12.77; Turbo4 29.94 at 300 (`ce826d8a3cbd`), 28.72 / 28.91 at 600 (`7eaeffa2a01e`), `turbo4-b1-300` 12.95 (`d180ae89f168`,
first record); long arm PASS on the flags row (ud's executors-alone text already equalled its mix text); short arm: slot 2
(02-prose-creative, f16, 16 tokens) `a3c90139bbfd` -> `ff519f555a75` = the f16 width-2 route at 512 cells (summation order only;
stable on 3 reruns, re-pinned), slots 1 and 3 held.** Every one-slot sha on both lines = the recorded lineage.


**2026-09-18 midday (owner: "go ahead"): `exp/skinny-gen-bsplit` MERGED (prod `b2878ceaa`) - the skinny B-split on the generic
skinny tile, i.e. the UD line's width-6..8 verify path finally takes `GGML_MM_SKINNY_BSPLIT=2` (it had been in the env and inert
there since Sep 7; `w8-decomp-sep18.md` lever 1): ud fixed-width-8 round 174.5 -> 169.5 ms (-2.9%), byte-identical. Inert at the
pick's depth 3 by construction. **Mint TAG `prodpick-sep18-genbsp-ud` (prod `b2878ceaa`, binary 11:06): f16 27.94 / 27.95 at 300
(`9c53aaade052`), 27.48 / 27.43 at 600 (`86b6e9b02cf0`); Turbo4 29.08 at 300 (`ce826d8a3cbd`), 28.81 / 28.10 at 600
(`7eaeffa2a01e`); partial 21.57, MTP 18.78, b1 12.94.** Every sha = the morning mint's; t/s within the day's noise (Turbo4 300
-2%, its 600 r1 = the morning number). The q4 line is untouched (its Q4_0 tensors run their own skinny SoA kernel; the generic
tile would only reach its q6_K/q8_0 tensors at widths 6-8, same env, no re-mint).

**2026-09-17 evening, A NEW SHA LINEAGE ON BOTH LINES (owner: "the benchprompt is a clear question and what we want
is its answer"): every benchmark prompt is chat-templated.** `perf/pick.sh` `pick_prompt` renders one user turn,
thinking off, byte-identical to the server's `/apply-template` (verified on benchprompt, the corpus prompts and the
96K prompt; the template trims the content, so a file's trailing newline goes); the mint, corpus and long-context
harnesses read every prompt through it (`PICK_CHAT=1` default; `PICK_CHAT=0` = the raw lineage below, kept for
comparison only). Why (`benchprompt-framing.md`): raw greedy completion of "instruction + material" is the regime
where the instruct model restarts and loops (the raw q4 benchmark text had restarted once since the Aug 28 acch
mint; two corpus prompts emitted EOS first on a trailing newline), and under the template both lines give complete
answers on every prompt. **Mint TAGs `prodpick-sep17-chat-{q4,ud}` (prod `b3f50dc24`, machine 3% under Sep 16 on
both batch-1 anchors): q4 (with the adaptive-depth controller) f16 31.53 / 31.40 at 300 (`d2953fccfb41`), 32.68 /
32.62 at 600 (`441120c66064`); Turbo4 33.45 at 300 (`86213d038a29`, acc 65.7%), 32.66 / 33.12 at 600
(`9e49b3d13b31`); b1 14.20, MTP 22.37. ud (fixed depth 3) f16 27.90 / 27.88 at 300 (`9c53aaade052`), 27.23 / 27.47 at
600 (`86b6e9b02cf0`); Turbo4 29.69 at 300 (`ce826d8a3cbd`, acc 73.5%), 28.69 / 28.77 at 600 (`7eaeffa2a01e`); b1 12.97,
MTP 18.60.** Every arm repeats its sha; the partial-env arm now runs fixed depth 7 (21.45 / 23.02, a reference only).
Corpus at the pick (`chat-sep17-corpus-*`, LV 3, all nine prompts live again): **q4 controller 34.70 vs fixed 3
32.12 (+8.0%; math +12%, JSON +35%, free-form -2.5..+4.8%, 7 of 9 texts identical between the two); ud 29.77.**
96K (`chat-sep17-96k-*`, 600 tokens): q4 20.72 t/s, acc 50.6%, prefill 1045 s (`de1c95b50bd8`); ud 19.36, acc 53.7%,
prefill 1101 s (`a52798bd009e`). Acceptance is up on every arm vs the raw lineage (q4 Turbo4 300: 65.7 vs 60-61%; ud
73.5%); the UD f16 arms gain the most t/s (27.9 vs 24.2 at 300). The raw-lineage records below this entry are
history: their shas gate `PICK_CHAT=0` runs only.

**2026-09-17 (owner: "time we flipped the switch on adaptive depth spec"): + `LLAMA_SPEC_EV=1 LLAMA_SPEC_EV_WIDTHS=3,7`
on the q4 line, block cap 7 (`PICK_DEPTH_EV`)** - the expected-value verify-depth controller of Sep 7, gated today on
prod as `spec-verify-narrow.md` section 10 (harness `run-specev-pick-gate.sh`, diagnosis `run-specev-tax.sh`). The
decode-kernel union its rounds run is priced pairwise at every width on both lines (new: the q4 width-6..8 skinny
route 9e-6 / 99.976% vs the q4 width-4 decode base, `q4-decode-kld.md`); the composite has no direct KLD (one width
per perplexity run) and is bounded by the worst row. **8K corpus, fixed 3 vs the controller: q4 hybrid-as-built +7.9%,
widths {3,7} +10.7% (math +25%, JSON +35%, benchprompt/chat/algorithms +1..+3%, prose -3%, story -7%); ud hybrid
-2..-4%, widths {3,7} +1.1% (JSON +13%, math +5%, free-form -3..-7%) -> picked on q4, `proposed` on ud (owner's call:
a wash there).** Why: the (7,7) round pays when it fires (q4 131 ms / 6.2 tok = 47 t/s vs 29.7 at width 4) and the
only cost is the block-8 draft on rounds that verify 3 (+6.7 ms: drafter +4.4, the Sep 7 number, plus +4 ms on the
target's wait, unexplained); the Sep 7 +14% halved because the width-4 round got 5% faster since (Sep 9-16) while the
deep rounds did not; ud's width-8 round is 1.72x its width-4 round (178 vs 103 ms; q4 1.42x) - the UD lever is the
width-6..8 verify path, not the controller. Widths 4-6 and 1-2 removed from the controller's choice set: the
intermediate widths returned nothing on free-form, the narrow ones lose. Rebuild-on-width-change and the async inject
were both refuted as costs (`dec_sub_tg` and the decode profiler's reuse phase identical in every arm). A SPEC
lineage on q4: math/JSON shas hold, free-form shas fork at the width crossings; the fixed-depth arms of every
controller harness opt out with `PICK_SPEC_EV=0`. 01-code-explain emits EOS first on raw `/completion` on today's
pick and is excluded like 07. Own-text agreement (four free-form prompts, each corpus vs fresh q8_0 logits): the
controller's text 0.0606 / 90.9% same-top vs the fixed-3 text 0.0566 / 91.8%, within 1 sigma of ~2000 positions, the
weights' own price dominating both (do not put prompts in an agreement corpus: under an instruction line the model scores
the code that follows at PPL ~1000, 1.26 without it - the instruction tokens, not the code; section 10). 96K: 21.06 vs 20.82 t/s (+1.2%) on the long prompt's free-form summary, prefill
identical. **Mint TAG `prodpick-sep17-specev-q4b`** (prod `40ba3dc50`+, every sha canonical - benchprompt's text
holds under the controller at both lengths; k 7 on 3-27 rounds per arm, block 8 drafted on ~40% of rounds): **f16
30.47 / 30.37 at 300 (`822ce37ce2e5`), 32.97 / 32.30 at 600 (`5f32a6b9d371`); Turbo4 33.43 / 33.53 at 600
(`b40a84e252af`, was 32.48 / 32.39 on Sep 16), 31.45 at 300 (`04ada3a4de10`, was 30.51); b1 14.66 (14.67 on Sep 16,
same machine state); MTP 23.06; the partial arm now runs fixed depth 7 (22.36, no longer comparable).** The first
mint under this tag (`prodpick-sep17-specev-q4`) ran the controller with block cap 3 by a harness bug (the global
`PICK_DEPTH` instead of the line's `PICK_DEPTH_LINE`; every arm = the controller confined to width 3, shas canonical,
t/s = Sep 16) and is void; the harness now refuses a cap below 7 on a line that picks the controller. The UD pick is
unchanged (no re-mint).

**2026-09-16 late (owner: "Pick it"): + `GGML_MM_SKINNY_GEN=6` on the UD line** - the generic skinny MMA tile over the
stored SoA rows at verify widths 6-8 (`w6-verify-cliff.md`, merge `148aaa294`): the UD line's Q4_K/Q5_K/IQ4_XS decode
kernels covered widths 3-5 and widths 6-8 ran the ext SoA reader as two weight passes (depth 5/6/7 at 8K = 16 t/s vs
27.8 at depth 3); the tile is one pass: **verify round -24% at widths 6-8 (8K), -15% at 96K (width 6); depth 5 at 8K
16.2 -> 20.5-20.8 t/s.** Numerics: the first form ran the stored q4_K reader with its exact-scale function constant
UNSET (upstream's half d/16 quotient, a deterministic 5e-4 pairwise KLD - one chaotic position - found by the
Fisher-metric analysis `perf/kld-fisher.py` and proven at the op level by `LLAMA_MM_DUMP` + `perf/mm-dump-compare.py`
against an f64 reference from the rows' own header plane: reader 1.6e-7, unset tile 2.5e-3, fixed tile 2.8e-4 = the
half A tile); **with the constant set the tile is the pick's own decode class: 2.7e-5 mean / 99.910% same-top vs
the width-4 decode base (the reader 99.914), paired bf16 a wash; NUM-TG in name only (not byte-identical).** Inert
at depth 3: the gate on prod - ud f16 300 `73ea53bbe98f`, ud Turbo4 300 `9128633c6cfa`, q4 Turbo4 300
`04ada3a4de10`, and the UD depth-5 arm on the manifest alone 20.49 t/s at `9128633c6cfa` (= the depth-3 canonical
text: depths 2, 3 and 5 now share it; depth 4's width-5 kernels are the odd text `7e9e464feffb` - PRICED 2026-09-17 at 5e-6 / 99.943% same-top vs the width-4 decode base, i.e. a summation-order tie, `w6-verify-cliff.md` last section). Pays under
variable-width speculation (`LLAMA_SPEC_EV`). The float-product form was refuted (slower than the reader, same
deviation). Owner on the sha ladder: "it won't matter once we go variable width" - the KLD/Fisher view, not shas,
gates that pick.

**2026-09-16 night (owner: "bring this to prod", for adaptive speculation): + `GGML_FA_Q24_ROWS=12`** - the 24-row
decode FA tile at every GQA6 verify width (`fa-decode-tile24.md` widths section, merge `a5fb03c17`): a per-width tile
plan dispatched as up to three grids into the one reduce - width 3 = one 24-row tile (-18% per call at 96K, -14% at
8K), width 5 = two 16-row O-resident tiles (`qtl4w16o` / `qtnw16o`, -18% / -15%), width 6 = 24 + 16 (-9% / -11%);
a padded 24-row tile costs a full one and the tiles add nearly serially (one threadgroup per core), so the plan is
the cheapest cover. Bitwise identical to the pick's routes in both numerics classes, e2e shas equal at depths 2/4/5.
**Inert at the pick's depth 3** (width 4 keeps its own dispatch): the shas do not move and there is no re-mint; the
post-merge gate on prod - ud f16 300 `73ea53bbe98f`, ud Turbo4 300 `9128633c6cfa`, q4 Turbo4 300 `04ada3a4de10`.
macOS 27 arrived the same day: the embedded kernels compile under the new OS compiler with every sha canonical and
the FA per-call numbers within 1%; b1 13.35 (the 11.97 read at 35 minutes uptime was machine state). Open on branch
`exp/w6-verify-cliff`: depth 5 on the UD line runs at 16 t/s at 8K against 24-25 at depths 2-4 - the UD SoA
matmul kernels (Q4_K / IQ4_XS / Q5_K) exist at widths 3-5 only, width 6 runs the ext SoA reader as two passes of three
columns; probe 1 on the branch (the generic skinny tile over the stored rows, `GGML_MM_SKINNY_GEN=6`) = depth 5
15.85 -> 19.6-20.1 t/s, byte-identical, adoption = owner.

**2026-09-16 evening (owner: "Of course I'll pick it"): + `GGML_FA_Q24=1 GGML_FA_Q24_QR=0`** - the 24-row Turbo4
decode FA tile (`fa-decode-tile24.md`, merge `fd92a4421`): the GQA6 route's 6 heads x 4 tokens in one threadgroup,
each dequantized K/V tile feeding three query tiles instead of one (instr/GFLOP 10.5 -> 6.5, MMA issue 44 -> 59% of
cycles), with the O accumulator register-resident (the scratch form's O round trip does not fit 32 KB at 24
rows) and the split width inherited from the route (`GGML_FA_TURBO_NWG=20`). **BYTE-IDENTICAL end to end** - the
canonical Turbo4 shas hold at 8K (`9128633c6cfa`) and 96K (`98f184a20a9c`), so no re-mint of shas, only the t/s
record. Per decode FA call -18.3% at 96K, -17% at 24K, -13.5% at 8K (verify width 4 only; widths 3/5/6 keep their
routes); **verify round 139.8 -> 132.8 ms (-5.0%), decode 19.10 -> 20.10 t/s (+5.2%) at 96K on the same text**,
flat at 8K. The 40-way split (`GGML_FA_Q24_NWG=40`, `GGML_FA_NWG_MAX=64`: the reduce now takes up to 64
partials) is -1.5% more per call at 96K but a lineage move that gained nothing e2e - a dormant knob. Also merged:
the GQA-reuse route gated below head size 512 (a latent bug of the f16 GQA route at head sizes no model in use
has, found by the FA suite under the Turbo4 env). **The first mint moved the q4 line's Turbo4 600 sha: the q4 pick
runs `GGML_FA_TR=7` (`qtnw`, folded norms, KLD-priced) and the tile existed only in the TR=9 class, so the route
silently swapped the line's numerics for the exact ones (2e-6 from an f64 reference where `qtnw` is 5e-4 - better,
and not sanctioned). Fixed the same night (merge `4bc9c44c8`): `qtnw24` for TR 7, class-aware route, q4 gates back
to `b40a84e252af` / `04ada3a4de10`; on the q4 class the tile is -12.7% per call at 96K. Rule: a sha gate on one line
gates nothing on the other - the lines run different FA numerics forms.** Mint TAG `prodpick-sep16-q24` (UD arms,
first pass, canonical) + `prodpick-sep16-q24-q4b` (q4 arms after the fix): **ud Turbo4 27.45 / 27.54 at 600
(`1cc5db08a744`), 27.91 at 300 (`9128633c6cfa`); q4 Turbo4 31.92 / 32.01 at 600 (`b40a84e252af`), 29.86 at 300
(`04ada3a4de10`)** - every sha canonical, no lineage move; the b1 anchors read 13.06 ud / 14.06 q4 against 13.30 /
14.67 at the morning mint (the machine 2-4% slow after a day of GPU runs), which is the whole of the t/s gap to the
morning's Turbo4 numbers; the tile's own e2e price is the 96K pair in `fa-decode-tile24.md` (round -5.0%).

**2026-09-16 (owner: "I'll take the flag"): + `GGML_FA_TURBO_NWG=20`** - the split-K width of every Turbo4
batched FA route (the pick's `GGML_FA_MM_NWG=8` stays for the f16 routes). Found on the way to the long-context
inventory (`longctx-inventory-sep15.md`): the grid of the GQA6 decode route is 3 x 4 x nwg threadgroups, and 240
in flight hide the staged-table latency that 96 do not - per decode FA call -21% at 96K, -20% at 24K, -16% at 8K
(width 4), width 5 -12%, width 3 -2..-3%, width 6 flat; **verify round -6.8% at 96K (151.9 -> 141.5 ms, 16.97 ->
18.86 t/s on the UD line), -0.8% at 8K.** A LINEAGE MOVE on the Turbo4 line: the reduce sums the partials with
`simd_sum`, so the Turbo4 shas move (UD 8K 300 `a409bb1b45df` -> `9128633c6cfa`); kernel numerics unchanged, the
f16 shas and prefill untouched. Mint TAG `prodpick-sep16-nwg20-{ud,q4}` + `-{ud,q4}-turbo` (prod `dee5d619d`, every f16 arm canonical, the
Turbo4 arms on the new lineage): **ud** f16 24.23 / 24.23 at 300 (`73ea53bbe98f`), 25.32 / 25.33 at 600
(`5e76afaba36c`), partial 21.20, MTP 19.06, b1 13.30; **Turbo4 27.97 / 27.91 at 600 (`1cc5db08a744`, new),
28.24 at 300 (`9128633c6cfa`, new)**; **q4** f16 30.21 / 30.22 at 300 (`822ce37ce2e5`), 32.39 / 32.38 at 600
(`5f32a6b9d371`), partial 25.86 (`9ad7e023c6ab`), MTP 22.92, b1 14.67; **Turbo4 32.48 / 32.39 at 600
(`b40a84e252af`, new), 30.51 at 300 (`04ada3a4de10` - UNCHANGED: the rounding did not bite on that
trajectory)**. The b1 anchors sit 6-7% above the Sep 11 mint on both lines (13.30 vs 12.49, 14.67 vs 13.69), so
absolute deltas against Sep 11 are mostly machine state; the lever's price is the interleaved per-round number.


**2026-09-10 (owner: "merge and mint"): small-op fusion `GGML_FUSE_SMALL=63` MERGED but NOT in the pick - the mint found an intermittent sha change (~1 run in 10 on the 600-token arms, a race the 16-arm gate never hit); ROOT-CAUSED the next morning (a fused group's output allocated after the group's inputs were freed - the twin tail written over the dead residual) and FIXED (alias guard + allocation fix), plus a second real bug on the way (decode synchronized before writing a reused graph's inputs only under pipeline parallelism; the drafter's async inject wrote under a running graph), MERGED 2026-09-11 (owner: "bring it into prod") with **`GGML_FUSE_SMALL=60` PICKED on both lines: ud +1.6/+1.8%, q4 +2.1/+2.0% e2e ABAB x2, shas canonical**; the f16 twins (mask 63) stay off - a drafter-side trace divergence under twins + add+norm is documented and open, see `small-op-fusion.md` 'from the drafter's side'**. Mint TAG `prodpick-sep11-fuse60` (prod `01e91ce63`, every arm canonical on both lines, 0 guard hits): ud pick 23.27 / 24.29 / 24.33 (300 / 600 / 600-r2), partial 20.31, b1 12.49, Turbo4 26.17 / 26.10 at 600, 25.90 at 300; q4 pick 28.76 / 30.99 / 30.93, partial 24.72, b1 13.69, Turbo4 30.41 / 30.36 at 600, 28.67 at 300; the day sits ~2% under Sep 10 on every arm (machine state), the ABAB deltas are the price - the cache-resident
elementwise/norm/gate kernels between the matmuls, fused so that ~550 of the ~1750 target decode dispatches
per round (and their barrier drains) go away: f16 twins of the norm/swiglu outputs replace the per-matmul
activation casts, the gated norm, the residual add+norm, the delta-net gate chain folded into the GDN
kernel, concat+conv+carry+silu in one kernel. Byte-identical by construction and by gate: every bit
reproduces the canonical shas on both lines; ABAB x2 on the Turbo4 arms **+2.1/+1.9% ud, +2.4/+2.1% q4
at 600/300** (27.20 -> 27.78 / 26.98 -> 27.48 ud; 31.51 -> 32.25 / 29.71 -> 30.35 q4). Branch
`exp/small-op-fusion` (unmerged). Read `small-op-fusion.md` first for the two traps that matter beyond this
branch: a fused kernel may read only its own node's sources (the graph allocator recycles everything else -
a use-after-free by graph lifetime; cross-node fusions are a pre-allocation graph rewrite), and
`PICK_PROPOSED=1` enables every proposed entry at once, so a gate for one flag passes it explicitly
(`run-fuse-gate.sh`). The profile parser fix in the same branch files the 3D decode activations under decode;
the Sep 06 census snapshots are missing those rows.

**2026-09-09 evening (owner: "Let's bring it in"): two byte-identical decode-side copy fixes,
`GGML_MV_Y16_CVT=1` (the per-op f32->f16 activation copy through the contiguous cast kernel instead
of the generic one-element-per-thread copy) and `GGML_SSM_CONV_WB=1` (the K conv-state carry copies
fused into the decode ssm_conv kernel), in both lines' manifests. Stacked ABAB x2: +3.3/+3.1% q4,
+2.8/+2.0% ud at 600/300, every sha identical. Mint TAG `prodpick-sep09-copies-{q4,ud}` (prod
`9e7a84ade`): q4 f16 28.80/28.83 at 300 and 30.88/30.84 at 600 (shas 822ce37ce2e5 / 5f32a6b9d371,
canonical), Turbo4 30.57/30.49 at 600, 28.81 at 300 (de24d885043f / 04ada3a4de10), batch-1 13.86;
ud f16 22.95/23.22 at 300 and 24.11/24.23 at 600 (73ea53bbe98f / 5e76afaba36c, canonical), Turbo4
26.39/27.11 at 600, 27.00 at 300 (7f39f71e9d95 / a409bb1b45df), batch-1 12.64. The f32-activation
kernels and the width probes stay env-gated as refuted experiments; the method, the profiler's
static issue column and the span rule for small ops are in `perf/agx-backend-access.md`.
The fastest known configuration. **Every one of these env flags defaults to off/upstream
in the source, so a forgotten flag is silent - you get a slower number, not an error.**

**Moved 2026-08-28 (owner's decision, "pick this for now"): dflash n4 + the SoA scalar
kernels + repack side buffer**, from the long-standing n6+skinny point. 25.632 t/s at
n_predict 600 vs that point's 22.9 (`m4-width5-crossover.md`, commit `b4792fe67`).
Accepted with it, explicitly for now: the repack side buffer's weight-residency cost
(`repack-inplace.md` is the fix path) and the half-product numerics (byte-identical to
the skinny incumbent on the measured trajectories; the incumbent MMA was already
half-accumulate).

**Extended 2026-08-28 morning (owner's decision, "add it"): + `GGML_MV_SOA_WL_XL=1`**,
which routes both 248320-vocab lm_heads (target verify AND drafter, both width 5) to
w5r4h via the whitelist extension plus the SoA creation pin: **+3.04% e2e in the A/B**
(`shortk-head.md`). Canonical numbers with the flag in, `run-prod-pick.sh` TAG
`prodpick-aug28-xl`: **27.67/27.80 t/s at n_predict 300** (pre-XL anchor 26.847),
**25.79/25.74 at 600**, batch-1 12.97 unchanged, and the 300-unit output sha is the
canonical `9ad7e023c6ab` - output identity holds against the whole slope-sweep record.

**Extended again 2026-08-28 afternoon (owner: "pick get_memcpy"): +
`GGML_METAL_GET_MEMCPY=1`**, which performs the per-round logits readback as a
memcpy after the sync wait instead of upstream's blit-behind-the-graph: **+3.3% e2e
in the interleaved A/B, byte-identical** (`cpu-round-overhead.md`, commit
`116bf753c`). Canonical mint TAG `prodpick-aug28-gmc` (commit `44e49bc90`):
**27.02/27.55 at 300, 25.75/25.80 at 600, batch-1 12.46**, all shas canonical.
**Read this mint with its drift caveat**: the b1 anchor - GMC-insensitive at +0.4% -
came in 4% under the morning's 12.97, and the same config read 26.06/26.45 at 600
two hours earlier, so the machine ran slower for this mint. **The drift was then
chased and every single-mechanism explanation was REFUTED same day** (TAG
`prodpick-aug28-gmc-cooled`: 25.32/25.63 at 600, b1 13.04): sleep (pmset log: zero
events in any benchmark window), display state (the pmset display log brackets
every harness window ON to the second - each harness's `caffeinate -u` wakes the
panel, confirmed by eye), thermal (b1 RECOVERED after idle while spec-600 did not,
and b1 had also dropped after an earlier idle), and memory pressure (21.7 GB free,
compressor 1.6 GB, swap 108 MB after ~20 server cycles). Verdict: same-config
absolutes wander +/-2-4% within one day with unattributed structure. **Size levers
ONLY from within-harness interleaved deltas** (how the +3.3% was measured); treat
canonical mints as anchors carrying the day's spread, and record the mint-adjacent
b1 as the machine-state anchor every time.

**Extended a third time 2026-08-28 evening (owner: "do the others"): + the drafter
stack `DFLASH_FUSED_INJECT=1 DFLASH_ASYNC_INJECT=1 LLAMA_DRAFT_WINDOW=1024`** - the
encoder fc+norm runs inside the injection graph, process() goes submit-only, and the
drafter attends over a 64-sink + 1024-window KV instead of the full context
(acceptance IMPROVES, 50.1 vs 49.8; the ring stores enc-width feature rows in fused
mode so all three compose): **+1.87% e2e in the interleaved A/B (stack 26.216/26.279
vs ctrl 25.80/25.731 at 600), +0.73% of it on top of the window alone; every arm's
sha canonical, including the 300-unit gate that exercises the ring rebuild through
the fused graph** (`drafter-graph-count.md`, branch `drafter-fused-inject`,
harness `run-draft-window.sh`). Canonical mint TAG `prodpick-aug28-drafter`:
**28.60/28.39 at 300 (acceptance 57.5, up from 55.7 - the window helps acceptance
at 300 units too), 26.27/26.22 at 600 (acc 50.1), batch-1 anchor 12.98** (healthy,
matches the morning's 12.97/13.04 - this mint carries no drift caveat), all shas
canonical. Vs the cooled gmc mint at comparable b1: +2.4% at 600.

**Extended a fourth time 2026-08-28 night (owner: "I will absolutely take the
prefill win"): + `GGML_MM_ACC_HALF=1`** - half-accumulate mul_mm for all q4_0 f32
matmuls at mm widths (in-server: prefill and large batches; decode's skinny/mv paths
untouched): **prefill 67.7 -> 62.5 s = +8.3%, ~9% faster than dflash_mlx's 68.0 on
the same prompt.** Priced and accepted: mean KLD 0.05397 -> 0.06031 (+0.006, ~1/8 of
Q4_0's own quant cost), Same-top-p -0.86 pt, no pathologies (`prefill-decomp.md`,
branch `mm-acc-half`, TAG `kldacch-aug28`). **THIS CHANGES PREFILL NUMERICS AND
STARTS A NEW CANONICAL SHA LINEAGE** - the old shas `9ad7e023c6ab` (300) /
`3776c0adb7ee` (600) gate pre-acch configs only. **Mint TAG `prodpick-aug28-acch`
(commit `c6f15e1b4`): canonical shas `95eb7e65977e` (300) / `6678b0507d41` (600);
the b1 no-spec arm emits the SAME 300 sha (losslessness holds within the lineage)
and the partial-env arm still emits the old `9ad7e023c6ab` (the lineage splits
exactly at the flag). b1 anchor 12.980 - identical to the morning's 12.979:
machine clean, decode untouched by acch.** TRAP: the mint's spec-arm t/s
(25.5/26.6 at 300, 29.0/29.2 at 600) are NOT comparable to prior mints - the
TEXT changed, and acceptance is a property of the text (new texts draft at
51.4%@300 / 58.2%@600 vs 57.5/50.1 before; the 300/600 acceptance ordering
INVERTED). Across sha lineages, only the b1 anchor and interleaved same-config
A/Bs compare; acch's real effect is prefill 67.7 -> 62.5 s. The losslessness
gate itself is unchanged: drafting changes must hold the CURRENT lineage's shas.

**Extended a fifth time 2026-08-30 (owner: "prod it"): + `GGML_MM_N64=1`** -
the half-accumulate Q4_0 mul_mm uses a 64x64 tile only at width 512, M >= 4096,
and K <= 6144. The route halves repeated A dequant/staging without taking the
long-K down projection or small-M grids. Full 8288-token server A/B, mirrored
base/n64/n64/base with 30 s cooldowns: **63.582 -> 62.786 s, +1.27% throughput
and -796 ms TTFT.** Both n64 arms were within 6 ms; every arm had SHA
`e9dd82def28c` and 80% draft acceptance (`mm-acch-n64.md`). This changes no
numerics and does not mint another SHA lineage.

**Extended a sixth time 2026-08-30: + `GGML_MV_SOA_W3=1`** - a dedicated
4-row x 3-column, two-simdgroup K-split SoA kernel removes the width-3 hole:
real-model width-3 latency falls **107.2 -> 80.7 ms**, and fixed DFlash depth 2
improves **19.613 -> 23.553 t/s (+20.09%)** over four balanced server runs.
`GGML_MV_SOA_PIN=1` makes first-use layout deterministic for an adaptive process
(`m4-width3-r4kp.md`).

**Extended a seventh time 2026-08-30: + `GGML_MV_SOA_PIN=1` and
`GGML_MM_SKINNY_SOA=1`** - the skinny width-6..8 kernel now consumes that same
persistent SoA layout, removing the last layout-order hole. Fixed DFlash depth 5
(verify width 6) improves **22.122 -> 24.295 t/s (+9.82%)**, byte-identical; the
fixed depth-4 canonical arm is flat because it verifies width 5 (`skinny-soa.md`).

**Extended an eighth time 2026-09-02 (owner: "adjust the cutoff as you see fit"):
`GGML_FA_VEC_MAX=3`**, was 5 - see the flag row; the pick's shas held (every full
depth-4 draft verifies at width 5) though one of five corpus prompts forks at depth 4, and
depth 3 now emits the same canonical text 4.7% faster per round. **Parallel streams are
outside everything above**: 2 slots are slower in aggregate than 1, 4-8 saturate at one
stream's throughput (`parallel-streams.md`).

**Kernel change without a flag, 2026-09-02: FA unroll form (`fa-f16-spill.md`).** The
batched f16 FA kernel spilled 400 B/thread (full K-loop unroll); unroll 4 removes it,
-6% kernel at 8K / -9.5% at 100K / -5% on the prefill route, **+0.44% e2e, byte-identical,
every sha canonical**. The vector FA kernel's quantized K/V loops had the same disease
(Turbo4 496 B): now unroll 1/4, Turbo4 width-1 kernel -55%, depth-1 round -11.1% on the
Turbo4 line, whose width-1/2 hash therefore moves (`53d773b66745` -> `6caf7d30b262`);
f16 and Turbo4 width 3+ hashes unchanged. Always on; there is no flag to forget.

**Extended a ninth time 2026-09-04 (owner: "pick it"): + `LLAMA_GDN_REPLAY=1`** -
recompute-on-rollback for the delta-net snapshots: two state writes per round instead of
depth + 1, the rejected tail re-derived inside the next round's kernel from a kept pre-state
and the kept inputs (`gdn-replay-rollback.md`, branch `gdn-replay-rollback` merged to prod).
Byte-identical on every gate (f16 `95eb7e65977e`, Turbo4 `12c3dc6bb2dd`, the four multi-slot
points). Interleaved on the ceiling table's points: 1 slot depth 3/4 -1.2%/-1.4% round
(+1.0%/+1.5% t/s), **4 slots depth 3 +3.0% aggregate**, 8 slots depth 1 flat; the state cache
drops from 1 + depth to 2 groups. What it does not reach, and why (the replayed steps are a
serial recurrence, a deletion probe does not price re-derivation), is the note's point.
**Extended an eleventh time 2026-09-06 late (owner: "Ship it!"): + the FA stack `GGML_FA_QT=1 GGML_MM_F16B=1 GGML_FA_GQA_F16=1 GGML_MM_N64_KMAX=20000 GGML_FA_QR=8 GGML_FA_Q16=1`** - branch `gdn-prefill-scan` (which carries `ud-soa-iq4xs`) merged to prod: transposed-Q FA, the GQA f16 decode route, QR (Q^T shared across score tiles + 8 register tiles, gated <= 64K prefill / decode always) and the 16-row query tile (> 32K, prefill only). Mint TAG `prodpick-sep06-fa` (prod `2cde5af28`, same sha lineage): **28.45/28.54 at 300** (`95eb7e65977e`), **31.29/31.32 at 600** (`6678b0507d41`), **prompt eval 60.5 s = 136.9 t/s** (was 63.0 s / 131.5 at the morning mint; the GQA f16 decode route and QR carry the +3% decode), 4869/4869 FA and 47/47 GDN cases on the prod build with the pick env; 96K prefill 1254 -> 1015 s (-19%) on the branch runs (`fa-long-context.md`).

**Extended a tenth time 2026-09-06 (owner: "no-brainer to adopt"): + `GGML_GDN_NR=4`** - the kernel census's second lever, 4 state rows per simdgroup in the delta-net prefill scan, prefill -1.9% (64.2 -> 63.0 s), byte-identical (`gdn-prefill-scan.md`). Mint TAG `prodpick-sep06-gdnnr` (prod `b885eef01`, same sha lineage): **27.65/27.60 at 300** (`95eb7e65977e`), **30.22/30.26 at 600** (`6678b0507d41`), prompt eval 63.0 s on every arm; decode is within the day's spread of the sep04 mint (the route is gated at 32 tokens, so no decode kernel changed). The chunked delta-net GRAPH was priced the same night: +5.6 s prefill (6.6x the fused scan), launch-bound - see the doc.

Mint: Canonical mint TAG `prodpick-sep04-replay` (prod `988dafd69`, all shas canonical, so this mint's spec-arm t/s DO compare with the acch lineage): **27.30/27.16 at 300** (`95eb7e65977e`), **29.88/29.73 at 600** (`6678b0507d41`), batch-1 anchor 14.10 (`95eb7e65977e`), MTP 22.17, partial-env 19.83; **Turbo4 line 30.23/30.12 at 600** (`12c3dc6bb2dd`), 28.90 at 300 (`63a78a7669cb`). Against the merged-prod check earlier today (27.1/27.3 at 300, 29.8 at 600, b1 14.0) the day's spread covers the single-slot delta, as the interleaved A/B said it would; the 4-slot point carries the money.

```
GGML_MV_NC=2 GGML_MM_SKINNY=6 GGML_MM_SKINNY_SOA=1 GGML_FA_VEC_MAX=3 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1 \
GGML_MV_REPACK=1 GGML_MV_SOA_PIN=1 GGML_MV_SOA_W3=1 GGML_MV_SOA_W4=1 GGML_MV_SOA_W4_R4KP=3 GGML_MV_SOA_W5=4 GGML_MV_SOA_W5_HALF=1 \
GGML_MV_SOA_WL_XL=1 GGML_METAL_GET_MEMCPY=1 \
DFLASH_FUSED_INJECT=1 DFLASH_ASYNC_INJECT=1 LLAMA_DRAFT_WINDOW=1024 \
GGML_MM_ACC_HALF=1 GGML_MM_N64=1 LLAMA_GDN_REPLAY=1 GGML_GDN_NR=4 \
GGML_FA_QT=1 GGML_MM_F16B=1 GGML_FA_GQA_F16=1 GGML_MM_N64_KMAX=20000 GGML_FA_QR=8 GGML_FA_Q16=1 \
  llama-server -m Qwen3.8-27B-uniform-Q4_0.gguf -c 10240 -fa on -ctk f16 -ctv f16 \
    -md Qwen3.8-27B-DFlash2-pureQ4_0.gguf --spec-type draft-dflash --spec-draft-n-max 4
```

**THE PICK IS NOW TWO LINES WITH ONE MANIFEST (2026-09-07, owner: "do the split").** `perf/pick.sh`
is the single source of every pick env and argument; harnesses source it (`pick_env <q4|ud> [f16]`,
`pick_args`, `pick_check`, `pick_print`) and must never copy the arrays. Every flag carries a
fidelity class - what it CAN change, not how fast it is:

| class | changes | priced by | q4 line | ud line |
|---|---|---|---|---|
| BI | nothing in the logits (byte-identical vs the kernel it replaced) | sha | yes | yes |
| SPEC | which columns are verified; never the greedy argmax chain (forks shas = new lineage) | acceptance / e2e | yes | yes |
| NUM-PP | prefill numerics (half-accumulate, tile forms) | the KLD line (`run-quant-kld.sh`) | within the record | only with a UD-specific wash |
| NUM-TG | decode numerics (half products, accumulation order) | the agreement / same-top harness on own text, or sha only - the KLD line does NOT see them | within the record | only with a UD-specific wash |
| KV | cache quantization (Turbo4) | both harnesses | on | **on** (owner: the context it buys is worth it; that spend is part of the UD budget) |

- **q4** = uniform Q4_0 SOA-V1, Turbo4 cache, DFlash depth 3, half-accumulate prefill in (KLD +11.8%
  mean / -0.86 pt same-top, `kldacch-aug28`). 300-token benchprompt sha `608c5004c897`, 27.9 t/s.
- **ud** = UD-Q4_K_M SOA-V1, Turbo4 cache, DFlash depth 3, the K-quant SoA routes, the exact q4_K
  tile, NO half-accumulate (it costs UD -2.51 pt same-top, `ud-model.md` step 4 - `pick_check ud`
  refuses it). 300-token benchprompt sha `9128633c6cfa`, 25.0 t/s (the first UD+Turbo4 lineage
  pointer; a mint at 600 is still due).
- `pick_check` refuses a NUM/KV-class flag outside the line's manifest and every refused form
  (`GGML_FA_TR=6`, `GGML_KQ_SOA_EXACT=0`); experiment flags pass with a note, `PICK_ALLOW_EXTRA=1`
  overrides. `PICK_PROPOSED=1` adds every proposed entry (~~the ud `LLAMA_SPEC_EV=1` since 2026-09-17~~ picked on ud 2026-09-25); `PICK_SPEC_EV=0`
  leaves a picked controller out (the fixed-depth arm of a controller experiment) and keeps `PICK_DEPTH`.
  `GGML_MM_SKINNY_BSPLIT=2` (BI) is in both picks since 2026-09-07; inert at the pick's width, it
  pays on every width-6..8 verify (multi-slot skinny points, a future controller's deep rounds).
- **The half-product width-4/5 scalar kernels (`GGML_MV_SOA_W4_R4KP=3`, `GGML_MV_SOA_W5_HALF=1`) are class
  NUM-TG and were only ever sha-gated** - the KLD line scores prefill-shaped logits and never saw them.
  **UD line: CLOSED 2026-09-17** - the width-4 kernels are the decode-path base (priced vs bf16 at +0.0003 mean
  KLD, `ud-remaining-quants.md`), and the width-5 kernels scored 5e-6 / 99.943% same-top pairwise against that
  base at `-b 5` (`w6-verify-cliff.md`, "Width 5 gated the same way": = the width-4 kernels to the gate's
  resolution, 5x closer than either width-6 form; op-level both widths track the exact scale form at the same
  6.5e-4 residual - the depth-4 text `7e9e464feffb` is a summation-order tie, not a numerics gap). **q4 line:
  CLOSED 2026-09-17 too** (`q4-decode-kld.md`): a q4 width-4 decode base of the pick was minted (14.5 min) and the
  f32-product forms scored against it from the regenerated plain twin - w4 f32 vs the half-product base 5e-6 /
  99.971% same-top, width 5 (half) 8e-6 / 99.976%, w5 f32 1.3e-5; against bf16 the half product costs +0.00009
  mean KLD / -0.008 pt (25x inside the error bar), and the q4 DECODE path (0.0536 / 90.71%) is closer to the
  model than its PREFILL path (0.0598 / 89.92%, the acch mul_mm). Both bases now live compressed (15x) on the
  offload volume, fed to the scorer through a FIFO: an arm from the archive over WiFi = an arm from local disk to the second (349 s), raw over the same link 720 s - see the note's "Where the bases live" and "Base source timing".
- The 22 older `perf/run-*.sh` harnesses still carry copies of the env of their day; they are
  records of their experiments, not picks. The live ones (`run-prod-pick.sh` with `LINE=q4|ud`,
  `run-depth-corpus.sh`, `run-spec-ev-ab.sh`, `run-corpus-acceptance.sh PICK=1`, the two UD A/Bs)
  read the manifest.

**Second product line, 2026-09-01: the Turbo4 KV pick.** Same flags plus the Turbo4 FA
GQA tile-reuse stack, `-ctk turbo4 -ctv turbo4`, a 100K allocation and DFlash depth 3
(verify width 4, Turbo4's best width). It trades nothing for memory any more: 4.65 GiB
less RSS than f16 at every width, and at width 4 it is 2.1% FASTER per round than f16 at
the same width (104.9 vs 107.1 ms; 29.5 t/s at 600 tokens, hash `12c3dc6bb2dd`). Its own
lineage is separate from the f16 shas above. Runnable as `TURBO=1 perf/run-prod-pick.sh`
(`TURBO_PICK_ENV`); measured on the SOA-V1 GGUFs. Full record, flag table, the
acceptance question: **`turbo4-fa-gqa-reuse.md`**. **Quality, priced 2026-09-02
(`turbo4-quality.md`): the cache moves the greedy argmax on 1.7% of the model's own
tokens (same-top 98.3%), 5% teacher-forced on wikitext, mean KLD 0.006-0.008, flat with
context; the per-prompt acceptance column is a trajectory, not a quality number.**
~~**Filled 96K context, measured 2026-09-02 (`turbo4-filled-100k.md`): Turbo4 at width 4
matches f16 at width 5 on round time (182 vs 187 ms) for 5.2 GiB less RSS; GQA reuse is
worth 42 ms of that round; prefill +7.6% over 96K tokens.**~~ **STALE since the 2026-09-05/06
FA stack (`ud-model.md` step 16, measured on UD at a filled 96K): the f16 width-4 round is now
135 ms against Turbo4's unchanged 181, and Turbo4 prefill is +25% - `GGML_FA_VEC_MAX=3`,
`GGML_FA_GQA_F16=1`, `GGML_FA_QT=1`, `GGML_FA_QR=8`, `GGML_FA_Q16=1` are all f16-kernel forms the
Turbo4 kernels never received. On UD the cache also costs -0.75 pt same-top on top of the weights;
the UD line stays f16. The port was BUILT the same night (`ud-model.md` step 16 B, branch
`turbo4-fa-stack`, `GGML_FA_TR=3`, unmerged): Turbo4's 96K round 182 -> 132 ms on Q4_0 against f16's
119 in the same state, prefill within 3% of f16, byte-identical; the Turbo4 pick is then a memory pick
that costs ~8-9% of the 96K round, not 50%. ADOPTED 2026-09-07 (owner: "the byte-identical one is the one I
want"): `GGML_FA_TR=9` in `TURBO_PICK_ENV`, merged to prod with the stored-file routing fix (step 16 F);
the Turbo4 line's stored-file lineage is `baf08e7fa7ed` at 600. **Mint on prod `4ca3aa693` (TAG
`prodpick-sep07-tr9`, the pick harness, stored files): f16 pick 28.41 at 300 (`822ce37ce2e5`) / 30.47 at 600
(`5f32a6b9d371`), prompt 59.9 s; Turbo4 line 28.77 / 28.89 at 600 (`baf08e7fa7ed`), prompt 60.4 s - the
Turbo4 line's 8K prefill is within 1% of f16 for the first time.**

```
<the f16 pick env above> TURBO_AUTO_ASYMMETRIC=0 GGML_FA_GQA_HEADS=4,6 GGML_FA_GQA4_NWG=6 GGML_FA_GQA_W3_NWG=13 GGML_FA_TR=9 \
  llama-server -m Qwen3.8-27B-uniform-Q4_0-SOA-V1.gguf -c 102400 -fa on -ctk turbo4 -ctv turbo4 \
    -md Qwen3.8-27B-DFlash2-pureQ4_0-SOA-V1.gguf --spec-type draft-dflash --spec-draft-n-max 3
```

The previous pick (n6+skinny, no repack) was:

```
GGML_MV_NC=2 GGML_MM_SKINNY=5 GGML_FA_VEC_MAX=5 GGML_FA_MM_NWG=8 GGML_GDN_FUSE_WB=1 \
  ... --spec-draft-n-max 6
```

To measure it: **`perf/run-prod-pick.sh`** (in this repo, so it is versioned with the code
it measures; `kvquant-experiments/RUN_PROD_PICK.sh` is a symlink to it, since the other
harnesses live there and that directory is not version controlled). That script is the
only place the flag set is written down as runnable code. Do not hand-roll a server
invocation to get a headline number - that is how the partial-env run below happened.

To **serve** it (2026-10-04): **`perf/serve.sh <q4|ud>`** starts the line for real use from the same manifest, detached
(q4 on 192.168.64.1:8093, ud on :8094; `stop` / `status` / `log`; knobs HOST, PORT, KV, CTX, NP, SIZES, PREFIX=1 for the
agent prefix saves, EFFORT). It adds `--reasoning-effort medium`: a client that sends no `reasoning_effort` gets no effort
sentence instead of the template's xhigh (owner's choice, `effort-line-position.md`; a request carrying a level still wins).
Stop the q4 server before a mint (the harness holds 8093).

What each flag buys, and where it came from:

| flag | default | effect | writeup |
|---|---|---|---|
| `GGML_MV_NC=2` | 0 | mul_mv column loop, ne11=2 | results.md, mv-nc-cliff-probe.md |
| `GGML_MM_SKINNY_N16=1` | 0 | fused 16-column SoA skinny tile for 9-16 verify columns: 159-164 ms/pass vs 180 (two 8-col tiles) vs 290 (generic). Pays only at 4+ slots: 8 slots 48.5 -> 54.8 (depth 1), 4 slots 43.4 -> 44.6 (depth 3), loses at 2-3. Use with `LLAMA_SPEC_SLOT_BUDGET_WIDE=16`. Branch `skinny-n16`. **2026-11-13: in the ud pick with `GGML_MM_SKINNY_GEN_N16=1` (the stored ud formats' 16-column tile, bitwise identical on ud) and the wide budget from 3 slots (`LLAMA_SPEC_SLOT_BUDGET_WIDE=16`, `LLAMA_SPEC_SLOT_BUDGET_WIDE_FROM=3`; the server default for `_FROM` is 4): ud 3 slots 38.3 -> 43.0, 4 slots 50.0 -> 57.9 aggregate while every stream generates. Not in the q4 pick** | parallel-streams.md, ud-skinny-n16.md |
| (default-on) GDN decode kernels | - | 2026-09-04, branch `gdn-decode-kernels`: `SSM_CONV` rows kernel at decode widths (was 20480 x S two-thread threadgroups), float4 `GET_ROWS` for the recurrent states, flat gather copy. Sha-identical; f16 pick 27.1/27.3 at 300, 29.8 at 600 (+2%), Turbo4 8 slots 56.2 -> 59.6. Round overhead is GPU-side GDN state traffic, not the server (2-4 ms/round): parallel-streams.md | parallel-streams.md |
| (default-on) in-place recurrent states | - | 2026-09-04, branch `gdn-decode-kernels`: recurrent states are viewed in the cache when the source rows are consecutive (always for one slot) and the delta-net writes the cache rows directly; `LLAMA_RS_VIEW=0` disables. Sha-identical on every pick arm; no-spec anchor 13.17 -> 13.99, Turbo4 8 slots no-spec 48.4 -> 60.3, 4 slots 43.4 -> 47.5. Found and fixed on prod: the stored-SoA fold reserved no f16 scratch for 3-5 folded columns (`7415209e2`). parallel-streams.md | parallel-streams.md |
| `LLAMA_SPEC_EV_TRACE=<file>` / `LLAMA_SPEC_EV_REPLAY=<file>` | unset | pick-trace record / replay for the adaptive-depth controller (2026-09-18, owner: "make determinism an option"): the controller's verify width depends on wall time through its cost EMA, so a marginal round can verify a different width run to run and fork a near tie under a different kernel family (`spec-verify-narrow.md` section 11: 2 forks in 49 runs, EV within 0.7%). TRACE writes one line per round `<request> <slot> <drafted b> <verified k>`; REPLAY makes `block()` return b and `pick()` return k in order - the same kernels on the same tokens across two builds - while the cost and calibration tables keep learning without deciding. Past the trace, or if the drafted count differs from the recorded b (the texts diverged), the live rule takes over and the `spec-ev:` summary counts `replay [n picks, n desync, n past trace]`. A single-slot trace replays on whichever slot the server picks. **Gate tools only, never in a pick**; harness `run-specev-replay-gate.sh` (A= record tree, B= replay tree, N replays); reactive cost stays the shipped behaviour (owner: it is what tracks context length, where width 8's cost grows faster than width 3's) | spec-verify-narrow.md |
| `LLAMA_GDN_REPLAY=1` | 0 | recompute-on-rollback for the delta-net snapshots (2026-09-04, branch `gdn-replay-rollback`): 2 state writes per round at any draft depth instead of depth + 1, the rejected tail is re-run from the kept pre-state inside the next round's kernel; byte-identical (f16 pick `95eb7e65977e`, Turbo4 depth 3 `12c3dc6bb2dd`). Measured on the ceiling table's points (prompt 06, 400 tok), after the in-kernel store read/row-indexed write fold: 1 slot depth 3/4 **-1.2%/-1.4% round** (+1.0%/+1.5% t/s; the replayed tokens are serial recurrence steps, which is the rest of the gap to the 2-3% probe), **4 slots depth 3 -3.0% round / +3.0% aggregate**, 8 slots depth 1 flat; Turbo4 single stream 30.34 on the pick harness at 600 (30.06 off). Also cuts the state cache from 1+depth to 2 groups. **In the pick since 2026-09-04** (owner: "pick it") | gdn-replay-rollback.md |
| `LLAMA_SPEC_SLOT_BUDGET=8` | 8 (server default) | slot-aware draft depth: caps DFlash depth at budget / N_generating - 1 so the verify ubatch stays on the skinny kernel (2 slots -> depth 3, 3-4 -> 1, 5+ -> off); single slot untouched (sha identical). 2 slots 19.2 -> 40.6 aggregate, 4 slots 33.5 -> 44.0, 8 slots 35.7 -> 45.6 (f16 pick, prompt 06). The DFlash drafter now honours per-seq depth, which also makes `LLAMA_SPEC_ADAPTIVE` effective for it. Branch `spec-slot-budget` | parallel-streams.md |
| `GGML_MM_SKINNY=6` | 0 | routes ne11 6..8 to the skinny mm kernel. **6, not 5, since the 2026-08-28 pick** - skinny takes ne11 >= value and must not swallow width 5 ahead of the w5 SoA route (the old pick used 5; the "5, not 4" misroute note there still holds) | dflash-vs-mtp-uniform.md, m4-width5-crossover.md |
| `GGML_MV_REPACK=1` | 0 | deinterleaved/SoA persistent weight copy; the SoA kernels require it | width4-skinny-ab.md, repack-inplace.md |
| `GGML_MV_SOA_W3=1` | 0 | width-3 SoA r4kp kernel; closes the 107.2 ms width-3 hole to 80.7 ms and adds +20.09% at fixed DFlash depth 2 | m4-width3-r4kp.md |
| `GGML_MV_SOA_W4=1` + `GGML_MV_SOA_W4_R4KP=3` | 0 | width-4 SoA scalar kernel, v3 (half product) - MTP draft path runs width-4 ops at every depth | m4-width4-r4kp.md |
| `GGML_MV_SOA_W5=4` + `GGML_MV_SOA_W5_HALF=1` | 0 | width-5 SoA scalar kernel w5r4h on the six routed projections (the verify width at n4) | m4-width5-crossover.md |
| `GGML_MV_SOA_WL_XL=1` | 0 | extends the SoA whitelist with ne01 248320 + 4096 and pins those tensors to the SoA repack layout at creation - both lm_heads ride w5r4h, +3.04% e2e | shortk-head.md |
| `GGML_MV_SOA_PIN=1` | 0 | pins every eligible projection to SoA on first use so adaptive widths 1-8 are order-invariant; widths 1-2 fall back to original weights at their bandwidth floor | m4-width3-r4kp.md |
| `GGML_MM_SKINNY_SOA=1` | 0 | widths 6-8 consume the persistent SoA layout with the skinny MMA kernel; restores DI-class throughput and adds +9.82% e2e at fixed DFlash depth 5 | skinny-soa.md |
| `GGML_METAL_GET_MEMCPY=1` | 0 | get_tensor_async readbacks (logits, 5 MB/round) as memcpy-after-wait instead of a blit command buffer queued behind the graph, +3.3% e2e | cpu-round-overhead.md |
| `GGML_MM_N64=1` | 0 | 64x64 Q4_0 half-accumulate tile on the measured width-512, short-K, sufficiently parallel region; +1.27% full prefill | mm-acch-n64.md |

**Presence-based flags (2026-09-02 trap):** `GGML_MM_ACC_HALF`, `GGML_MM_N64` and
`GGML_FA_ACC_HALF` are tested with `getenv() != nullptr`, so `=0` ENABLES them. To turn one
off, unset it (`env -u GGML_MM_ACC_HALF ...`). A "no-acch" KLD arm run with `=0` reproduced
the acch arm to the digit before this was noticed (`turbo4-quality.md`). Every other
routing flag in this table is value-based.
| `GGML_FA_VEC_MAX=3` | 20 | FA vector/batched routing cutoff: widths below it take the vector kernel. **3 since 2026-09-02** (was 5): the spill-free batched kernel beats the vector kernel at widths 3-4 at every context (0.59x at width 4, 8K; 0.26x at 100K), the vector kernel still wins at widths 1-2 (f16 at <= 8K, Turbo4 always). The pick's shas held; NOT universally inert at depth 4 - 1 of 5 corpus prompts forks (short verify widths happen when the drafter's block is not full, `parallel-streams.md`); -4.7% round at depth 3, whose output now matches the canonical depth-4 sha. Open: f16 widths 1-2 would prefer batched above ~30K context, which needs a context-aware rule, not a value | turbo4-filled-100k.md, flash-attn-mm-split.md |
| `GGML_FA_MM_NWG=8` | 1 | KV split for the mm FA kernel, -60% FA | flash-attn-mm-split.md |
| `GGML_GDN_FUSE_WB=1` | off | GDN writes the state cache directly, drops ~2.1 GB/round | gdn-writeback-fusion.md |
| `GGML_GDN_NR=4` | off | GDN prefill scan: 4 state rows per simdgroup (interleaved chains, shared q/k/g/beta loads) for batches >= `GGML_GDN_NR_MIN` (32) tokens; per call 2.38 -> 1.25 ms at 512 tokens, prefill -1.9% Q4_0 pick / -1.6% UD, byte-identical on both lines. **In the pick since 2026-09-06** (owner: "no-brainer") | gdn-prefill-scan.md |
| `GGML_FA_QR=8` | off | QT-form FA: one Q^T load per chunk feeds both score tiles and the first 8 tiles stay in registers; prefill FA kernel -7..-8%, decode width 4/5 at 24K -6/-10% per call, e2e prefill -0.6% (8K) / -1.0% (25K), byte-identical (sha gates at 8K canonical, 25K, 96K); prefill route gated to caches <= `GGML_FA_QR_KVMAX` (65536: above ~50K the prefill kernel is K/V-stream-bound and the register head's spill costs +15% at 96K), decode at every length (-5.5/-9% at 96K); requires `GGML_FA_QT=1` (2026-09-06, branch `gdn-prefill-scan`, **in the pick since 2026-09-06** (owner: "Ship it!")) | fa-long-context.md |
| `GGML_FA_TR=9` | off (**in the Turbo4 pick since 2026-09-07**) | **TR form of the Turbo4 batched FA kernel** (2026-09-06 night, branch `turbo4-fa-stack`, merged 2026-09-07; =9 = the byte-identical form with the wide loads, owner: "the byte-identical one is the one I want"): K/V tiles dequantized by their owning lanes straight into the simdgroup matrices (measured half8x8 lane map), S^T = K Q^T with the register head, O tiles register-resident across key tiles, pair table staged in threadgroup memory, V loop unroll 4; the scratch branch it replaces ran 3.2x the f16 kernel's dynamic instructions. Per call vs prod: decode width 4 -38..-39% (8K-96K), prefill -41..-45% (with the 16-row tile via `GGML_FA_Q16=1`, now routed for Turbo4 too). **Byte-identical** on every recorded Turbo4 text. **E2e 96K: Q4_0 round 182 -> 132 ms (f16 119 in the same state), prefill ubatch +2.7% over f16; UD round 181 -> 151 ms, prefill 1375 -> 1140 s (f16 1102).** 8K a wash. =1/2 slower byte-identical forms; =4/5 a half-numerics option (+1-4%, refuted); `GGML_FA_Q16_DEC=1` the 16-row tile at decode (refuted, +27%). **`GGML_FA_TR=6` (step 16 C): the block norms folded out of the per-tile dequant, applied per key tile to the score tile - another -11..-14% per decode call (1.10-1.24x f16), 96K round UD 142 ms (f16 135) / Q4_0 127 (f16 119), prefill within 2%; NOT byte-identical, KLD vs q8_0 a wash inside the error bars (same-top 95.86 vs 95.83); adoption = the owner's numerics call.** **Step 16 D (2026-09-07): 8-byte loads per two tiles (`=9` on the byte-identical form: -6..-9% per call, `=7` on the folded one: -1.5..-7%), shuffle form refuted; the 16-row tile carries them (`qt16w`/`qtnw16`). Best byte-identical `GGML_FA_TR=9` (1.29x f16 at the 96K decode call), best overall `=7` (1.20x).** ud-model.md step 16 B/C/D | ud-model.md step 16 B/C/D |
| `GGML_FA_Q16=1` | off | 16-row query tile for the QT f16 FA kernel (8 simdgroups, prefill only, caches > `GGML_FA_Q16_KVMIN`=32768): halves the cache stream per query; FA kernel -21% at a 96K cache, -12..-16% at 48K, flat at 24K; **96K prefill 1254 -> 1015 s (-19%), byte-identical** (2026-09-06, branch `gdn-prefill-scan`, **in the pick since 2026-09-06** (owner: "Ship it!"); requires `GGML_FA_QT=1`) | fa-long-context.md |
| `DFLASH_CONF_LOG=1` | off | logs the DFlash2 selector's per-position top-1 softmax and top-2 margin per draft (`dflash-conf seq= n= p/m ...`), greedy path only; the per-round verify-depth signal priced in spec-verify-narrow.md section 6 | spec-verify-narrow.md |
| `LLAMA_SPEC_EV=1` | **q4 pick since 2026-09-17, ud pick since 2026-09-25, with `LLAMA_SPEC_EV_WIDTHS=3,7` and block cap 7** (ud: ~~proposed, a wash - section 10~~ re-priced +5.7% corpus, section 12) | **expected-value verify depth from the drafter's confidence** (2026-09-07): per round the block rule (`LLAMA_SPEC_EV_BLOCK=hybrid` default / `full` / `tiered`) sets the draft block, the server verifies k = argmax (1 + sum survival)/cost[k] with survival from calibration bins (position group x confidence, seeded, learned online per slot, `LLAMA_SPEC_EV_CALIB_N=10`) and cost[k] an online EMA seeded from the Turbo4 sweep; `LLAMA_SPEC_EV_WIDTHS`, `LLAMA_SPEC_EV_DBG=1`. Composes with the slot budget. **NEEDS KLD + agreement work before any pick (owner 2026-09-07): its rounds verify at widths 1-8, so its text carries the union of the width families' decode numerics** - merged to prod as the branch point for further experiments, `proposed` in the manifest. **Three A/B rounds on the 8-prompt corpus: +10.3% (r1), +12.8% (r2), +14.4% (r3, with the skinny B-split and seed 10); math/JSON +32/+43% in r3, free-form -3..+4% with code-explain the one same-sha loss (the block-8 drafter tax, 4.4 ms/round)**; forked-sha free-form cells are trajectory noise. spec-verify-narrow.md section 7 | spec-verify-narrow.md |
| `GGML_MM_SKINNY_BSPLIT=2` | **in both picks since 2026-09-07** (BI); **live on the UD line's width-6..8 tile only since 2026-09-18** (the generic `kernel_mul_mm_skinny_t` ignored the constant until `exp/skinny-gen-bsplit` merged: ud width-8 round -2.9%, byte-identical, `w8-decomp-sep18.md`) | the Aug-24 skinny B-stage split + float4 loads (`skinny-tpr-bsplit.md`, never merged) ported to the SoA skinny body: **-4.7..-5.1% per width-8 round, +4.8..5.4% t/s at fixed depth 7, byte-identical**; inert at width 4-5. Pays on every width-6..8 verify: the controller's deep rounds, the drafter's block-8 draft, multi-slot skinny points. spec-verify-narrow.md section 8 | spec-verify-narrow.md |
| `GGML_MM_SKINNY_Q5K=1` | **in the ud pick since 2026-09-18** (BI; merged from `exp/iq4xs-lut`, owner: "merge the last 2") | the stored q5_K width-6..8 tile's high-bit plane folded into the in-place nibble integer before one convert (the q4_K path's form), one 16-bit plane load: -2% per call, byte-identical; part of the -3.3% ud width-8 round with `KQ2` below. `w8-decomp-sep18.md` levers 3+4 | w8-decomp-sep18.md |
| `GGML_MM_SKINNY_KQ2=1` | **in the ud pick since 2026-09-18** (BI; merged from `exp/iq4xs-lut`, owner: "merge the last 2") | the stored q4_K/q5_K width-6..8 tiles decode the superblock header (d, dmin, the 6-bit scale pair, the tile scale) ONCE for the two tiles of a K-step, packs in `uint2` and plane bytes in one `uint`: -6..-8% per call on both formats; with `Q5K=1`: ud fixed-width-8 round -3.3%, GPU wait -2.7%, sha canonical. Inert at width 4. `w8-decomp-sep18.md` | w8-decomp-sep18.md |
| `GGML_TOPK_STREAM=1` | **in BOTH picks since 2026-09-19** (BI; merged from `exp/topk-stream`, owner: "I would pick it"; MINTED 2026-09-23 prodpick-sep19-topk-{q4,ud}, shas canonical, the q4 Turbo4 600 fork = the controller, replay-gated BI) | the drafter selector's `TOP_K [248320, width] -> 16` as a strip scan (per-thread register top-16, simd extract-max reduce) + one merge dispatch, in place of upstream's 1024-wide bitonic block sort + 8-dispatch serialized merge ladder: 837 -> 67 us at width 4, 1631 -> 116 at width 8 (`GGML_TOPK_NB` strips per row, default 32). e2e: `draft_call` -0.8 ms at width 4 / -1.5 at width 8 on both lines, ud +0.6% / +0.9%, q4 +1.0% / +1.9% (depth 3 / 7), shas canonical, ABAB x2. `topk-stream.md` | topk-stream.md |
| `GGML_MM_SKINNY_Q6K=1` | **in the ud pick since 2026-09-18** (BI; merged from `exp/q6k-head`, owner: "merge the last 2") | the q6_K lm_head's width-6..8 tile (native 210-byte blocks, 2-byte aligned: upstream's reader takes 16 ushort loads per tile) reads its two tiles per K-step as a pair with eight `packed_ushort4` loads, d and the mask setup once: head call 6822 -> 6092 us (-10.7%); ud fixed-width-8 round -0.8% (target + drafter head), sha canonical. The stored-SoA q6_K tile gets the same pair form (-5.7%). Inert at width 4 (the ext r1_4 reader, whose wide-load form is +6%: refuted, `GGML_MV_EXT_Q6K_WIDE=1` kept routable). `w8-decomp-sep18.md` the q6_K head | w8-decomp-sep18.md |
| ~~`GGML_MM_SKINNY_NR0_XL=64\|128`~~ | (code removed) | rows per threadgroup of the SoA skinny kernel for >= 65536-row weights (the vocab head). **Refuted 2026-09-07, byte-identical: head per call +5% at 64, +15% at 128; the code was stripped before the merge (owner), the record stays** - activation re-read is not the head's wall (same as the ffn NR0 sweep); the head at 1.50x floor is the skinny family's best shape. spec-verify-narrow.md section 9 | spec-verify-narrow.md |
| `GGML_FA_QT=1` | off | transposed-Q QK form of the f16 batched FA kernel (K tiles load untransposed, Q staged transposed): -7..-8% per FA call, byte-identical; the QR and Q16 routes require it. **In the pick since 2026-09-06** | ud-model.md step 9 |
| `GGML_FA_GQA_F16=1` | off | the gqah=6 GQA-reuse batched FA tile for f16 KV at decode widths 3-6 (was Turbo4-only): -43% per FA call at width 4, decode +2.8% UD, byte-identical. **In the pick since 2026-09-06** | ud-model.md step 11 |
| `GGML_MM_F16B=1` | off | f16 activations into the prefill mul_mm (one contiguous cast, the `_f16` tiles): -2.9% UD prefill, inert on the acch q4_0 route, byte-identical. **In the pick since 2026-09-06** | ud-model.md step 10 |
| `GGML_MM_N64_KMAX=20000` | 8192 | lifts the K guard of the 64-column mul_mm tiles so the K=17408 ffn_down takes them. **In the pick since 2026-09-06** | ud-model.md step 8 |
| `GGML_FA_Q24=1` | 0 (off; **in both picks since 2026-09-16**) | the 24-row Turbo4 decode FA tile for the GQA6 width-4 route (ne01 x gqa_heads == 24, dk = dv = 256), in the line's numerics class: TR 9 -> `qtl4w24` (UD line, -18.3% per call at 96K, verify round -5.0%), TR 7 -> `qtnw24` (q4 line, -12.7% per call at 96K), other TR forms keep the 8-row route; three query tiles per dequantized K/V tile, O register-resident, nsg 8; byte-identical end to end at the inherited split width on both lines. `=2` = constant-table form (slower). Knobs: `GGML_FA_Q24_QR` (register head, 0 in the pick), `GGML_FA_Q24_NWG` (own split width, 0 = inherit; 40 = a lineage move worth nothing e2e), `GGML_FA_NWG_MAX` (split cap 32 -> up to 64, the reduce sums two partials per lane above 32), `GGML_FA_Q24_NSG`, `GGML_FA_Q24_KVMIN` | fa-decode-tile24.md |
| `GGML_FA_Q24_QR=0` | -1 (inherit `GGML_FA_QR`; **in both picks since 2026-09-16**) | no register head on the 24-row tile (three query tiles per dim tile: qr 8 spills 144 B and is slower) | fa-decode-tile24.md |
| `GGML_FA_TURBO_NWG=20` | 0 (inherit `GGML_FA_MM_NWG`; **in both picks since 2026-09-16**) | split-K workgroups for every Turbo4 batched FA route (precedence over the GQA4/W3 values; the drafter's f16 KV keeps its 6): threadgroups in flight, not core multiples (10/15 lose to 16, 20 best, 24-40 flat); -21% per decode FA call at 96K, verify round -6.8% at 96K / -0.8% at 8K; a lineage move (the reduce's `simd_sum` over the partials), kernel numerics unchanged | longctx-inventory-sep15.md |
| `GGML_FA_GQA_HEADS=4,6` | **auto: 6 on pre-M5 with Turbo4 KV, off on tensor hw** (Turbo4 line only) | Turbo4 FA flattens the query heads sharing a KV head into the Q8 tile; widths 3-6, GQA 4/6. Width 4: 5.3x kernel, -22.9% round. Default-on is a departure from the opt-in convention; the pick sets it explicitly | turbo4-fa-gqa-reuse.md |
| `GGML_FA_GQA4_NWG=6` | 0 (inherit MM_NWG) | KV split for the drafter's GQA4 reuse route | turbo4-fa-gqa-reuse.md |
| `GGML_FA_GQA_W3_NWG=13` | 0 (inherit) | KV split for the width-3 GQA6 reuse route | turbo4-fa-gqa-reuse.md |
| `GGML_FA_TURBO_NWG` | 0 (inherit) | KV split override for any Turbo4 batched FA; unset in the pick | turbo4-fa-gqa-reuse.md |
| `TURBO_FORCE_PAIR_LUT` | **auto: on for pre-M5** | compile-time centroid-pair LUT in the Turbo4 FA paths. **Unmeasured** - landed without an A/B | turbo4-fa-gqa-reuse.md |

Model files are not interchangeable: the target must be the byte-uniform Q4_0 build and
the drafter must be the pure-Q4_0 requant. Both fast paths are hard-gated on
`GGML_TYPE_Q4_0`, so a K-quant drafter silently misses them (drafter-quant-routing.md).

> **The q8_0 reference behind every KLD table is itself calibrated since 2026-09-08
> (`kld-bf16-reference.md`): 0.0012 mean KLD / 99.08% same-top against the bf16 checkpoint as released,
> scored on the DGX Spark via transformers. Bulk statistics (mean, median, same-top) are
> reference-independent; the 99.9% column moves 5-17% from the reference swap alone, so tail claims need
> the bf16 file (on the NUCLEAR share, `/Volumes/offload/kld-references/`) and a paired design.**
>
> **That gate is a quality decision made by a performance constraint, and it is now priced -
> `weight-quant-kld.md` (2026-08-23).** Against q8_0 reference logits, uniform-Q4_0 costs
> **+2.5% PPL** but agrees on the top token only **90.75%** of the time - 1 argmax in 11 - with
> 1% of tokens above KLD 0.45 and 0.1% above 4.39. PPL alone hides this and is what our own
> notes used to justify the recipe. **First thing to try: our `output.weight` is Q4_0 at
> 715 MB** where standard recipes use q6_K; the head is one tensor and one call per round, the
> fast-path gates are per-tensor, so upgrading it costs **+2.23% of streamed bytes** (q6_K)
> and changes nothing else in the stack. **Size that against streamed bytes, not file size**:
> `token_embd.weight` is another 715 MB in the file but is a `GET_ROWS` gather, so the real
> denominator is **13.665 GiB, not 14.33** - which also puts batch-1 at **74% of the 273 peak,
> not 77%**.
>
> **Measured, three ways (same source, one variable at a time). Same top token vs q8_0:
> 90.75% (today) -> 91.97% (q6_K head) -> 93.42% (+ Q4_K body).** Batch-1 cost -2.1% and
> -7.5%, and all three run at 192-195 GB/s, so at batch 1 the spread is pure byte count and
> K-quant dequant is free. **Adopt the head, skip the body**: the head's 2.1% is exactly its
> bytes, while the body costs 7.5% before any verify-width penalty and forfeits skinny and
> repack for +1.45 pp and a *worse* extreme tail (99.9% KLD +29%, max +34%).
> `~/play/Qwen3.8-27B-uniform-Q4_0-q6Khead.gguf` exists; ~~moving the prod pick to it is the
> owner's call and has not been taken unilaterally~~ **DEPRIORITIZED by the owner
> 2026-08-28 ("not that interested... quality benchmarks were kind of meh"): do not
> re-propose the q6_K head.** With WL_XL in the pick it would also forfeit the
> target-head half of `shortk-head.md`'s +3%. **The quality direction, when taken, is
> the Unsloth UD build with its many per-tensor formats** - and that work is gated on
> understanding the machine well enough to generalize the fast path beyond uniform
> Q4_0, which is one big part of what the q4 work is for (`ffn-utilization.md` already
> located UD's gain in the FFN, exactly the bytes the fast path owns). Speculation
> itself is lossless (byte-identical output across configs), so
> the weight format is the only place in this stack where speed is bought with quality.

**Depth must stay <= 7.** Skinny routes `ne11 <= 8` and depth d verifies d+1 columns, so
d=8 drops onto mul_mm and the round cost doubles. dflash clamps itself to 7 via the
drafter's block size; **MTP does not** - `--spec-draft-n-max 8` is accepted and lands at
11.9 t/s, slower than not speculating at all (slope-sweep.md).

**2026-11-11: depth 8 and up ~~is~~ WAS also WRONG on prod, not only slow.** With `GGML_SSM_CONV_WB=1` (in both
picks) the conv-state carry drops every copy and the kernel writes 8, so from draft depth 8 the recurrent
state past the eighth slot is stale and the text changes (found with the DSpine drafter, block 16; the
no-speculation text is the reference). ~~Fixed on `exp/dspine` (`d9006a401`), NOT on prod - the owner decides.~~
**FIXED ON PROD the same evening (`7d72a559c`; gate in the 2026-11-11 entry of "The prod pick"): depth 8 and up is
correct again and still slow.** Depth <= 7 is unaffected. Note: `perf/dspine.md` on that branch; the hunt is in the divergence skill.

### GGML_MV_REPACK is worth +9.3% and ~~is NOT in the pick above~~ (2026-08-23)

> **In the pick since 2026-08-28** (the owner's "pick this for now" with the width-5
> result): the SoA kernels require the repack layout, so the flag came in with them.
> The residency objection below was NOT resolved - it was accepted for now, still as
> the side-buffer variant; `repack-inplace.md` remains the fix path. The history below
> stands.

**Measured, clean controls (0.29% spread): dflash n6 + `GGML_MV_REPACK=1` is 27.07 t/s
against a 24.74 same-run control** - round cost 151.5 -> 138.5 ms at identical
committed/rd. See `width4-skinny-ab.md`. That is better than every number in this file.

**The pick is deliberately unchanged for now**, because repack still doubles Q4_0 weight
residency (+15 GB on the 27B). The owner's position (2026-08-23) is that the duplication is
fixable with a load-time transform that replaces rather than duplicates the weights, and
that the flag should be probed meanwhile. **Do not quietly adopt it into the pick without
resolving residency; do not quietly ignore it either.**

Note what went wrong here, because it is a repeatable failure: `a559a52d9` filed repack as a
**negative result** and `mtp-kv-results.md` excluded it as "+15 GB for ~0.4 t/s". Both were
fair when written - at MTP d4, on a stack without the skinny kernel, the GDN writeback fusion
or the FA mm-split. Each of those flattened the verify curve and changed what repack competes
against. **A negative result is the easiest number to stop re-checking. Check its date and
its config before trusting it.**

Repack is not a general win - it pays only where the kernel reads the deinterleaved `_di`
copy. At width 4 it *hurts* ext (146.6 -> 161.9 ms/round) and *helps* skinny (148.8 -> 135.3).

> **The residency objection is now answered - `repack-inplace.md` (2026-08-24).** The
> deinterleaved row is byte-for-byte the size of the row it replaces for every q4_0 tensor in
> both models (`nblk % 8 == 0`), so the conversion is a permutation **in place**: no side
> buffer and no second copy. Measured **+10.6% for +0.6 GiB**, against the side buffer's
> +15.3% for +14.5 GiB, with byte-identical output. Two caveats decide whether it can be
> adopted: **it needs `--load-mode none`** (mmap-ed weights are `PROT_READ` pages of the GGUF,
> so nothing may be written into them), and **the side buffer is still ~3.4% faster on the
> same memory path** - measured, not explained. Code on branch `metal-repack-inplace`, which
> also gives `mul_mm` and `mul_mv_nc` the `_di` kernels they never had.

### GGML_MM_SKINNY_BSPLIT is worth +1.0 to +1.6% e2e and is NOT in the pick (2026-08-24)

**`kernel_mul_mm_skinny` loads its B tile with 32 threads whatever the threadgroup size** -
4 threads per column, 16 activations each - and that stage sits between the two barriers of
every K slice. `GGML_MM_SKINNY_BSPLIT=1` spreads it over all `32*TPR` threads. Measured
per shape it is **-1.4% to -2.6% on every projection** (weighted -2.0 ms of a ~150 ms round)
and e2e **+1.20% at `n_predict` 600, +1.03% at 300, +1.56% with `GGML_MV_REPACK=1`**, with
byte-identical output in every arm and 1154/1154 correct. See `skinny-tpr-bsplit.md`.

**It is not in the pick because the code is unmerged** (branch `metal-mm-skinny-tpr`), not
because of a trade-off: unlike repack it costs no residency and no quality. Making it the
default is a one-line change to `ggml-metal-device.cpp`, and it changes every skinny call in
the engine, so it is the owner's call.

> **STALE AT THE CURRENT PICK (2026-08-28): the e2e number is ~0 now, not +1.0-1.6%.**
> Both e2e figures were measured at the n6 pick, where skinny carried the FFN. The
> n4+w5 pick routes every steady-state MUL_MAT at ne11 1-5 (verified against the
> aug28 per-op dump: no shape in skinny's 6..8 window), so **skinny takes zero
> decode calls** - `GGML_MM_SKINNY=6` survives in the env only as a guard so skinny
> does not swallow width 5. The per-call win stands and applies again the moment an
> ne11 6-8 operating point returns (n6 arm, depth sweeps). Adopt-for-free no longer
> holds as an e2e claim.

### Current number

**25.632 t/s** (dflash n4 + w5r4h + v3 + repack, `n_predict` **600** - note the units,
trap 1 below; the old n6 pick reads 22.9 at 600). Branch `m4-width4-r4kp` commit
`b4792fe67`'s source, measured by `run-m4-width5-e2e.sh` 2026-08-28, 4 fresh-server
reps at 25.606-25.660, TSV `m4-w5-e2e-aug28.tsv`. **Adopted as the pick the same day
(owner: "pick this for now").** `run-prod-pick.sh` encodes it; at n_predict 300 the
pick reads **26.847 t/s** (round-decomp anchor, `round-decomp-w5n4.md` - vs the old
pick's 25.02, +7.3%); a full `run-prod-pick.sh` run would still supply
it. ~~Depth 5 stays open pending a width-6 kernel~~ - width 6 was built and REFUTED
the same night (loses to skinny on 5 of 6 shapes; the wall is named -
`m4-width5-crossover.md`), so **n4 is the settled optimum of this family**.

> Operating-point history: in question 2026-08-27 when dflash n3 + v3 + repack beat
> the n6 pick by +9.4% (`m4-width4-r4kp.md`); moved past n3 the next day by the
> width-5 result; adopted 2026-08-28.

Previous headline, kept for the record: **25.02 t/s** (dflash n6, `n_predict` 300).
prod `9f477ae5`, clean tree, build 2026-08-22 16:02, measured by `run-prod-pick.sh`
(`TAG=prodpick-aug22`), fresh server per run.

| config | env | n_predict | t/s | acc | sha1 |
|---|---|---:|---:|---:|---|
| **dflash n6 (prod pick)** | full | 300 | **25.046, 24.993** | 46.9% | 9ad7e023c6ab |
| dflash n6 (prod pick) | full | 600 | 22.899, 22.890 | 41.3% | 3776c0adb7ee |
| dflash n6 | partial | 300 | 22.111 | 46.9% | 9ad7e023c6ab |
| MTP d1 | full | 300 | 22.139 | 86.2% | 9ad7e023c6ab |
| batch-1 floor (`--spec-type none`) | full | 300 | 13.666 | - | 9ad7e023c6ab |

All five `n_predict` 300 runs emit byte-identical text (1306 B, sha1 `9ad7e023c6ab`)
regardless of speculation config, which is the correctness signal: speculation and the
kernel routing flags change speed only.

Derived: 40.0 ms/token against a 73.2 ms batch-1 floor = **1.83x over floor**; at 3.75
committed tokens/round the cycle is ~150 ms = **2.05 floors**. Both match
`round-decomp-fused.md` exactly.

Three things this run settled:

- **The prod pick reproduces.** 25.02 against 24.95 on record. There was no regression;
  the flags were simply not all set.
- **The partial-env number is not a regression either, and it is exactly reproducible.**
  22.111 here vs 22.115 in `prod-baseline.md` - agreement to 0.004 t/s across sessions. So
  that file's measurement was sound and the missing 2.9 t/s is entirely
  `GGML_FA_MM_NWG` + `GGML_GDN_FUSE_WB`. Its open -0.29% question is against the 22.18
  recorded on 2026-08-21 at `f38b3243`, and it is stable rather than noisy: still either
  cross-session variance or a small real regression between that commit and prod tip.
- **MTP d1 gains from the FA/GDN flags too:** 22.139 at full env vs 21.565 at partial
  (+2.7%). `prod-baseline.md` measured it partial-env, so its "flat" verdict is only true
  for the partial config. dflash n6 still wins by 2.9 t/s.

Cross-framework: **verified 2026-08-22, both sides in one run at a recorded sha** -
llama.cpp 25.004 +/- 0.015 vs dflash_mlx 29.613 +/- 0.060 = **1.184x**
(`head-to-head-aug22.md`, `run-head-to-head.sh`). Their side reproduced its archived 29.55
to +0.2%. The entire gap is cycle cost: matching them at our own 3.75 committed/round needs
a 126.6 ms round against today's 150.0, a 23.3 ms cut. **That cut is not available from the
verify slope** - see `verify-slope-close.md`, which retires the "~20 ms verify-slope lever"
this file used to quote.

**Both sides re-measured at fixed depth 2026-08-22 (`block4-shelf-probe.md`), and the
headline above understates the gap.** 29.613 is their *adaptive default*, which is not their
best config: pinning block 4 gives **32.556 t/s**, 9.7% faster. Best-vs-best is therefore
**25.04 vs 32.56 = 1.302x**. Their advantage is one operating point - at matched depth 5
their cycle costs 137.26 ms against our 147.5, only 7% apart - and at block 4 it costs 95.00
against our 144.9. Our curve is flat but high; theirs is steep with a cheap shelf.

> **READ THIS BEFORE QUOTING ANY CROSS-FRAMEWORK DEPTH NUMBER (2026-08-22,
> `mlx-cycle-capture.md`).** The two frameworks count depth differently: **their block *b*
> verifies *b* columns; our depth *d* verifies *d+1***
> (`engine/config.py:21-28` + `spec_epoch.py:2247-2257` vs `slope-sweep.md:13`). So every
> depth-matched comparison above and in `block4-shelf-probe.md` / `verify-slope-close.md` is
> **off by one column** - "their block 4 vs our depth 4" is really width 4 vs width 5.
> Matched by *width*, they are 1.06x at width 5 (137.26 vs 144.9) and **1.48x at width 4**
> (95.00 vs our n3 at 141.0). Match by width, not by the depth label.
>
> **Corrected 2026-08-22 (second pass), the files the first pass missed:**
> `slope-sweep.md`, `acceptance-metric-conversion.md` and `round-decomp-fused.md` each
> compared an `nN` row against a `block N` row. All three now carry strikes.
> ~~"we have no measurement at width 4 at all"~~ - we do: llama-bench **111.5 ms/pass** and
> the n3 round at **141.0 ms** (`slope-sweep.md`). What is missing is a *round decomposition*
> at depth 3. See **`width4-verify.md`**.

**UD line, first canonical mint (2026-09-09, TAG `prodpick-sep09-udv2`, prod `b3e6e4857`, the stored file
`Qwen3.8-27B-UD-Q4_K_M-SOA-V2.gguf` = V1 + the four remaining formats stored, `ud-remaining-quants.md`):**
`LINE=ud run-prod-pick.sh` = the depth-4 pick config: **22.54 / 22.70 at 300** (`73ea53bbe98f`), **23.70 /
23.74 at 600** (`5e76afaba36c`), partial env 20.81, MTP d1 17.76, batch-1 12.76 at 300; prompt eval 64.7 s
(8288 tokens, 128 t/s); every arm on the canonical UD shas. No Turbo4 arms (the UD line stays f16). The UD
line's own optimum is depth 3 (`ud-model.md`: +11% over depth 4): the same binary and file measured
**26.32 / 26.11 at 600 and 25.72 / 25.78 at 300 at depth 3** against V1's 25.35 / 25.40 and 24.74 / 24.85
(`run-ud-soa-gguf-ab.sh`, mirrored, same night) - +3.3% / +3.8%, b1 +0.6%, byte-identical. Rule check:
the file swap is a routing change; routes proved by the one-chunk `-v` runs and the per-op profile
(`iq3_s_soa` / `iq4_nl_soa` / `q3_K_soa` / `q6_K_soa` rows) in `ud-remaining-quants.md`.

## Six traps that have each cost a day

**1. n_predict is not comparable across harnesses.** Generation grows the KV cache, so
the same config reads ~25 t/s at `n_predict` 300 and ~23 at 600. `RUN_GDN_FUSE.sh` and
`RUN_GDN_WB_CEILING.sh` use 600; `RUN_DRAFTER_FINAL.sh`, `RUN_ROUND_DECOMP.sh` and
`RUN_SMALL_NE01.sh` use 300. Relative deltas within one harness are valid; absolute
numbers across harnesses are not. At 300 the run is ~67 rounds and controls spread
~0.4 t/s, versus ~0.02 over ~166 rounds at 600 - use 600 for small deltas.

**2. Check a benchmark shape against the model's own tensor list before believing a
per-shape result.** Until 2026-08-23 the "27B verify projections" perf set had a case
labelled `attn q` at **m=3072**, and **no tensor in Qwen3.8-27B has a 3072 dimension** - the
real `blk.attn_q.weight` is (5120,12288), in 16 of 65 blocks. Meanwhile `blk.attn_qkv`
(5120,10240) x48, `blk.attn_output`/`ssm_out` (6144,5120) x64 and the real `attn_q` were not
cases at all, and the case called "gdn qkv" is actually `blk.attn_gate`. That one phantom
shape was the *only* shape that ever lost on `nxpsg`, and it carried a routing conclusion
from run 3 (2026-08-22) until it was caught. Fixed in `3fc270c6d`: the set is now the six
real projections, each carrying its calls-per-round from the tagged profile so a per-shape
result can be weighted before it is believed. Read shapes out of the GGUF
(`gguf-py`, `GGUFReader`) or out of a tagged profile - not out of a comment.

**3. Some flags are silently inert in `test-backend-ops`, and a flat A/B there is not a
refutation.** `GGML_MV_REPACK` needs `src0->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS`,
and `test_mul_mat` only overrides the one-argument `build_graph(ctx)`, so its src0 never
reaches `ctx_weights` and the buffer is never marked. The flag then does nothing and the
arms read flat. **The pipeline name is the tell** - repack routes to a `_di` kernel, so if
the compiled name has no `_di`, the flag did not engage. Check the name, not just the number.
**Fixed for repack specifically on branch `metal-repack-inplace`: `GGML_MV_REPACK=2` drops the
usage requirement, and `MUL_MAT` then runs 1154/1154 through the deinterleaved kernels.** It
caught two real bugs the same day it existed (`repack-inplace.md`). The general lesson stands
for every other flag.

**4. Record a commit sha with every number.** head-to-head-cooled.md recorded a date and
no sha, 24 commits landed under it, and the rot stayed invisible until someone compared
against it and reported a bogus +5.8%.

**5. Sweep widths in separate processes when persistent repack is enabled.** A single
`llama-bench -p 1,2,...` process reuses model and repack state across cells, so later
widths can inherit a layout choice made by an earlier width. On 2026-08-30 the same
width-5/6 pair reversed ordering between a combined sweep and a second combined run.
Fresh-process cells were stable and matched the routed-kernel boundaries. The combined
numbers are discarded; use one `-p` value per process for a width curve.

**6. A copied `test-backend-ops` runs the CURRENT tree's kernels.** The binary links
`@rpath/libggml-metal.dylib` with an absolute rpath into its build dir, so a copy taken
before a rebuild silently loads the rebuilt Metal library. On 2026-09-02 a "base" copy
measured flat against the variant for exactly that reason (`fa-f16-spill.md`). A base arm
must be a separate checkout. Two arms that agree to the microsecond are a routing alarm.

## Methodology rules, learned the hard way

- **`test-backend-ops` times the FA kernels on a K/V layout the cache never has (2026-09-29).** `test_flash_attn_ext`
  allocates K/V head-major (each head's stream contiguous); the cache is cell-major (one row per cell, heads
  concatenated), which only `permute={0,2,1,3}` + `kv_view=false` reproduces. The f16 kernels run ~10% slower on the
  cache's layout at every decode extent and at 8K/24K prefill, Turbo4 0-2.5% - so a per-call FA number taken on the
  default cases is not the served kernel's time. The Qwen3.8 shapes now exist in both layouts in the perf list; time
  FA on the cache's layout (`run-fa-layout-timing.sh`), and a layout lever's ceiling with a kernel-side load-stream
  probe before building the type (`kv-layout.md`: the Turbo4 norm-plane relayout was refuted that way in an hour).

- **A pick change is a routing change, like a file swap.** The Sep 17 block-cap-7 pick silently turned the picked
  conv fusion off (the draft max sizes the recurrent snapshots, the snapshots size the carry copies, the copies
  overflowed the fusion's source cap) and nobody saw it for a day because the manifest said "picked" and the shas
  held. After a pick-config change (depth cap, slots, KV type, file) count the `fuse:` lines under
  `GGML_METAL_FUSION_DEBUG=2` at `-lv 5` and run the kernel census on the actual pick config. And a controller
  arm's greedy text is statistical (its width picks follow the cost EMA): gate kernel changes under the controller
  with the pick-trace replay, `run-specev-replay-gate.sh` (2026-09-18).

- **The KLD gate is a prefill-path gate (stated 2026-09-09).** `llama-perplexity --kl-divergence` scores
  chunks in 2048-token batches, so it prices the mul_mm tiles, the batched FA kernel and the GDN scan - never the
  decode-only kernels (mv widths 1..8, GQA decode FA, FA vec, GDN decode/in-place). Every KLD row to date is
  that. The decode kernels' numerics rest on byte-identical trajectories, which this list already says is not a
  numerics gate; a decode-path KLD is the same harness with `-b 4 -ub 4` on the same reference logits. **Run
  2026-09-09 (`ud-remaining-quants.md` on `exp/ud-remaining-quants`): the pick's decode path sits 2.6e-5 mean
  KLD from its prefill path (pairwise, 1/46 of q8_0's distance from bf16), the fork's native decode kernels
  4.5e-4 from the pick's; a decode-path base of the UD pick is kept (`kld-base-kld-pair-v1dec4-sep09.dat`;
  since 2026-09-17 as a zstd archive on `/Volumes/offload/kld-references/`, next to the q4 line's own
  `kld-base-kld-pair-q4dec4-sep17.dat.zst` - `run-quant-kld.sh` streams an archived base through a FIFO when the
  raw file is absent, `q4-decode-kld.md`) - price any new decode kernel form against it with `PPL_EXTRA="-b W -ub W"`,
  12-25 min per arm.**
- **A file swap is a routing change: prove the routes and re-mint (found 2026-09-07).** The f16 pick's
  2026-09-06 noon mint (60.5 s prefill, canonical `95eb7e65977e` / `6678b0507d41`) ran the PLAIN Q4_0 file;
  the stored Q4_0_SOA file that replaced it that evening was excluded from the acch, n64 and f16-B tiles
  by three type gates, so the pick prefilled 68.4 s (+13%) on `kernel_mul_mm_q4_0_f32` at pre-acch
  quality (KLD 0.054 / 90.7% = the plain pre-acch record) and on another text. Fixed on branch
  `turbo4-fa-stack` (`605190cf6`, `GGML_MM_SOA_ACCH=0` = old routing): 61.9 s with logging, KLD 0.060 / 89.9%
  = the acch lineage, text `5f32a6b9d371` (the SoA reader is exact where the plain reader flushes small
  scales). Re-minted with the fix: f16 pick 61.6 s / `5f32a6b9d371` at 600, 59.8 s / `822ce37ce2e5` at 300;
  Turbo4 line `baf08e7fa7ed`, 64.3 s (62.2 with `GGML_FA_TR=9`). These are the stored file's canonical
  lineages once the owner adopts the fix. `ud-model.md` step 16 F.
- **The plain (non-SoA) model files are gone (owner, 2026-09-06):** `Qwen3.8-27B-uniform-Q4_0.gguf`,
  `Qwen3.8-27B-DFlash2-pureQ4_0.gguf` and `Qwen3.8-27B-UD-Q4_K_M.gguf` were deleted for disk; the
  `-SOA-V1` twins are the files, and every `perf/*.sh` default now names them. A/Bs against the
  plain layout (`run-repack-*`, the runtime-repack arms) need `llama-gguf-repack --reverse` first,
  which restores the plain file byte-for-byte. The UD stored file needs a build with the stored
  types (on prod since the 2026-09-06 merge, `ud-model.md` step 13).
- **A kernel form that lands on one KV type stales every recorded comparison with the other.** The
  Sep 5-6 FA stack (QT, QR, Q16, the f16 GQA route) is f16-kernel-only; four days later the Turbo4
  paragraph's "Turbo4 w4 = f16 w5 round time" was off by 26% the other way (`ud-model.md` step 16).
  When a form ships for one line, either instantiate it for the other or re-run the other line's
  benchmark and strike the stale sentence the same session - a line that is not re-measured is not
  "unchanged", it is unmeasured.
- **A greedy-text sha is not a numerics gate; the KLD against the plain twin on one set of logits is.**
  The stored UD file passed three 600-token sha checks with a q5_K tile reader that rounded every
  small superblock scale (+8% mean KLD, -0.18 pt same-top); the plain-file arm scored in the same
  `run-quant-kld.sh` run exposed it in one table (2026-09-06, `weight-quant-kld.md`). Regenerate the
  plain twin with `llama-gguf-repack --reverse` (18 s) rather than skipping the arm.
- **A killed llama-server keeps its port for the length of its in-flight prefill.** `kill -TERM`
  is honored only after the GPU work returns, `kill -9` cannot interrupt the GPU wait, and the next
  fresh-process arm binds the same port (`SO_REUSEPORT`): its POST lands on the dying process and
  comes back empty, with nothing in either log. Wait for the pid AND for `lsof -ti :$PORT` to clear
  before launching the next arm (`run-ud-soa-gguf-ab.sh`, 2026-09-06).

- **`test-backend-ops -b Metal` is a vacuous pass (2026-08-28).** The backend is named
  `MTL0`, so `-b Metal` matches nothing, every backend prints `Skipping`, and the run
  still ends `3/3 backends passed OK`. A green correctness run proves nothing unless
  the per-backend line shows a real test count (`1155/1155 tests passed`). Use
  `-b MTL0`.

- **`GGML_METAL_PROFILE=1` invalidates all CPU-side timings.** It creates one encoder per
  op, inflating CPU encode 6-8x, and that cost lands on the submit path specifically, so
  uniform tick-deflation cannot correct it - it just relabels profiler overhead as "CPU
  submit". Every decomposition before round-decomp-fused.md's correction had this error.
  Measure CPU components unprofiled. GPU ticks stay valid.
- **Bandwidth costs translate to e2e; latency/occupancy costs often do not.** ggml-metal
  encodes with `MTLDispatchTypeConcurrent`, so small ops already run hidden under bigger
  ones - but the profiler serializes them and thus overstates their cost. This is why the
  GDN fusion (+9.5%, pure traffic) and the drafter requant (+3.8%) translated ~1:1 while
  small-ne01 routing measured 2.3x per-call and 0.0% e2e.
  Re-confirmed 2026-10-25 at width 8 on both lines with a deletion probe (`gdn-proj-shadow.md`): the census's 5120x48 row
  (5% serialized) is 0.4-1.1% on the q4 wall and 0 on ud. `GGML_MM_SKIP_NE01=<rows>` (branch `exp/gdn-proj-shadow`) prices any
  matmul shape's shadow in one pinned-width arm - run it before building a kernel for a small-op census row.
  Second row the same morning: q4 `attn_k/attn_v 5120x1024 n=8` is ~45% on the wall (1.07 ms, 0.9% of the round, x2), ud 0 -
  the shadow is row-specific, no fixed discount.
  **Bound it before probing it (2026-10-25 evening, `census-groups.md`, merged `9fd97533c`): `GGML_METAL_PROFILE=2` times the real
  concurrent schedule per concurrency group, and `perf/census-groups.py` joins it with the mode-1 log into a per-op wall bound
  [exposed_lo, exposed_hi] (every deletion-probe measurement above falls inside its bound; the 5120x48 row caps at 1.9 / 1.0 ms of
  its 7-8 ms charge). Decode hiding 1.15-1.18x, almost all in the GDN input group; prefill 1.00 everywhere. The full census runs
  both modes (`run-census-full.sh`); rank by `exposed_hi`, not by the serialized charge.
- **An isolated per-call A/B (`test-backend-ops perf`) is a warm-cache, one-op-in-a-loop number; before
  explaining a per-call-to-round shortfall by overlap, profile the graph.** `GGML_METAL_PROFILE=1`
  runs one encoder per op, so its per-shape us/call is the kernel's in-graph time with nothing
  hidden: if the serialized delta equals the wall delta, nothing was absorbed. The skinny direct
  tile (2026-09-30, `skinny-direct-mma.md` last section): -5.5/-3.4/-1.5% isolated, in-graph -4% on
  the K=17408 shape only and flat-to-+3% on every K=5120 shape, serialized -0.5 ms = the wall's
  -0.7 ms - the "35 ms hidden under concurrent encoders" reading was wrong. Tool:
  `perf/metalprof-ab.py <ctl.log> <exp.log>` (run ctl-vs-ctl first for the noise floor).
- **Keep `GGML_METAL_PROFILE` out of A/B harnesses unless it is the variable.** Running
  the failing case profiled and the fixes unprofiled once made three different "fixes"
  each look correct when the only variable was the profiler.
- **Harnesses must hold the machine awake, and until 2026-08-22 none of them did.** All four
  `perf/run-*.sh` now re-exec themselves under `caffeinate -dimsu` (set `CAFFEINATED=1` to
  skip). This is a no-op on AC, where `pmset sleep` is 0 - but on **battery** the settings are
  `sleep 1` and `displaysleep 2`, and these harnesses idle far longer than that in cooldowns
  (`run-head-to-head.sh`: 180 s up front, 120 s between runs). A battery run would have slept
  mid-harness and the next arm would have measured a cold cache and a ramping clock, with no
  error anywhere. **No recorded number is affected by sleep** - `pmset -g log` reports
  `Total Sleep/Wakes since boot: 0` over the machine's whole uptime (counter re-checked
  2026-08-28: now 3, but all three events are 2026-08-24 18:46-18:48 on battery - a
  plug/unplug moment, none during any benchmark window, so the claim still holds for
  every recorded number) - but nothing in the
  harness was enforcing that; it was the AC setting doing it. Verify with that counter, not
  by reasoning about whether the display was on.
  **Open, and not answered by that counter: throttling with the display off.** Sleep and
  clock/power dial-down are different mechanisms, and the machine has spent most of its
  uptime with the screen off. `caffeinate -d` covers it going forward. Whether it ever
  mattered is untested - the cheap A/B is one perf case run screen-on vs screen-off.
- **A leftover llama-server answers /health.** The next run then silently measures *that*
  server's config. llama-server ignores SIGTERM during Metal teardown, so killed harnesses
  leave servers behind. Harnesses must abort on a busy port and assert the listener pid is
  their own.
- Vary one thing at a time. A bit-identical sha across three supposedly different configs
  means the configs were not different - real races do not reproduce bit-exactly.

- **A bitwise route comparison through `test-backend-ops` needs `GGML_TEST_SEED` (2026-10-25).** Without it every
  input is drawn from `random_device` per process and the `GGML_TEST_DUMP` files of two routes ALL differ - the first
  pass of the 32-row FA tile's comparison read 45/45 DIFF for that reason alone; with `GGML_TEST_SEED=7` it was 47/47
  identical. The stock Turbo4 FA eval cases cover prefill shapes only at kv 256; kv 8448 with nb 512 / 107 were added
  for the real ubatch and tail shapes.
- **The pick harness's `turbo4-n3-300/600` arms are controller arms (2026-10-25, re-learned).** TURBO_SPEC runs the
  LLAMA_SPEC_EV controller with block cap 7; a sha that holds at 300 and moves at 600 there is a timing fork (the
  control arm forked to a third sha on its own the same hour). Gate a kernel change on them with
  `run-specev-replay-gate.sh` plus the seeded dump; do not chase the canonical pair (`mint-controller-arm-is-statistical`).

## File map

- **`prefix-slot-saves.md` - MERGED 2026-10-02 evening (`2ed5f4a4e`, owner: "Move the test saves to offload and merge"; was `exp/prefix-slot-saves`; post-merge multi-slot gate PASS both lines, prefix restart + classes arms 18/18 equal to fresh): slot saves of agent base prompts (pi, opencode), restored by a server-side lookup.** `LLAMA_PREFIX_DIR=<dir>`; a head save (the tokens all projects of a client share, prefilled to the exact cut) and a project save; `SLOT_SAVE` writes `<file>.meta` (model file, KV types, layout) and only matching saves are listed. Gate `run-prefix-gate.sh` on both lines, one slot / `-np 4` / size classes, sequential and concurrent: opencode 10.7K-token prompt, other project 79-85 s -> 27-29 s with the head, same project 0.5 s; project saves exact, head saves equal to fresh except at near-ties (priced with `NOSPEC=1`). Two restore bugs fixed on the branch: a save was tied to the slot count (KV reader), and an out-of-bounds read after a single-sequence recurrent restore (segfault on multi-slot). Tools `run-prefix-server.sh`, `prefix-save.py`, `prefix-fork.py`; captures in `kvquant-experiments/data/agent-prompts`. **Evening: `LLAMA_PREFIX_AUTO=1` - the server writes the saves itself during ordinary prefills, a head per client and a project layer on it (`llama_state_seq_set_tail`), cut on ubatch boundaries with no checkpoints: every arm of `run-prefix-auto-gate.sh` equals a fresh prefill (dlogprob 0); a new session of a known project prefills ~1000 tokens (9 s opencode, 5 s pi), a layer is ~340 MiB.** Open: the controller arm. **2026-10-04: the container's real pi prompts served live (`perf/serve.sh q4 PREFIX=1`, agents on the `container` bridge at 192.168.64.1:8093): head 3985 tokens shared across workspaces, head + layer written in flight, after a restart both workspaces restore and prefill ~850 tokens (6.6-7.2 s vs 61.9 s fresh); `capture.py` bind arg, `prefix-save.py HOST=`. 2026-10-05: the ud line the same way (`PORT=8093 PREFIX=1 perf/serve.sh ud`, harness-driven from the captures): cold restores 7.3 / 8.0 s vs 41.9 / 66.4 s fresh, generated tokens cold == warm. opencode too, both lines, captured headless (`container run ... opencode run`): 11.0K / 14.1K-token prompts, 7207 shared, cold 6.7-7.8 s vs 81-112 s fresh, sha cold == warm; six saves per line, 2.3 GB. 2026-10-05: REFRESH RULE built + gated on `exp/prefix-refresh` (~~NOT merged~~ MERGED 2026-12-24, gate 20 / 20 arms equal to fresh on ud; two prompts inside the 32-token window displace each other - last section of the note): a save differing from the just-written one by <= LLAMA_PREFIX_REFRESH_DIFF (32) tokens is deleted with its layers - opencode's daily date no longer leaves dead layers, the first project is re-layered on its first change; three arms pass, sha cold == warm.**
- **`session-corpus.md` - MERGED 2026-10-02 (`c98f2af5c`, owner: "Ok, merge it"; was `exp/session-corpus`); the session corpus: recorded agent sessions replayed teacher-forced.** Thinking on (xhigh), tool calls over a pinned tree (`kvquant-experiments/data/session-repo` = `git archive 7ac100447`; recordings write into a per-recording clone, `session-work`). Harness `run-session.sh` + `session.py` (record / replay / report); scripts in `perf/session/`: `<name>.user.json` = the user turns, `<name>.json` = the recording that replay feeds. Controller vs pinned depth 3, decode t/s (ud / q4): `pilot10` +3.5% / +3.4..4.0%, `edit11` +5.8% / +11.5..13%, `long29` (to 140K, 78% thinking, one pass per arm) +2.5% / +6.5%. Scripts only, no pick change, no mint. Open: the second pass of `long29`, its 12 unrecorded user turns, slot saves at chosen turns, the k histogram per segment.
- **`run-width-sweep.sh` - 2026-10-01, the fixed-depth verify-width sweep on the current pick:** widths 1-8 + the controller arm, both lines, Turbo4, 300 and 600 tokens, through `run-prod-pick.sh` (so the manifest env); `STAMP`, `PASSES`, `SWEEP_LINES` (not `LINES`: the zsh trap), `DEPTHS`. ~1 h 40 for two passes on both lines. The Oct 1 table is the first block of "The prod pick".

- **`ctx-class-cache.md` - 2026-09-25 evening, branch `exp/ctx-class-cache-gate` (VERIFIED, owner asked "does prompt caching still work with varying context sizes, 4 streams of k, 2k, 4k, 8k"): the prompt cache under `--ctx-seq-sizes 4096,8192,16384,32768` - attention-KV prefix reuse, the recurrent (GDN) checkpoints and the host-RAM prompt cache (`--cache-ram`) all work with the size classes; 16/16 requests in their class, 10/10 continuations reuse >= 99%, cached text = uncached text (15/16, one 48th-token tie; every logprob delta is on the first generated token = tail-prefill shape numerics), the RAM round trip byte-identical. Tool `run-ctx-class-cache-gate.sh` + `ctx-class-cache-driver.py` (~25 min at K=4096, `--phase verdict` re-prints the table). FOLLOW-UP the same evening (owner: 'Let's see where it brings us'): the idle-slot RAM copy is a duplicate that is never loaded in split mode (a similarity pick keeping >50% never saves, so never loads); two opt-in server rules on the branch - `LLAMA_CACHE_SAVE_TAIL=N` (save the slot when >= N decoded tokens will be overwritten) + `LLAMA_CACHE_LOAD_CKPT=1` (score a cached prompt by its resumable tokens on a recurrent/SWA context) - with `--no-cache-idle-slots`: cache peak 7.9 GB -> 3.0 GB, the consumed entry (A5) restored 2608/2639, the overwritten branch (B6) restored 5086/5114 from the cache, the concurrent round 22 -> 3 s, every T1-T4 sha unchanged (arms `ctxcache-arm{A,B,C,C2}`). Then the CHECKPOINT ANATOMY (owner: 'Can you dump a checkpoint to disk?'): `LLAMA_CKPT_DUMP=<dir>` + `ckpt-dump-decode.py` - a checkpoint = 149.6 MiB of GDN state (48 layers x 3 MiB S + 0.12 MiB R, f32, fixed) + 20-40 MiB of the DFlash drafter's ENTIRE KV cache (a plain KV cache ignores PARTIAL_ONLY; bounded by its 2048 cells) + 0 spec; `LLAMA_CKPT_NO_DFT=1` drops the drafter part on a truncatable drafter: every checkpoint 149.6 MiB, byte-identical (arm `ctxcache-armD` = arm C2's shas), cache peak 3.0 -> 2.7 GB. Then the LOSSY-CHECKPOINT EXPERIMENT (owner: 'Hypothesize away'): the state's mantissas are incompressible (zstd 92.7%), but per-head SVD shows effective rank 1-7; `LLAMA_CKPT_LOAD_DIR` + `ckpt-lowrank.py` + `ckpt-lowrank-driver.py` restore rank-k / f16 states in place of the exact blob: rank 4-16 = exact text at 2.2K (mean top-20 KL ~1e-4), 5-50x worse at 8.5K (rank 32 = 5.6e-4, rank 4 = 6e-3 = the Turbo4 cache's price for 16x less), f16 = noise level in 2 of 3 cases; the price COMPOUNDS over a long re-prefill (4 tokens: 1e-7..1e-5) - one prompt per size, a first look. Nothing adopted. LONG LENGTHS (12K/24K/48K/96K classes, 57K-token top stream, arms `ctxcache-long-arm{A,P}`, both PASS, all shas equal between arms): the defaults fill the 8 GB cache and evict (7 entries, 7984 MiB) and the consumed-entry stall is 59 s at the concurrent round; the proposed set: 4 entries 2875 MiB, no eviction, round 4-5 s, checkpoints 149.6 MiB at 57K, a 1.1 GB save still ~100 ms. 2026-09-26 OWNER: '2, while accepting loss of acceptance' = the four behaviours are CODE DEFAULTS (save-on-overwrite 64, checkpoint-aware cache scoring, no drafter blob in checkpoints, no idle-slot saves in split mode; off-switches LLAMA_CACHE_SAVE_TAIL=0 / LLAMA_CACHE_LOAD_CKPT=0 / LLAMA_CKPT_NO_DFT=0 / LLAMA_CACHE_IDLE_SPLIT=1); `--no-cache-idle-slots` no longer needed on split-mode servers. Gates on the default binary recorded in the note's 'Defaults' section. 2026-09-26 COLD STATE ON DISK (owner: 'move everything except the kv cache to disk', branch `exp/cold-state-spill`): checkpoints and prompt-cache entries spill to unlinked temp files right after capture (`common_cold_blob`, default on, `LLAMA_COLD_STATE=0` = RAM, `LLAMA_COLD_STATE_DIR=<dir>`), the live KV stays; smoke byte-identical RAM vs disk, 150 MiB checkpoint spill 15 ms / restore 11 ms, 196 MiB entry spill 19 ms / read 10 ms; gate arms `coldspill-q4-{disk,ram}` BOTH PASS, all shas identical between arms, server RSS peak 20.30 vs 24.34 GiB (-4.0 GiB, the cache + in-slot checkpoints); MERGED TO PROD 2026-09-26 (owner 'Yes do it'); ~~OPEN: prod binary not rebuilt at the merge + multi-slot gate both lines pending~~ CLOSED 2026-09-27: prod rebuilt, multi-slot gate `coldspill-rebuild-0927` short + long PASS on both lines, all reference shas held.**
- **`per-slot-ctx.md` "the packed layout" - 2026-09-25, branch `exp/kv-size-classes` (MERGED TO PROD dc02ff4d6, owner: "Bring it onto prod"; post-merge gates on the prod binary: split PASS 3/3 + 8/8, classes PASS 3/3 + 8/8; worktree removed, branch kept; Turbo4/Turbo4: 6336 -> 1980 MiB):** per-slot context sizes built - `--ctx-seq-sizes 98304,8192,8192,8192` packs the streams back to back (one long coordinator beside short executors); 96K + 3 x 8K = 3030 MiB KV vs 9696 for 4 x 96K (-69%), output byte-identical to the split arm (multislot gate split PASS 3/3 + 8/8, new `ARM=classes` PASS 3/3 + 8/8, FA ops 4869/4869); new FA input `kv_off` (src[6]) + Metal `_kvo=1` kernel variants for mixed-size batches, the uniform layout builds the old graph; server picks the smallest idle slot that holds the prompt.
- **`per-slot-ctx.md` - 2026-09-24, branch `exp/ctx-classes` (ADOPTED ON BOTH LINES 2026-09-24 as NUM-TG - q4 in the morning, owner: "I'll go with your recommendations"; ud in the afternoon after its paired pricing, owner: "Take them on ud"; MERGED TO PROD e12330da1, minted `prodpick-sep24-gqawmin-{q4,ud}`, the mint's multi-slot call now passes `LONG=1`):** the per-slot context sizes work. The baseline's mix round decomposed: the +110 ms/round beside a 96K coordinator is the coordinator's OWN width-2 attention on the 8-row tile without GQA reuse (the slot budget puts a 4-slot round at width 2), not the executors reading its extent - the per-stream KV extent lever (`ggml_flash_attn_ext_set_kv_len`, byte-identical on 14/14 shas) is inert. `GGML_FA_GQA_WMIN_MS=1 GGML_FA_GQA_WMIN_KVMIN=8192` (the GQA tile at widths 1-2 on multi-stream calls over 8K cells): mix round 225 -> 146 ms, coordinator 7.5 -> 11.6 t/s, executors 7.8 -> 12.1 per stream (5 slots: +35%), one-slot and short-extent shas untouched, multi-slot width-1/2 text moves; pairwise KLD vs the old route 0.0022 / 98.9% same-top, but the float64 node reference and the exact-f16-cache KLD both put the new route closer to the truth (0.0090 vs 0.0107). Slot budget 16 + the 16-column tile: a wash. The size-class layout is now a memory lever only. Gate: `run-multislot-gate.sh LONG=1`. **Evening RESOLUTION (owner: "Just go for it", branch `exp/fa-gqa-w12-ss`): the "8-row tile at gqah=1" of the morning sections was a mislabel - the one-stream width-1/2 route is the VEC kernel (`GGML_FA_VEC_MAX=3`; no `fa-route:` line = the vec getter), and the gqah=1 tile is byte-identical to the GQA tile at widths 2 and 4. `GGML_FA_GQA_WMIN=1` (the GQA tile from width 1 on every cache/stream count/extent) PICKED on both lines: per call 0.19-0.28x (Turbo4) / 0.20-0.76x (f16) of the vec call at 8K/100K; e2e no-spec +1..8%, MTP depth 1 +3..4%, f16 shas held, only the q4 Turbo4 no-spec text moves (`turbo4-b1-300`, a new mint arm). Tools: `run-fa-w12-timing.sh`, `fa-residual.py`; skill 4b: name a route from its `fa-route:` line.**
- **`slot-mix.md` - RESOLVED 2026-09-23 evening, MERGED TO PROD adea1cc69 (fix 6ed433a2f; owner: "obviously we're going to want the fix in prod"; post-merge smoke on the prod binary = the branch gate's shas at 3 slots f16/Turbo4/full pick, one slot fa07afbb6c44; re-mint pending), START HERE for anything multi-slot:** speculation at >= 2 sequences was broken since 2026-09-07 by ONE bug - the `GGML_MM_F16B` f16 activation scratch was never reserved for the folded per-sequence `[K,T,S]` matmuls (the encoder gated on the 2D fold, the alloc-size query on the 3D op): garbage logits, NaN drafter caches and the "scheduled buffer never runs" GPU hang were the overrun landing on a live tensor, the drafter, or unmapped memory. Tools that found it: the Metal sync guard `GGML_METAL_SYNC_TIMEOUT`, the 40 s reproducer, flag stripping (`UNSET_ENV`), `LLAMA_MM_DUMP`, `LLAMA_TRACE_DUMP` per-node diff. Every one-slot mint was blind: a multi-slot mint arm is the open item. The per-slot context baseline harness `run-slot-mix.sh` can now run with speculation on.
- **`fa-w8-gqa-tile.md` - Form A BUILT + PRICED 2026-09-30 evening on `exp/fa-w8-gqa` (worktree `llama.cpp-faw8`), adoption = owner:** `GGML_FA_GQA_WMAX=8` (manifest: proposed, BI, both lines) lets the GQA tile take verify widths 7-8 where the 24-row plan would (Turbo4, the line's TR class): the plain batched kernel's six KV passes per KV head become two 24-row tiles. Per call at 200K -21% (ud class) / -15% (q4 class); e2e ud 200K pinned width 8 from the disk save: round 301.4 -> 271.7 ms (-9.9%), +10.9% t/s, sha identical x4, FA bucket 151.8 -> 121.3 ms with every other bucket flat; 8K depth-7 shas canonical on both lines. Form B (a 48-row tile) NOT built: A landed at 1.91x the tiled width-4 call, so B's prize is the second pass's chunk overhead only (a few percent per call); the census profile of the width-8 arm is the next step if it is wanted. Trap recorded: the cherry-picked slot-save harness lacked the DEPTH pin (`5da57847a`) - the first pair ran the controller and read as width 4.
- **`slot-save-hybrid.md` - MERGED 2026-09-30 evening (`57ff2260b`, owner: "Prod it"; was `exp/slot-save-hybrid`, f21d0f8a2+); prefill once, "write slot to disk", restore per arm.** Prod's server now writes and reads the sidecars; gate = the 8K save/restore round trip on the prod binary + the pick arms (`slotsave-prod-*`, the section below the pick block). Which sidecars a prod save needs (the note's last section): `.ckpt` (the GDN checkpoints) is mandatory on the hybrid model; `.dft` + `.spec` are a pair, optional for a conversation resume (-2.4 pt acceptance over 300 tokens, the dip gone by round 20), kept for measurement. The stock `--slot-save-path` re-prefilled everything on the hybrid model (no checkpoint to roll the GDN state back to) and lost the DFlash feature ring (acceptance dip, tie flip); the branch adds `.ckpt/.dft/.spec` sidecars and `common_speculative_{get,set}_state_full`; gate: restore == in-process reuse at 8K and 200K (sha, acceptance, round). **200K measured on ud, width 4:** prefill 53 min (63 t/s), decode 15.4 t/s, round 159 ms, FA 62 ms = 37% of the round (linear in KV, ~2x the post-lever 96K per call), matmuls flat at 66 ms; the decode FA kernel is the whole board above 100K. Save `kvquant-experiments/slots/ud-200k*` (4.0 GB, restore 1.1 s), harness `perf/run-slot-save-gate.sh`. Owner: measurement paths keep the full drafter state (`measurement-determinism-over-size`).
- **`skinny-iq4xs-hdr.md` - MERGED + PICKED + MINTED 2026-09-30 night (owner: "Cheap is good?" then "Go for it"; prod `5ad1809c5`, mint `prodpick-sep30-iq4hdr-ud`, replay-gated 0 desync):** the width-8 matmul board at 200K after the FA tile (114 of 272 ms, 2.0x the byte floor vs 1.2x at width 4: issue-bound dequant in the generic skinny tile; iq4_xs the largest bucket at 2.5-2.7x floor) and its one cheap item: the K-quant header-once pair reader (`GGML_MM_SKINNY_KQ2`) never reached iq4_xs. `GGML_MM_SKINNY_IQ4XS_HDR=1` (proposed, BI, ud): text 5502 -> 5234 B at 0 spill, -6..-8% per iq4_xs call at widths 6-8, byte-identical on real Metal output (12/12 dumps), 8K depth-7 sha canonical, ud 200K width-8 round 271.7 -> 269.4 ms (-1.0%) sha x4, iq4_xs bucket 46.5 -> 44.1, rest flat. Branch `exp/skinny-iq4xs-hdr`.
- **`skinny-direct-mma.md` - OPEN STUB 2026-09-30 (owner: new ideas for the wider kernels), START HERE for the verify-width 6-8 tiles:** dequantize the A tile straight into the `simdgroup_matrix` registers through `thread_elements()` (the FA quantized-K/V trick of 2026-09-06, -38..-45%/call there), deleting the threadgroup stage + two barriers per K slice - the 36.9-point `dequant + A stage` issue block of `skinny-stall-attribution.md`. Prescreen spill first; byte-identical by construction if the half values and k order match. Nothing built. **2026-09-30 BUILT + PRICED on `exp/skinny-direct-mma` (record on the branch; worktree removed at park): `GGML_MM_SKINNY_DIRECT=11`, byte-identical (sha `86213d038a29` 4/4 at depth 7), isolated -5.5/-3.4/-1.5% per call, ~-0.5..-0.7 ms per q4 width-8 round; six forms refuted with the per-instruction profile. In-graph profile the same afternoon: the isolated gain survives only on the K=17408 ffn_down shape (-4%), every K=5120 shape is flat to +3%; the round saving is the serialized in-graph delta in full, nothing hidden under concurrency. Manifest PROPOSED (BI, q4); the UD port is sized, not built; owner decides.**
- **`kernel-perf-model.md` - OPEN STUB 2026-10-29 (owner: "we should build a model that can predict with at least some accuracy how a kernel will perform"), START HERE for a fleet-wide per-op time model:** target = in-graph `us_call` per census row and the group wall, dataset = the 92 joined Oct 24 census rows + the issue-probe pairs, first milestone = floor model + per-class residual with a by-kernel held-out split (fit ud, score q4), then MIR load-use distance + APS residency as features for the skinny/FA rows; the skinny width-8 tiles are the hard case, not the prize. ~~Nothing built.~~ **BUILT 2026-10-30..11-02, merged to prod 2026-11-10 (per-kernel layer; the probe hook `GGML_METAL_PROBE`/`_FORM` NOT merged, it stays at `exp/fa-decode-model` eb8495914):** measured unit table (`perf/agx-latency`) + in-order N-stream simulator (`nstream-sim.py`) over the machine-IR join; mul_mm at 97-99% of the 7.8 TFLOPS roof, skinny tiles at production residency mean 11% (q4_0 -3% .. iq4_xs -20%), FA decode +4.8%, one stream per port poor (+16..+29%); totals better than deltas (a -14% forecast measured -2%); delivered `GGML_MM_SKINNY_HALFB=1` + the hazard-interval fix (ud +1.0..1.6%). Read the dated "State" block at the top of the note first. ~~OPEN, start there: op interaction (groups, hazards, barriers -> the group wall).~~ **Op interaction: `op-interaction.md` (2026-11-10, merged) - the group-wall law (width 8 within 3-4% per group, nothing fitted), encode order = start order (`LLAMA_QWEN35_CHAIN_FIRST=1` PICKED on ud), and section 4c: why "more threadgroups for the small matmuls" is not a lever (a fixed cost per dispatch read as a rate; re-cuts flat or slower in August and again on today's kernels, both lines). Left for the 5120-row single-op matmuls: split-K, a numerics decision (owner's).** **Split-K BUILT + PRICED 2026-11-10 evening on `exp/splitk-single-op` (`splitk-single-op.md`; PARKED 2026-11-11 - owner: combine it with something that already changes the lineage; the code is on the branch only, the note says how to take it up; paired against bf16 the split and unsplit kernels are indistinguishable): `GGML_MM_SKINNY_KS=8` - K slices as grid threadgroups + a combine dispatch for `ffn_down` and the out projections on both lines; width-8 round -4.2% (q4) / -3.0% (ud), +0.8..0.9% at the picks on the standard prompt; a new sha lineage (decode KLD 7e-6 q4 / 1.3e-5 ud pairwise at width 8); slices inside one threadgroup refuted.**
- **`w8-decomp-sep18.md` - OPEN 2026-09-18 (owner: "profile away"), START HERE for the UD width-8 verify round / adaptive depth on ud:** both lines profiled at fixed width 8 and 4 under the manifest env (`run-w8-decomp.sh`, `w8-decomp-compare.py`): ud (7,7) 179 ms vs q4 127; the FA route is NOT it (+0.6 ms), the generic skinny tile over the stored SoA formats is (bulk formats 2.3-2.6x floor at width 8 vs q4_0's 1.6-1.95x, 1.3-1.4x at width 4) plus the q6_K head (+7 ms). Static MIR per K-step: q4_0 220 / q4_K 285 / iq4_xs 280 (40 device loads = the LUT) / q5_K 415. Levers in order: (1) the B-split was never ported to `kernel_mul_mm_skinny_t` (byte-identical, ~-9 ms/round), (2) iq4_xs LUT out of device loads, (3) q5_K high-bit plane, (4) scale decode amortized across the step's two tiles. ~~The per-instruction profiler is DOWN since the macOS 27 upgrade (2026-09-16 11:38; dy replay streams no counters, `gpudebug` v1.0 collects an empty performance tree) - censuses give timings + static counts only.~~ 2026-10-24: profiler AND machine-IR join live again, full census of the pick in `kernel-census.md` (dated section).
- **`longctx-inventory-sep15.md` - OPEN 2026-09-15, START HERE for long context / prefill:** the current pick (UD, Turbo4, depth 3) profiled at 25K and 96K, prefill and decode by op, the FA ladder, the byte floors and roof ratios, the ranked lever list (Turbo4 decode FA 31% of the 96K round at 45% of roof; prefill FA 36% of 96K prefill at 65% of roof; K-quant mul_mm dequant economy ~3-7%); harness `run-longctx-pick.sh` (manifest-driven, supersedes `run-longctx.sh`).

Current state:

- **prod-pick: this file** + `run-prod-pick.sh`
- **`prefill-decomp.md` - opened AND RESOLVED 2026-08-28 evening (owner: "anything
  prefill is arguably a bigger win for me" ... "can you verify that's real?").**
  Prefill wall 68.1 s decomposed in three passes: ~~18.4 s of cheap unattributed
  CPU between batches~~ - a 40 s `sample` mid-prefill showed the main thread is
  **100% GPU-wait** (the "gap" is a bare `llama_context::synchronize()` in
  update_slots that no spec-prof timer brackets), and the op-sum matches the wall
  within 5%: **prefill is GPU-busy end to end, mm at ~97% of our own 6.96 TFLOPS
  mul_mm roof, drafter free. No server-side money.** The remaining prefill levers
  are kernel-plane: mul_mm vs the 8.1-9.2 hardware peak (the decode
  instruction-economy wall, ~1:1 transfer to prefill), the FA ladder (~3.8 s,
  quadratic), GDN (~2.4 s). MLX's identical 68.0 s wall is explained. Method
  lesson inside: for main-thread attribution, `sample` FIRST.
- **`drafter-graph-count.md` - the drafter-plane stub (2026-08-28 pm, owner: "stub it"), and
  its premise fell the same evening - read its correction block first.** ~~The
  drafter runs ~3.1 full ~1 GB weight-streams per round (enc + inject + draft
  decode, each 4.4-4.6 ms at ~235 GB/s); each graph removed ~+3.8% e2e, single
  forward ~+8%~~ - that read submit-prof's 64-graph window averages as per-graph
  facts. Real split (dflash-prof, same log + m2 dump): draft decode ~13 ms, enc
  ~0.6, inject ~0.55; total ~14.6 ms/round ~12.5%. The fusion lever collapsed to a
  ~1.2 ms ceiling and was then BUILT the same evening (owner: "just do it"; branch
  `drafter-fused-inject`, harness `run-fused-inject.sh`): `DFLASH_FUSED_INJECT=1`
  runs the enc fc+norm inside the injection graph, one decode per process() chunk.
  Alone it is flat, but it removes the readback sync that blocked ASYNC_INJECT and
  the pair goes submit-only: **+0.76% e2e at 600 (interleaved, repeats +-0.005),
  byte-identical, both canonical shas hold** - adoption into the pick is the
  owner's call (`DFLASH_FUSED_INJECT=1 DFLASH_ASYNC_INJECT=1`). Both remaining
  doors opened same evening (owner's ask): **drafter attention window
  `LLAMA_DRAFT_WINDOW=1024` measures +1.94% e2e with acceptance IMPROVED (50.1 vs
  49.8), knee bracketed (512 +1.25%, 2048 +0.94%), sha-safe by construction,
  `run-draft-window.sh` - adoption owner's call**; ~~TOP_K's 1.09 ms is a serialized~~ (BUILT 2026-09-19 after the owner released the hold: `GGML_TOPK_STREAM=1`, 12-14x per call, `draft_call` -0.8/-1.5 ms at width 4/8, `topk-stream.md`; the rest of this sentence is the record) TOP_K's 1.09 ms is a serialized
  merge-ladder structure (~5 MB data), streaming two-dispatch design scoped in the
  stub, prize ~+0.8%. Remaining: elementwise tail, drafter-design questions (head
  ~30% of the drafter).
  Speculation is lossless, so the canonical shas gate any drafting change;
  acceptance is the quantity to watch. Read `drafter-pipelining.md` first
  (serialization anatomy, the section-3 queue blocker; its correction (a)
  "fusion impossible" is struck - the wide-decode route sidesteps it).
- **`cpu-round-overhead.md` - the CPU stub, opened and ANSWERED 2026-08-28, and its
  premises fell the same day - read its Status block first.** ~~CPU-side per-round
  cost ~17 ms = submit 9.4 (flat across four picks, never decomposed) + drafter CPU
  ~8 (attribution blocked by the profiler key collision; the per-context tag from
  `round-decomp-fused.md` is the first move).~~ The 9.4 was a PROFILER ARTIFACT
  (deflated-profiled CPU, the method this README bans; real 2.2-2.6 ms and mostly
  hidden - measured by the new `GGML_METAL_SUBMIT_PROF=1` GPU-timeline profiler),
  the drafter CPU was ~0.7 (the stub quoted the attribution `round-decomp-fused.md`
  itself struck), and the per-context tag had already landed 2026-08-22. Corrected
  round at 600 units: 115.5 = ~110.2 GPU busy + ~5.3 CPU-exposed; the largest CPU
  item (~3.6 ms) is `ggml_metal_get_tensor_async`'s blit-behind-the-graph logits
  readback - the `GGML_METAL_GET_MEMCPY=1` experiment replaces it with a
  memcpy-after-wait (branch `cpu-round-overhead`). The mv plane is walled at
  1.3-1.5x; this plane's honest ceiling is ~4% e2e. Re-run the round decomposition
  at the extended pick together with this work, not before.
- **`shortk-head.md` - the lm_head whitelist lever: +3.04% e2e, ADOPTED into the pick
  (2026-08-28 morning, branch `mv-shortk-head`, owner: "add it").** The previous
  night's "whitelist-XL refuted at 1.89x floor / short-K wall" was a PHANTOM - its
  synthetic ran `GGML_MV_REPACK=1`, which silently un-routes SoA arms in
  test-backend-ops, so ext was A/B'd against ext. Engaged for real, the head runs
  w5r4h at 1.21x floor (-36%/call); a second silent fallback (mixed-width repack
  cache conflict - the head's first repack call is width 1-3 and pinned the di
  layout) then blocked the win in-server and was fixed by pinning XL tensors to the
  SoA layout at creation. **`GGML_MV_SOA_WL_XL=1` measures +3.04% at the pick (24.93
  -> 25.68 at 600 units), byte-identical, b1 control inert - BOTH lm_heads ride
  w5r4h: the drafter's is also one width-5 call per round** (an intermediate "the
  drafter head is ne11=2, never a lever" claim was a truncated-grep artifact,
  corrected in the file; commit `a2e13ef0a`'s message carries the error). The
  short-K kernel cells (r6/r8rs/r8cs, `GGML_MV_SOA_SKH`) are refuted - kept
  unrouted. Both silent-fallback lessons are in the metal-kernel-prescreen skill.
- **`round-decomp-w5n4.md` - the round decomposition AT THE NEW PICK (2026-08-28
  night).** Round 120.2 ms real at 300 units (26.847 t/s anchor, 1.56 b1 floors):
  verify GPU 93.9 (six w5 projections 56.8-68, lm_head 3.9, FA 6.3, GDN 3.3,
  small-op tail ~12), drafter 16.6, CPU submit 9.4, accept 0.35. **The non-kernel
  ledger is 48 ms = 40% of the round** (was 31% at n6) - the next frontier is
  drafter + FA + the small-op tail + submit, not the mv kernels. (Corrected same
  night: the dflash drafter drafts at width 5 and its FFN already rides w5r4h.
  ~~The open lever is the whitelist gap: drafter lm_head ~3.7 ms + small shapes~~
  ANSWERED next morning, `shortk-head.md`: the lm_head whitelist lever is real on
  BOTH heads - target verify and drafter, each one width-5 call per round - and
  measures +3.04% e2e, adopted into the pick.)
- **`m4-width5-crossover.md` - the width-5/6 result (2026-08-28, same branch).** The width-5
  SoA scalar cell, built despite the re-sweep's deprioritization: w5r4h (4 rows, half
  product) wins all six projections 25-31% over skinny and +25.8%/+25.2% e2e at
  dflash n4 / MTP d4, byte-identical output, n3 control inert. **dflash n4+w5 beats
  dflash n3 by +1.4% same-board - the operating point moved again and was ADOPTED as
  the prod pick 2026-08-28**. The width-6 cell was built the same night on the owner's
  ask and REFUTED (w6r4h loses to skinny on 5 of 6 shapes, -8 to -14%; depth 5 cannot
  contend; e2e skipped, harness staged): **the crossover is between widths 5 and 6,
  and the WALL IS NAMED** - the w5/w6 decode pair shows the whole superlinear cost is
  diffuse stall (10.5% -> 22.1% at LOWER register count and better per-column
  economy): single-simdgroup load-latency hiding runs out of register-bounded
  software-pipelining distance, which skinny's threadgroup staging sidesteps
  structurally - closing the parked "why does MMA win above ~5" question.
  Half-product inverts at 2 rows (+14%) while paying at 4 (-7%).
- **`m4-width4-r4kp.md` - the width-4 result and the largest single result on record
  (2026-08-27 eve, branch `m4-width4-r4kp`, unmerged).** The 283 us verify_m4 parity
  target is BEATEN: v3 runs ffn_down at 240 us (-28% vs R2, 1.13-1.27x faster than
  their kernel's own best config), e2e **+21.2% at dflash n3 (25.15 t/s) and +20.1%
  at MTP d3 (24.48)**, n6 control inert at +0.04% byte-identical. At matched
  n_predict 600, n3+v3 BEATS the n6 operating point by +9.3% - and the pick DID move
  2026-08-28, one point further (n4+w5, see `m4-width5-crossover.md` above).
  The lever was NOT the K-split (~1%) or the tile (~4.6%): it is source-level codegen
  - signed-int indexing + planar row pointers hoisted out of the K loop - worth -21%
  alone, which every SoA/ext kernel had been leaving on the table. Width 7 does NOT
  transfer (skinny wins 1.5-1.7x, MMA amortization; measured, closed). **The depth
  re-sweep is DONE same night (`run-depth-resweep.sh`): depth 3 is the new optimum
  for BOTH spec types (dflash n3 24.82, MTP d3 24.09, next-best point 22.78), the
  MTP-vs-dflash acceptance curves cross between depth 2 and 3 on matched text, and
  the widths-5/6 cells are deprioritized (n4 is 4.7 t/s behind n3 - a ~20% kernel
  saving cannot reach the optimum).** Open: adoption only (v2-vs-v3 numerics,
  repack residency). **The deprioritization and the depth-3 optimum did not survive
  the next day - see `m4-width5-crossover.md` above.**
- **`verify-width-instruction-economy.md` - READ WITH the open task (2026-08-25 eve).**
  The first counter-profiled width-7 pass, and the unifying mechanism for the whole
  width-4 refutation series: verify kernels are instruction-throughput-bound (~3
  simdgroups/core inflight for every kernel, DRAM never the wall), and x-floor tracks
  compiled instructions per weight byte (nc2 20.8 -> 1.16x, R2 33.9 -> 1.82x). Next
  ~~Next probes are instr/B reducers~~ **ALL THREE REDUCERS ANSWERED 2026-08-25, the
  list is closed**: sumy-fold REFUTED +15-32%/pass (`width4-sumy-fold-refuted.md`);
  bf16/f16-pair y CLOSED offline, f16 already folds to 16-bit operands
  (`width4-y-operand-width.md`); base-pointer addressing REFUTED flat-to-+8%
  (`width4-addressing-refuted.md`). ~~The width-4 mv instruction stream is what the work
  intrinsically costs.~~ **REFUTED 2026-08-27 (`m4-width4-r4kp.md`): the stream was
  address-generation codegen, not intrinsic work - int indexing + hoisted planar
  pointers cut it 30.4M -> 24.9M and -28%/pass.** The mm/skinny half is ALSO rewritten 2026-08-25
  (`skinny-staging-refuted.md`): B-direct and sa double-buffering both measure flat, so
  the tg-L1 staging mechanism is refuted and ~~the skinny wall is unidentified~~ the
  surviving skinny frame is `ffn-utilization.md`'s: stream + arith paid in series,
  ceiling max(stream, arith), ~54 ms/round at w7 from overlap - the probes eliminated
  staging/barriers/grid as CAUSES of the non-overlap, leaving single-stream
  issue/ALU-input contention as the suspect. The
  ffn_down grid fix is refuted too (`skinny-grid-refuted.md` - inflight rose with zero
  time change). **Every kernel-local lever on both walls is now measured and closed**;
  what remains is the drafter head, operating points, and ~~the per-kernel decode of
  their capture~~ **DONE 2026-08-27, `omlx-verify-m4-decode.md`** (the head-to-head
  itself is done - `head-to-head-aug25.md`).
  **The contention suspect is CONFIRMED per-instruction 2026-08-27
  (`skinny-stall-attribution.md`)**: the w7 skinny kernel is 77% issue / 23% diffuse
  stall (largest single stall site: a barrier at 2.8%), and the dequant+staging stream
  costs the same issue time as the MMA stream. Both walls are instruction economy.
- **`width4-gap-decomposition.md` - ~~THE OPEN TASK~~ (2026-08-25 pm; the open task
  moved to `m4-width4-r4kp.md`, which supersedes this file's projection pricing).** The round gap is
  measured and named: q4_0 projections run at 51-53% of peak (1.65-2.0x bytes floor),
  112 of 142.5 serialized ms/round; everything else is second order. The kernel
  schedule plane is measured and CLOSED at +/-3% (branches `m4-width4-r2k2`,
  `m4-width4-latency`: K-split, unroll, tg packing; nc4 re-refuted; even nc pays +140%
  for 2 -> 4 columns - ~~no known kernel runs width 4 near 1.2x floor~~ **r4kp v3 now
  does, ~1.2x floor, 2026-08-27**). Open, in order:
  ~~arithmetic/format probes~~ (all answered 2026-08-25: masked-nibble/sumy and
  addressing refuted, bf16 y closed - `width4-sumy-fold-refuted.md`,
  `width4-addressing-refuted.md`, `width4-y-operand-width.md`; the kernel axis is
  closed), the drafter's 5.3 ms
  full-vocab head, operating points that avoid width 4 (MTP d1), and ~~the deferred
  head-to-head~~ (DONE 2026-08-25, `head-to-head-aug25.md`: their pinned 95.00
  validates at 95.9 ms same-session, best-vs-best 1.323x; ~~still open there is the
  per-kernel decode of their block-4 capture~~ DONE 2026-08-27,
  **`omlx-verify-m4-decode.md`**: verify_m4 decoded per-instruction WITHOUT their
  engine - 283 us/call on both FFN shapes at 90/10 issue/stall, 1.1-1.3x our best
  width-4 kernels, from K-split latency hiding plus a -19% dynamic stream; kernel
  parity needs both levers at once, which is why every single-axis probe fell short).
- **`m4-width4-ilp.md` - ~~THE OPEN TASK~~ (2026-08-25, stubs now answered in place).** The width-4 morphology answer is in
  and landed on `prod`: single-simdgroup 2x4 SoA **vector-dot R2**, +7.52% pp4 whole-graph,
  +4.75% e2e, whitelist-routed to the six projection row counts. MLX's own 4x4 tile and its
  scalar inner schedule both lose to it on M4 Pro. Remaining width-4 gap
  **~1.42x at round level** (~135 ms/round est. vs their pinned 95.00; an earlier ~1.15x
  figure compared a bare pass to their full cycle and is struck in the file). Open stubs at
  the end of the file: the un-run 2-row x K-split cell, decomposing the ~40 ms round gap,
  whitelist generalization.
- **`width4-verify.md` - ~~THE OPEN TASK~~ answered 2026-08-25; open work moved to
  `m4-width4-ilp.md`.** The whole cross-framework gap is one width. Matched
  by width we are level at 5 (1.06x) and behind only at 4 (1.48x), which is where their
  controller sits for 82% of cycles and where our routing is weakest. Contains the first
  kernel-level measurement of their `verify_m4` against our `mul_mv_ext` (they widen 1 -> 4
  at half our marginal cost), what their kernel does, why ours is slow (register tile, not
  weight traffic), the experiment order, and an honest ceiling. **Retires
  `mv-bandwidth-probe.md`'s "at n=4 we are already ahead"** - that benchmarked
  `mx.quantized_matmul`, which MLX bypasses at M=4.
  **Runs 1 and 2 are in (2026-08-22), and they refute the file's own core hypothesis.**
  Run 1: `nr0` 2 -> 4 costs +9.8% at width 4 on ffn_down; it needed no code, since
  `GGML_MV_EXT_NR0` is already a runtime knob. The spill probe explained it - our `ext` tile
  spills 32 B at nr0=4/r1ptg=4, from 8 live device pointers. Run 2 (branch
  `metal-mv-ext-spill`, `GGML_MV_EXT_V2`) ported the V2 base-pointer rewrite and **took the
  spill to 0**, verified offline and 1154/1154 correct - **and width 4 still loses to the
  nr0=2 baseline** (363.9 vs 358.9 us). So **"it is the register tile" is refuted**: we built
  their 4x4 tile and it is slower than our 2x4. Look elsewhere for the width-4 shelf.
  Two side findings: the caffeination caveat is settled (caffeinated numbers reproduce the
  archived ones to within 4%), and cross-session drift is ~3% while within-session repeats
  agree to <1%, so always re-baseline in the same session.
  **Runs 3-6 are in. Read the file's Status block first - it lists what is now dead.**
  Run 3: `ext` is the right family at widths 3-4 (nc +43%, skinny +16%), and **`nxpsg=16` is
  the live lever**, confirmed by replay-measured register counts (identical at 73, so the
  win is dispatch geometry, not register pressure). Run 4: the width 3-4 path encodes **two**
  dispatches - the f16y convert plus the matmul - and only widths 3-4 take it under prod
  routing, but it is a **win, not a tax** (`GGML_MV_EXT_F16Y=0` costs +17.3% at width 4).
  **Run 5 is RETRACTED** - the f16y gate for q4_0 is 16.78M elements, not the 8M that run
  assumed (`(is_t4 ? 16 : 8)*1024*1024`, and q4_0 is t4), so the "band where f16y does
  nothing" was just the gate working correctly, and `attn_q` at 15.7M sits *below* it and
  never had f16y at all. Caught by the replay counters. The gate is NOT known-bad. Run 6: extending `nxpsg=16` to widths
  3-4 (branch `metal-mv-ext-nxpsg-w34`, `GGML_MV_EXT_NXPSG16_MAX`) is worth **-1.5% to
  -1.7%** on a pass, a third of what the per-shape tables implied. **Two cautions from run
  6**: `ne00 % 256 == 0` is a *correctness* guard (forcing `nxpsg=16` past it gives NaN), and
  the **e2e arm of that run is invalid - its n6 control failed at -6.1%** on a byte-identical
  workload, so quote no e2e number from 2026-08-23. **None of this moves the prod pick**,
  which sits at n6 / width 7 / skinny where widths 3-4 never occur.
  **Run 7 (2026-08-23) closes the family question**: plain `mul_mv` at widths 3-4, reached with
  `GGML_MV_EXT_MAX=2` and no code (`perf/run-width34-plainmv.sh`), costs **+6.7% to +28.8%**
  per shape at width 4 and **+3.6% to +14.4%** at width 3, and **+18.3% / +3.9% ms/pass** on
  llama-bench, with widths 1/2/5-8 flat as controls. All four families - nc, skinny, plain mv,
  ext - are now measured at these widths and `ext` wins. One exception is worth reading: plain
  mv *ties* `ext` on `ffn_down` at width 3 (-1.9%) while moving ~150 GB/s against 247 GB/s at
  width 1, so **even the per-column kernel is not bandwidth-limited there** - the same
  occupancy reading run 3 reached from dispatch geometry, from a kernel of different shape.
  Ten captures spanning the cliff are archived at `~/play/kvquant-experiments/traces/aug23/`,
  **all ten now replayed**, with counters under `traces/aug23/replays/`. Those confirm the
  nxpsg reading at width 3 as well as 4 (registers identical, instruction count slightly
  *higher* at nxpsg=16, so the win is grid geometry) and measure f16y halving device loads
  16 -> 8.
- **`weight-quant-kld.md` - ~~OPEN~~ CLOSED as a decision 2026-08-28 (owner: q6_K head
  deprioritized, "quality benchmarks were kind of meh"; the quality path when taken is
  Unsloth UD, gated on machine understanding - see the pick's quality blockquote). The
  file stands as the price list.**
  What the Q4_0 gate costs, measured against q8_0 logits: +2.5% PPL, mean KLD 0.054, and
  **90.75% same top token**. The tail is heavy (99% KLD 0.454, 99.9% 4.386, max 24.1) and PPL
  is blind to it, which retires `mtp-kv-results.md`'s "premium tensors bought nothing
  measurable". Next step is a **q6_K output head** requantized from the q8_0 intermediate we
  already have, re-measured against the kept reference logits (~12 min): our `output.weight`
  is Q4_0 at 715 MB. **Three builds measured from one source**: the q6_K head buys +1.23 pp of
  top-token agreement for exactly its 2.23% of bytes, a Q4_K body buys +1.45 pp more for 9.7%
  and the whole fast path. **Adopt the head, skip the body.**
  Two findings that outlive the decision. **PPL is actively misleading here, demonstrated:**
  Q4_K_M scores 0.98969, a *better* perplexity than the q8_0 it was quantized from, while
  disagreeing with it on 6.6% of tokens - so any quant conclusion in `perf/` resting on PPL
  rests on a statistic that can move the wrong way. And **cross-model speculative t/s is
  confounded** - acceptance is a property of the generated text, and the two head builds simply
  swapped acceptance between n_predict 300 and 600 (46.9/40.3 then 41.3/47.1), flipping the
  t/s delta from -15.5% to +3.2%. Use batch-1 for any cross-model speed claim.
  **Agreement on each model's OWN greedy output (2026-08-24, `run-agreement.sh`)**: q8_0
  accepts **94.85%** of uniform-Q4_0's tokens and **95.08%** of the q6K head's - a difference
  that is **not significant (0.4 sigma)** even though wikitext showed +1.23 pp at ~5 sigma.
  So **top-token agreement saturates on self-generated text** and KLD is the statistic there
  (mean -47%, 99% -59%); on wikitext it was the reverse. No statistic is safe on every corpus.
  Headline: both builds stay identical to q8_0 for a **median of ~13 tokens** before
  diverging, and the head upgrade does not change that. Divergence is not degradation -
  nothing here says which path is better.
  **UD-Q4_K_M re-fetched and measured 2026-08-24, and it overturns the "skip the body" call.**
  Same top token **96.562%** on wikitext and **97.393%** on its own trajectory (5.2 sigma over
  uniform-Q4_0), mean KLD 7x better, **maximum KLD over 6100 own-trajectory positions 0.625
  against 7.95** - it never catastrophically disagrees. Median tokens to divergence doubles,
  13.1 -> 26.2. Costs **+7.3% streamed bytes**, less than the clean Q4_K_M that bought a third
  as much. **A well-chosen 4-bit body is worth ~+4.6 pp - the largest quality lever measured
  here.** But it has **ZERO Q4_0 tensors**, so skinny and repack cover **0.0%** of it and n6
  drops 22.0 -> 13.3 t/s. **That -39% is the cost of the Q4_0 gate, not of UD** - do not quote
  it as UD's price. Queued: a hybrid holding the FFN and `attn_qkv` at Q4_0 (~80% of bytes,
  fast path intact) with precision only on `attn_k/v`, `attn_output`, `ssm_out` and the ssm
  vectors (1.54 of 15.74 GB).
  ~~`ffn-utilization.md`'s worry is resolved in Q4_0's favour: a register-tile kernel targeting
  Q4_0 does not bake in a lobotomy~~ **REOPENED by the UD result: the format the kernel targets
  is now worth ~4.6 pp of top-token agreement, not the ~1.45 pp the clean Q4_K_M suggested.**
  **HYBRID A RUN 2026-08-24, and it splits the question in two.** Q4_0 on the FFN and
  `attn_qkv`/`attn_gate`/`attn_q`, precision only on `ssm_out`/`attn_output`/`attn_k`/`attn_v`
  and the head: **82.8% fast-path coverage, -3.2% batch-1, -5.4% n6.** Wikitext agreement
  92.673%, so it captures only **a third** of UD's gain - **+3.89 of UD's +5.82 pp is in the
  FFN**, i.e. exactly the 83% of bytes the fast path needs. *You cannot have UD's bulk
  agreement and the Q4_0 fast path.* **But the other axis is cheap and this is the keeper:
  hybrid A's worst own-trajectory KLD is 0.638 against uniform-Q4_0's 7.95 and UD's 0.625** -
  the catastrophic-disagreement mode is owned by those few small tensors, not the FFN, and is
  bought for ~3% of speed. The q6_K head alone does NOT fix it (max stays 7.92). **Judge the
  small-tensor upgrades on maximum/99.9% KLD, not on `Same top p`, which saturates (hybrid A is
  0.18 sigma over uniform Q4_0 on own-trajectory top-token).** Kernel consequence: the target
  is not eight formats, it is **the FFN fast on one good 4-bit format** - three tensor shapes -
  which alone unlocks ~3.9 pp. Candidate build **deleted to reclaim disk**; the recipe in
  `weight-quant-kld.md` rebuilds it from `conv-q8_0` in ~7 min. **Not adopted - owner's call.** - the body format is worth ~1.45 pp, not the bulk of the
  gap. Harness: `perf/run-quant-kld.sh` (M/MD overridable, ARMS filter added to
  `run-prod-pick.sh` the same day).
- **`ffn-utilization.md` - OPEN, and on today's evidence the largest lever on the board.
  Runs 1-2 are in (2026-08-23) and they correct the file's own diagnosis - read its Status
  block first.** The width-7 pass really does cost ~2x and the FFN really is ~half the round
  (73.1 of 120.5 ms of MUL_MAT), but ~~achieved bandwidth is a utilization number~~ **it is
  not a memory-utilization failure**. `kernel_mul_mm_skinny` computes a **fixed 8-column tile
  at every width 1..8** - the grid is `(ne11+7)/8` and neither the K loop nor the MACs read
  `ne11` - so it is flat in width (362-371 us across widths 2-8) and its arithmetic is not
  negligible the way a batch-1 mv's is. Against a **measured 6.96 TFLOPS** arithmetic roof
  (M4 has no matrix hardware - **already on record**, `width4-skinny-ab.md` /
  `m4-verify-kernel-proposal.md`, with the counter-catalogue proof in `width4-limiter.md`;
  this file prices it, it does not establish it), every projection sits at **~50% of the
  memory roof and ~50% of the arithmetic roof simultaneously**, and every one lands at
  **85-118% of `stream + arith` done back to back**. The lever is **overlap, not traffic**,
  and it tracks
  threadgroup count (1.6 TG/core -> 5.8x above roofline; 388 TG/core -> 1.6x). Ceiling
  restated: **54 ms of MUL_MAT per round at `max(stream, arith)`**, not the 15 ms the file
  opened with. ~~Next step is `NR0`/`nsg` as function constants on the skinny kernel plus a
  sweep.~~ **Done and refuted the same day - see `skinny-nr0-refuted.md`.** **Run 1 also closes `occupancy-next.md`'s open "measure MMA utilization at
  `ne11` = 4, 5, 7, 8" item**, behaviourally, since gen 16 has no MXU counter - the
  tile-waste account is confirmed and the fix is a narrow-tile kernel, not a tuning flag.
  It corrects one thing there: width 7 is not where the 8-wide tile is "nearly full", it
  costs exactly what width 2 costs. **Read the file's "What was already known" section
  first** - it was opened without reconciling against three notes that had already reached
  most of the way, which is the mistake it now documents. Compatible with `verify-slope-close.md`, which refuted overhead *beside* the
  matmuls; this is about the matmuls themselves. **Note before starting: at width 7 the FFN
  runs on `kernel_mul_mm_skinny`, so every kernel result from the width-3/4 investigation -
  the K-split included - is about a kernel the prod pick never executes.** Tools:
  `perf/skinny-width-util.py` (utilization vs width, per kernel),
  `perf/skinny-roofline.py` (both roofs, `--sweep-m`, `--roof-tflops`).
- **`ext-at-width7-refuted.md` - CLOSED, refuted, and it redirects the kernel plan.** The
  "register-tile kernel" that `ffn-utilization.md` experiment 3 called for **already exists -
  it is `mul_mv_ext`** - and it had never been measured at the prod width, because
  `GGML_MV_EXT_R1MAX` defaults to 5 and disables the single-pass `r1_8` variant. Measured:
  **best-tuned ext at width 7 is 596 us against skinny's 367, a 1.63x loss**, with every knob
  swept (`nr0` 4->2 recovers 34%, the register cliff again, and nothing else helps). It is
  structural: the register tile's accumulators AND its `nr0*r1ptg*log2(nxpsg)` reduction both
  scale with verify width, while skinny's staging round trip is fixed and amortizes over 8
  columns. **Crossover is width 5** and is shape-dependent - ext wins on `ffn_down` there
  (410.2 vs 429.6), skinny wins on `ffn_gate+up` (360.8 vs 374.5). Scopes
  `width4-skinny-ab.md`'s "no-`simdgroup_matrix` is the correct choice on this hardware":
  **correct at width 4, MLX's operating point, and it does not transfer to width 7.** Next
  and untested: `mul_mm_skinny` pins rows-per-simdgroup at `32/TPR` with the loader's
  threads-per-row TPR=2, so **`NR0` could never change total simdgroups** - which is why the
  NR0 sweep found nothing. Changing TPR to 4 doubles simdgroups per threadgroup at fixed
  `NR0`. That is the overlap lever.
- **`repack-inplace.md` - OPEN, and it is about memory rather than kernels.** `GGML_MV_REPACK`
  is the largest single lever on record (+9.3% e2e, +14% re-measured 2026-08-24) and was parked
  because it kept a second copy of every q4_0 weight. It does not have to: **the deinterleaved
  row is exactly the size of the interleaved row** whenever `nblk % 8 == 0`, which holds for
  every q4_0 tensor in both models, so `GGML_MV_REPACK=1` now converts **in place**, once, from
  a pass encoded at the head of the first command buffer of the graph. **+10.6% for +0.6 GiB**
  against the side buffer's +15.3% for +14.5 GiB, byte-identical output, 1154/1154. What it
  cost was coverage: `mul_mm` (prefill) and `mul_mv_nc` (width 2) had no `_di` kernel and now
  do; `mul_mv_ext`'s f32-activation path still does not, and is avoided by converting only
  weights of >= 16 M elements. **Needs `--load-mode none`** - mmap-ed weights cannot be
  written. **Open: the side buffer is still ~3.4% faster on the same memory path** (25.47 vs
  24.64), most likely private vs CPU-coherent storage. Branch `metal-repack-inplace`,
  unmerged; `GGML_MV_REPACK=2` is a test hook that finally makes the `_di` kernels reachable
  from `test-backend-ops` (trap 3 below), and `=3` is the old side buffer, kept for A/B.
  **Direction set 2026-08-28 (owner): do the permutation OFFLINE - write the deinterleaved
  GGUF to disk once and mmap it.** Kills the `--load-mode none` blocker and all residency
  cost; the 3.4% question and the _di-coverage gates remain. See the file's closing section.
- **`skinny-tpr-bsplit.md` - CLOSED. The last tuning axis on the skinny kernel is refuted,
  and the win is beside it.** `ext-at-width7-refuted.md` left one untested lever: the A-tile
  loader's threads-per-row (`GGML_MM_SKINNY_TPR`, branch `metal-mm-skinny-tpr`, unmerged),
  which is what sets **rows per simdgroup = 32/TPR** - the resource `NR0` structurally could
  not reach. Swept both ways at 1154/1154 correct: **8 rows/SG costs +7.7% on `ffn_gate+up`,
  32 rows costs +9.9%, and the shipped 16 is the optimum.** Reasons differ by direction -
  fewer rows means fewer MACs to amortize the shared B load over (loads/MAC 1.5 -> 2.0), more
  rows means a 4x `half4x4` prefetch in one simdgroup. **The incidental find is the useful
  half**: the B-tile load was pinned at 32 threads whatever the threadgroup size, and
  spreading it (`GGML_MM_SKINNY_BSPLIT`) is **-1.4% to -2.6% per call on all seven
  projections and +1.0 to +1.6% e2e**, byte-identical output, `_di` included. See the
  prod-pick section above - it is a candidate, not adopted. ~~**Next on this kernel: the B tile
  is still loaded inside the barrier window while A is prefetched a slice ahead; hoisting it
  out has never been tried.**~~ **CORRECTED 2026-08-24: refuted, see
  `skinny-bprefetch-refuted.md` below.** Two side notes: the offline spill probe cannot translate the
  `mul_mm_skinny` family at all (pre-existing, prod's source fails the same way, while
  `mul_mv` still reproduces its calibration exactly), and `perf/agx-spill-probe.py` gained
  `--cvb` for bool function constants.
- **`w4-ffn-scratch.md` - the kernel question is CLOSED, and it closes with `mul_mv_ext` at the
  limit rather than short of it.** Ten kernels on branch `metal-ffn-w4-scratch` (`GGML_W4=<n>`,
  `FC_MUL_MV + 10..11`, unmerged, all `test-backend-ops` clean) against `ffn_gate/up` 17408x5120
  at `ne11=4`. The stream ceiling is ~200 us and **nothing gets near it: best from-scratch 392,
  ext 314, skinny 349**. The result is why. One kernel measures **203.5 / 210.8 / 501.5 us at
  widths 1 / 2 / 4** - the stream is at the roof and the second column is free - and the
  threadgroup-staged design that was supposed to fix width 4 was built and **does not pay
  (395.8 against the unstaged split's 392.6)**. With the weight stream staged, shared and
  provably fetched once, adding columns 3 and 4 costs **160.1 us for 178 M MACs = 1.11 T MAC/s**,
  which is the plain-FMA arithmetic rate on this machine. **Width 4 is arithmetic-bound, not
  bandwidth-bound**: four columns want 320 us of plain-FMA arithmetic against a 200 us stream,
  and every non-MMA kernel measured lands at 0.71-1.13 T MAC/s while `simdgroup_half8x8` does
  2.04 and pays for it by computing an 8-wide tile. That also **corrects this file's earlier
  reading** that the column split was bounded by a doubled weight stream - it was not, the two
  numbers matching 100 MB at the DRAM roof was a coincidence. Side results: the weight stream
  must be lane-contiguous (per-lane rows make activations uniform, cut their traffic 32x, and are
  **14x slower**), and the activation working set is worth ~14%. Tool: `perf/w4-routes.py`.
  **Open, and now an instruction question: what does a minimum-overhead plain-FMA inner loop
  actually reach?** v3 issues about three instructions of overhead per FMA; at 2 T MAC/s four
  columns would fit under the stream, at 1.2 ext is the end of the road. `_di` is the untried
  input to that.
- **`skinny-bprefetch-refuted.md` - CLOSED, refuted, and the incidental find pays again.**
  The B hoist `skinny-tpr-bsplit.md` named as the next lever is **-0.70% e2e**
  (`GGML_MM_SKINNY_BPF`, `FC_MUL_MM + 10`, branch `metal-mm-skinny-bprefetch`, unmerged).
  A `threadgroup` barrier does not order device reads, so the compiler could already hoist
  those loads and the hand-written prefetch only adds 16 live halfs across the MAC block.
  **Loading B with 4 `float4`s instead of 16 scalars and leaving it inside the window is
  +0.58% e2e** (mode 3), byte-identical, 3/3 backends correct. **Open: whether that survives
  on top of `GGML_MM_SKINNY_BSPLIT`**, which thins the same stage from the other end - the two
  have never been in one tree. Also measured on the way: `weighted-round.py` reports its
  **second arm 0.3% cheaper when both arms are identical**, which is the size of both effects
  here, so it ranked them and sized neither.
- **`skinny-nr0-refuted.md` - CLOSED, refuted, and it decides the next move.** `NR0` is now a
  function constant on both `mul_mm_skinny` variants (`GGML_MM_SKINNY_NR0`, branch
  `metal-mm-skinny-nr0`, unmerged, 1154/1154 correct at 16/32/64/128). **NR0=32 was already
  the optimum.** Doubling `ffn_down`'s threadgroups is flat (431.9 vs 434.3) and doubling
  `ffn_gate/up`'s is 4% worse, so **dispatch geometry is not the lever** and
  `ffn-utilization.md` run 2b's threadgroup correlation is confounded, not causal - **total
  simdgroup count is invariant under `NR0`**, the loader pins rows per simdgroup at 16. The
  same sweep kills the other candidate: **activation re-read is 89.1 MB against 50.1 MB of
  weights** (ratio 1.78, structural on every shape), and doubling it to 178.3 MB moves
  `ffn_down` -1.3% while the config with the *fewest* re-reads is the *slowest*. With tuning
  and traffic both excluded, what is left is the design - the
  `dequant -> threadgroup -> simdgroup_load` round trip and two barriers per K slice, paid to
  feed a primitive that lowers to ordinary FMAs on hardware with no matrix unit. **The next
  step is the register-tile kernel at width 4**, which is `occupancy-next.md`'s narrow-tile
  item and `width4-skinny-ab.md`'s conclusion reached from the other side.
- **`ksplit-width34.md` - OPEN, and the best result of 2026-08-23.** Splits K across
  simdgroups (`GGML_MV_EXT_KP`, new `_ks` kernel on branch `metal-mv-ext-ksplit`, unmerged),
  which is the one structural feature of their `verify_m4` we had never tried. **-5.4% /
  -4.3% ms-per-pass at widths 3/4 and -4.2% on the width-4 round (146.2 -> 140.0 ms), n6
  control flat, byte-identical output, 1154/1154 correct, zero spill.** Three things it
  settles: cost at these widths is a function of **total K lanes** (`nxpsg*kp`) and not of
  which axis supplies them; the lever **saturates at 32-64 lanes and regresses at 128**; and
  at **width 4 the cross-simdgroup route beats the lane route** at equal lanes, because the
  lane reduction costs `nr0*r1ptg` x `log2(nxpsg)` shuffles and so scales with the verify
  width. It also retires run 6's "`nxpsg=16` is the one live tuning lever" - **`nxpsg=32` was
  never tried and is worth -16% at width 3** on ffn_down, and the objection to flipping it
  turned out to be **a benchmark shape the model does not have** (see below); on the real
  projections nothing behaves like it, so a near-blanket flip is now the open question. Does not move the
  prod pick (width 7 routes to skinny).
- `slope-sweep.md` - the small-batch slope, the ne11=9 skinny cliff, and both depth
  sweeps. Supersedes the "MTP d1 is optimal, don't re-run" note: the optimum is now d6.
  Run it with `run-slope-sweep.sh`.
- `round-decomp-fused.md` - where a round goes, and the live lever board. Read the
  CORRECTION sections; the tables above them contain the profiler-inflated CPU numbers.
- `prod-baseline.md` - cumulative prod vs master on llama-bench. Its e2e section is a
  **partial-env** run (MV_NC + SKINNY only), which is why it reads ~22 not ~25.
- `head-to-head-aug22.md` - both sides re-measured 2026-08-22: 25.004 vs 29.613 = 1.184x,
  and the whole gap is a 23.3 ms cycle-cost cut. Run it with `run-head-to-head.sh`.
- `acceptance-metric-conversion.md` - drafter quality vs oMLX, denominators reconciled.
  Drafter quality is not the gap; cycle cost is. **Carries a correction banner: every
  row-to-row comparison in it is off by one column, and its derived block-4 row (91.9 ms,
  33.17 t/s) is superseded by the pinned 95.00 ms / 32.556 t/s.**
- **`mlx-cycle-capture.md` - answered; its open stubs now live in `width4-verify.md`.** Two of its
  three hypotheses are **confirmed without a capture**: (1) their block *b* verifies *b*
  columns, not *b+1*, so every cross-framework depth comparison on record is off by one
  (their block-4 cycle is a **4**-wide verify - full stack, full-vocab lm_head, nothing
  skipped); (2) their drafter is **overlapped** - the next cycle's draft is launched with
  `async_launch=True` at `spec_epoch.py:2490`, and that prefetch is gated `if not
  profile_cycles`, so **their own profiler switches the overlap off**. Ours is 16.4 ms
  serialized. Pipelining our drafter under the verify is now the best-supported lever on the
  board and needs no kernel change. Still open: re-derive the 1.81x/1.74x slopes at a stated
  matched width, and measure our depth 3. **The capture was then taken and read**: their
  block-4 verify runs almost entirely on `custom_kernel_verify_m4_ksplit_np_kp{2,4}_gs64_bf16`
  - a **bespoke M=4 kernel**, not `qmv_fast` and not `qmm_t` (`qmm` appears 3 times in 95 MB
  of trace) - plus **vector** SDPA. ~545 pipeline refs/cycle vs our 496 MUL_MAT per pass, so
  they do run a full pass. Their operating point (width 4) sits exactly in our worst-covered
  routing region (widths 3-4 fall through to `ext`; the N=3 step alone is +27.7 ms).
  Tooling: `capture-mlx-cycle.py` (capture, no sudo) and **`gputrace-dump.py`** - dumps a
  `.gputrace` to text **headlessly via Xcode's private frameworks, no GUI needed**.
- **`drafter-pipelining.md` (on branch `drafter-pipelining`, not prod) - open, but DEMOTED
  to the secondary lever.** Two corrections
  landed the same day it was written. **Step 1 is dead**: measured at +0.38% (`inject+sync`
  0.517 -> 0.117 ms), because it aimed at `process()` where only 0.52 ms lives - the 16.5 ms
  is the lattice sync in `draft()`, which cannot be dropped. **And "their drafter overlaps the
  verify" was overstated**: their prefetch runs *after* acceptance and is consumed by the next
  verify, so their draft->verify chain is serial on GPU too; the async launch hides host work.
  Using their block-1 cycle as a no-draft baseline, their draft + 3 extra verify columns costs
  **22.6 ms against our 55.0** - so even a free drafter would not explain the gap. **The gap is
  the width-2..4 verify kernels.** Also note both `llama_context`s share one `MTLCommandQueue`
  (`ggml-metal-context.m:227-228`), which is load-bearing for correctness, not just perf.
- `block4-shelf-probe.md` - both sides at fixed depth. The shelf is real (95.00 ms/cycle
  measured), their adaptive default is 9.7% off their own best, and best-vs-best is 1.302x.
- `verify-slope-close.md` - the verify slope is dense-matmul width scaling, not overhead:
  matmul alone fills the entire 1.5x budget, so there is no ~20 ms to remove. Also the
  first measured read of oMLX's own cost curve, and the one run that decides what is left.

Wins, each with its mechanism:

- `flash-attn-mm-split.md` - FA mm KV split, -60% FA. Also documents a latent NWG<32 bug
  in `kernel_flash_attn_ext_vec_reduce`.
- `gdn-writeback-fusion.md` - GDN snapshot writeback fusion, +6.2%.
- `drafter-quant-routing.md` - drafter was Q4_K_M and missed every Q4_0 fast path, +3.8%.
- `kernel-census.md` - **OPEN 2026-09-06, the standing instrument (2026-09-18: `PHASE=decode|prefill` selects a phase - a long prompt fills the top-N with prefill rows; ~~the replay/per-instruction half is DOWN under macOS 27, see `w8-decomp-sep18.md`~~ 2026-10-24: replay + machine-IR join LIVE, 68/68 traced rows joined in the full census `census-1024-*`, harness `run-census-full.sh`; top reading = the two 5120x48 GDN projections at 54x floor, ~5% of the SERIALIZED decode GPU time per round on both lines - MEASURED 2026-10-25 not on the wall: deletion returns 0.5-1.3 ms on q4, 0 on ud (`gdn-proj-shadow.md`, branch `exp/gdn-proj-shadow`); a small-op census row is a wall claim only after its `GGML_MM_SKIP_NE01=<rows>` skip arm): `perf/kernel-census.sh <profiled log>` times, captures and decodes every top kernel of a profiled run, normalizes by unit of work (instructions and loads per GFLOP for MMA kernels, x byte floor for streaming ones) and ranks against the class best, with a diff against the last snapshot. Run it after every kernel change and before opening any kernel by hand - the 2026-09-05 wins (n64 tiles, transposed-Q FA, f16 activations) were all found by exactly that comparison, done by hand on whichever kernel happened to be open.**
- `ud-model.md` - **OPEN 2026-09-04, owner's decision: run the unsloth UD-Q4_K_M file AS-IS.** Free knobs: depth 3/2 +11% over the depth-4 pick, MM_MIN inert; decomposition: width-4 target matmuls are 81% of the round at 2.0-2.4x byte floor; generic skinny tile REFUTED for every format (dequant form, not registers or bytes); acch instances for UD's formats -6.9% prefill, KLD-priced in the file. UD is its own sha lineage - never compare with the Q4_0 pick's shas or t/s. **Step 6 BUILT 2026-09-05 (owner opened it), branch `ud-soa-iq4xs`, UNMERGED:** iq4_xs/q4_K/q5_K SoA side-buffer layouts + 4x4 scalar kernels at widths 3/4/5 (`GGML_MV_SOA_IQ4XS=5 GGML_MV_SOA_KQ=2`), every kernel ~1.3x byte floor, **UD depth 3 @600 17.8 -> 24.0 t/s (+34.5%), sha-identical**; depth 3 stays; adoption, offline GGUF storage (~12 GiB side buffers today) and the remaining formats are the file's open list. **Step 7 (same evening): round decomposition at the SoA point - 118 ms/round real (was 160), pp4/pp1 pass ratio 1.18x (was 1.65x, Q4_0's ~1.2x), the three SoA formats 1.41-1.48x floor in-graph (were 2.2-2.4x), every other bucket unchanged; GPU trace of all eight width-4 kernels: SoA kernels 66-81 regs / zero spill / 86-96% issue vs ext 96 regs + spill, iq4_xs's constant-table lookup = 32 device loads per pack-iteration (its 13.5% stall), q4_K v2 at 95.7% issue is the fleet high, q5_K's high-bit plane +27% instructions; kernel headroom to q4_0's economy ~5% per format.** **Step 8 (same evening, owner: "if you can move prefill"): f32 64-column mul_mm tiles for q4_0/q4_K/q5_K/q6_K/q3_K/iq4_xs (`kernel_mul_mm_n64_*_f32`, routed by the pick's `GGML_MM_N64=1` for non-acch types; `GGML_MM_N64_KMAX=20000` lifts the K guard) - the n=512 traces showed the K-quant prefill deficit is dequant instruction count paid once per 32 columns; the wider tile halves it: per call q5_K -11%, q3_K -10%, q6_K -7%, q4_K -5%, iq4_xs -3%; **UD prefill 73.5 -> 70.0 s (-4.8%), byte-identical, decode untouched**; adoption = owner.** **Step 9 (same night, owner: "take a look at FA"): the transposed-Q QK form `GGML_FA_QT=1` (S^T = K Q^T: K tiles load untransposed, Q staged transposed, score tile stored transposed) - the per-tier trace showed the prefill FA kernel at 8.6 instructions per MMA with a 40-instruction address block per 8 transposed K loads; -8.4% prefill FA kernel, -7% decode FA (nwg=8), 2188/2188 f16 cases, byte-identical e2e (prefill -0.5%, decode +0.8% at 8K; grows with context). Recommend on both lines.** **Step 10 (same night): f16 activations into the prefill mul_mm - `GGML_MM_F16B=1` casts src1 once with a contiguous vectorized kernel and runs the `_f16` tiles (byte-identical by construction; the generic `kernel_cpy` cast LOST 5% first - index-math bound): per call -2.8..-3.9% incl. the cast, e2e UD prefill 69.7 -> 67.7 s (-2.9%). Tonight's prefill stack on UD: 73.5 -> 67.7 s (-7.9%), byte-identical. The pre-batch-1 "CPU gap" of prefill-decomp.md is CLOSED (it is the 4th ubatch's GPU time); GDN prefill = latency-bound scan (2.1 s, chunked kernel = next big item).** **Step 11 (2026-09-06, the kernel census's first lever): `GGML_FA_GQA_F16=1` routes the existing gqah=6 GQA-reuse FA tile (Turbo4-only until now) for f16 KV at decode widths 3-6: -43% per FA call at width 4, decode +2.8% e2e, byte-identical.** **Step 13 (2026-09-06, owner: "let's do the offline repack"), branch `ud-soa-gguf`: the offline SoA GGUF - three storage types `IQ4_XS_SOA`/`Q4_K_SOA`/`Q5_K_SOA` (the half-planar side-buffer row + the original block header appended, 152/176/208 B per superblock), written by `llama-gguf-repack` (all four SoA types now, `--verify` round-trips every row, `--reverse` restores the plain file); the step-6 width-3/4/5 kernels read the model buffer unchanged, new ext-SoA readers (exact header dequant) cover widths 2/6-8, the mul_mm `soa` branch is tag-dispatched over all four stored types (n64 tiles included), an NC=1 instantiation serves width 1. **UD depth 3 @600: 24.75 -> 24.62 t/s (-0.5%, in the spread), prefill -1.3%, resident memory -10.9 GiB (35.0 -> 23.9 GiB over idle), canonical sha `5e76afaba36c` on every arm; b1 anchor 12.66 -> 12.31 (-2.8%, same sha) = the q4_K width-1 reader (+15-18%/call; iq4_xs and q5_K readers beat upstream), port of the upstream q4_K form is the open item.** File: `Qwen3.8-27B-UD-Q4_K_M-SOA-V1.gguf` (17.4 GiB); harness `run-ud-soa-gguf-ab.sh`; adoption = owner.** **Step 14 (same day, owner: "fix the narrow regressions ... adaptive spec"): the stored file's width map fixed - q4_K width 1 ported to upstream's in-place-mask form on the stored packs (`kernel_mul_mv_q4_K_soa_w1`, 0 spill, per call +15-18% -> -0.3..-8%), the q4_K tile dequant (ext widths 2/6-8 + the prefill tiles) to the same form (+5.5% -> -5..-9%, prefill tile -0.6%); b1 anchor 12.31 -> 12.63 = parity with plain, sha canonical; widths 1, 2, 6-8 now ahead of the plain file for all three formats, widths 3-5 are the pick's own kernels (+1-3%: iq4_xs row alignment, storage mode REFUTED). TRAP found: upstream's `dequantize_q4_K` divides d by 16 in HALF for the high-nibble tiles (rounds/flushes below ~2^-10); an exact form moved the prefill sha - the shipped tile reproduces the half quotient, the exact form is a KLD-priced option.** **Step 15 (same night, owner: "run the KLD"): the stored file under the pick env is IDENTICAL to the plain UD file on every KLD statistic (mean 0.013653, same-top 96.562%, = the Aug 23 record to the digit; `weight-quant-kld.md`) - after the plain-file arm on the same logits caught the first readers at +8% mean KLD: the shared tile reader divided q5_K's high-nibble scale by 16 in half like upstream's q4_K, where upstream q5_K divides in float; three sha checks had passed over it. Rule: price a storage type against its plain twin on one set of logits, never against a sha alone. The exact q4_K tile is a wash (mean -1%, tails +4%) - ADOPTED as the default anyway (owner: "I want the exact version"; `GGML_KQ_SOA_EXACT=0` = the upstream-identical tile); the UD stored lineage moves, see the step-15 mint. Plain file regenerated in 18 s (sha256 = the Hugging Face LFS hash) and deleted again.** **Step 16 (2026-09-06 night, owner: "check how turbo4 interacts with the UD model"): Turbo4 KV on the stored UD file - width 4 at 8K is a wash (24.57/24.80 vs 24.69/24.64), b1 -3.9%, prefill +4%; at a filled 96K Turbo4 is +25% prefill and +34% per round because the Sep 5-6 FA stack is f16-kernel-only (Turbo4's round is its Sep-2 record; f16's went 360 -> 135 ms); KLD vs q8_0: same-top 96.58 -> 95.83 (-0.75 pt), mean 0.0135 -> 0.0173. UD line stays f16; Turbo4 = memory pick only until its FA kernels get the stack (open stub). Harness `run-ud-turbo4-ab.sh`.** **Step 16 B (same night, owner: "use all of our tools to make it fast"), branch `turbo4-fa-stack` UNMERGED: the Turbo4 FA port - trace (the scratch branch = 3.2x the f16 kernel's dynamic instructions), half8x8 lane map, register-resident dequant form `GGML_FA_TR=3` (+ the 16-row prefill tile): per call -38..-45%, byte-identical on every recorded Turbo4 text; 96K round Q4_0 182 -> 132 ms (f16 119), UD 181 -> 151 (f16 135), prefill within 3% of f16 at 96K; 8K a wash. Adoption = owner. Refuted: half-numerics table (+1-4%), the 16-row tile at decode (+27%).** **Step 16 C (owner: "anything you can do about the per-tile dequant?"): the block norm folded out of the dequant into a per-key-tile scale of the score tile (`GGML_FA_TR=6`): another -11..-14% per decode call, 96K round UD 142 ms vs f16 135, Q4_0 127 vs 119, prefill within 2%; not byte-identical, KLD a wash (same-top 95.86 vs 95.83 on the same logits) - the owner's numerics call. What is left per tile is the format's byte and table loads.** **Step 16 D (2026-09-07, owner: "let's try it"): 8-byte loads per two tiles - fewer loads won (-6..-9% per call on the byte-identical form `GGML_FA_TR=9`, -1.5..-7% on the folded `=7`), the shuffle form lost 15-25%; both shas hold. 96K arms with the final forms: see the step.**
- `verify-round-profile.md` - the row-contiguous CPY fast path, +9.5%.

Refuted - do not reopen without new information:

- `draft-sink-window.md` - sink+window drafter context. Acceptance went down.
- `flash-attn-nq-refuted.md` - FA query batching. Correct, and does not pay; explains why
  parameterisation cannot work here.
- `small-ne01-routing.md` - 2.3x per-call, 0.0% e2e. The source of methodology rule 2.
- **`fa-prefill-200k.md` (branch `exp/fa-prefill-200k`, merged `1e7f2aa75`) - ADOPTED 2026-10-25 (two levers, BI class, both lines, manifest `034f420f3`, mint `prodpick-oct25-fa200k-{q4,ud}`), the long-context prefill lever, measured from the ud 200K slot
  save (restore + 4K appended tokens = prefill at kv 202-206K in 100 s instead of 53 min; `run-fa-prefill-200k.sh`):** FA is 71% of the
  200K prefill ubatch (550 ms per call x 16, 4.7 TFLOPS = 1.47x roof, flat in KV; 40.9 t/s at the 200K end); the pick's kernel above
  32K is the 16-row `qt16w`, not the 8-row the 8K census traced. Dequant tax 9% (f16 twin); the O scratch round trip was the cost:
  **`GGML_FA_Q16_OR=2` (the decode probe's O-resident `qtl4w16o`, `qtnw16o` on q4) -9..-11% per FA call at 8K/24K/98K isolated, 45/45,
  200K ubatch -4.8..-6.8% e2e byte-identical x3**; with it the Q16 gate drops (`GGML_FA_Q16_KVMIN=0`). 8K pick gate PASSED both lines
  (canonical shas hold, `faor-oct25-*`); q4's own class (`qtnw16o`) -4% at 8K / -7..-9% at 98K (its 16-row scratch tile above 32K was
  slower than the 8-row). **Lever 2 on top: the 32-row O-resident tile `GGML_FA_Q32=1` (+ `GGML_FA_Q32_KVMIN=0`; `qt32wo` / `qtn32o`,
  ms per row in the score slot's tail - the layout is the whole 32 KB; prescreen 48 B spill, cheap): per call -7% ud / -4% q4 at 98K,
  200K FA call 490.7 -> 464.3 ms, 200K ubatch -5.3% more = -10.2% vs the prod pick (98.6 -> 88.0 s), 8K prompt eval -1.8%; bitwise
  identical 47/47 per class (`GGML_TEST_SEED` dump, two prefill-shaped eval cases added), replay gate PASS both lines.** The first 8K
  gate pass "moved" a ud sha: a controller fork (the control arm forked on its own next) - `turbo4-n3-*` arms are controller arms,
  their gate is the replay gate, not the canonical pair. PROPOSED both lines: `GGML_FA_Q16_OR=2 GGML_FA_Q16_KVMIN=0 GGML_FA_Q32=1
  GGML_FA_Q32_KVMIN=0` - ADOPTED the same afternoon (owner: 'let's adopt what we have right now'). Also from that day: the 96K census pass undercounted (UNDERCOUNT flag in `kernel-census.py`).
- **`fa-decode-200k.md` (branch `exp/fa-decode-200k`, merged `b3e9df499`) - ADOPTED 2026-10-25 evening (one pragma, no manifest entry;
  owner: "I'll take it, but don't merge the probe"), the width-4 decode FA at 200K measured from the ud slot save:** the 24-row O-resident
  tile is 65 of the 184 ms serialized width-4 round at 200K (3920 us per call, 5.2 TFLOPS = 74% of the mul_mm roof, within 8% of the best
  prefill tile); the free knobs give nothing byte-identical; deletion probes (`GGML_METAL_PROBE` runtime macro hook, branch commit
  `6e53f9d07` only) price Q^T loads 7%, barriers 6%, softmax 3.5%, mask 2.4%, table 0.9%. The lever: the QK 64-dim chunk loop
  `#pragma clang loop unroll(full)` = -3.9% per call at 200K, -3.6% at 96K, -2.8% at 8K, bitwise 47/47 both classes, 200K decode
  19.18 -> 19.47 t/s (+1.5%, same sha), the 32-row prefill tile shares the loop (-0.9% of the 200K ubatch); 8K Turbo4 shas = records
  both lines. Two-chunk-per-iteration and token-row-mask forms REFUTED (spill 48 -> 144 B; at 96 registers the tile pays for every live
  value). Item 1 of the long-context inventory closes at ~-4% per call unless the tile shape changes.
- **`census-groups.md` (branch `exp/census-groups`, merged `9fd97533c`) - BUILT + CALIBRATED + MERGED 2026-10-25 evening (owner:
  "What is really going on with the shadowing? Can we do better in our predictions going from profiling to real perf?" -> "Merge"):
  the concurrency-group profile `GGML_METAL_PROFILE=2` (one timed CONCURRENT encoder per barrier-delimited group, members recorded;
  the M4 Pro timestamps at encoder boundaries only) and `perf/census-groups.py`'s per-op exposed-time bounds.** Mode 2 reproduces
  the anchor sha and round (+1.5-6% = ~1100 encoder splits per round); the group walls add up to the GPU round (hiding 1.18x q4 /
  1.15x ud = anchor vs mode 1). Calibration against the deletion probes: q4 5120x48 charged 7.0 -> [0.07, 1.9] (measured 0.5-1.3),
  ud 8.5 -> [0.03, 0.95] (~0), q4 k/v 2.5 -> [0.03, 1.45] (1.07), ud k/v 3.3 -> [0, 2.0] (~0: loose where small ops share a big
  neighbour's group - lo 0 = skip-arm candidate). The only decode group with real overlap is the GDN input block (S/W 1.6-1.7);
  prefill has none. `run-census-full.sh` runs both modes; open: the two columns inside `kernel-census.py`'s own table.
- **Byte floor + instructions per type per concurrency group (branch `exp/census-bytes-floor`, 2026-10-25/26, NOT merged - owner
  decides):** `census-groups.py` prints each group's byte floor F = members' bytes / 252 GB/s, F/W and GB/s, and with `--census <dir>`
  the executed instructions per us of wall by Xcode class plus the profiler issue-weighted rate; `agx-opcode-classes.py` solves the
  opcode -> class map over every census binary (280/403 pinned, 94% of executed). Read at width 8: no decode matmul group is at the byte
  floor (q4 0.51-0.79, ud 0.28-0.74); ~~the q4_0 SoA groups are at 85-95% of the issue port under Apple's weights~~ REFUTED the same
  night (`exp/issue-probes`, `perf/issue-probes.md`): half the instructions +2..+6%, no DRAM stream -10..-15%, half the resident
  threadgroups 2x - both width-8 tiles are latency-bound, the lever is latency hiding per core. In-graph (3 controls): -7.5%
  round with no DRAM weight stream, +27% with half the resident threadgroups, FA groups flat. Register ladder (`GGML_MM_REGPAD`,
  `perf/issue-probes.md` on `exp/issue-probes`): the w4 kernel reaches 0.88-0.95 of the floor at width 4 with NO surplus (11 regs =
  +6%), the skinny tile is smem-bound first and register-bound past ~90. Width-4 floor check held: ffn/head groups 0.84-0.95 of the
  byte floor, attention-side small matrices 0.68-0.74 (`census-groups.md`, last section). Also fixed there: the census read `*_soa` rows at 2 B/weight
  (every SoA row was flagged CACHE in the Oct 24 reports; real x_floor 1.3-2.7). `census-groups.md`, the two last sections.
- `kv-splitk.md` (branch `exp/kv-splitk` only, NOT merged; parked 2026-10-25 night, owner: "the knowledge was the prize") - the split-K
  q4_0 skinny tile for the q4 k/v + 48-row rows, the first kernel priced against the concurrency-group wall: per call -40..-64%,
  serialized round -6 ms, group walls -0.4..-0.7 ms/round (0.4-0.6%), nearly all from the 48-row projections; the k/v rows'
  exposure is contention with attn_q, not a chain tail; a numerics lineage. Route trap: rows under 16M take the `_di` side copy in
  the graph (the isolated perf case does not).
- `mv-nc-cliff-probe.md` - the NC>=3 cliff is a fixed ~112 us penalty; fixing it yields
  parity, not a win.
- `omlx-target-recheck.md` - why the old "17 -> 35" framing was wrong.

Superseded, kept for history - do not quote numbers from these:

- `results.md` - carries an inline SUPERSEDED banner.
- **`ud-remaining-quants.md` - the four remaining UD formats (IQ4_NL/Q3_K/Q6_K/IQ3_S) as stored SoA
  rows, 2026-09-08/09 (branch `exp/ud-remaining-quants`, MERGED to prod 2026-09-09; ADOPTED, owner: "pick
  it" - the UD line's file is now `Qwen3.8-27B-UD-Q4_K_M-SOA-V2.gguf`, `PICK_MODEL_UD` in `pick.sh`).** Lossless layouts,
  CPU pack/unpack, `gguf-repack --type`, n64/f16-B prefill readers all pass (5e-4 gate, not a sha/KLD
  gate). The first small-batch kernel (a generic array-form body) lost 2-19x at widths 2..8 - diagnosed
  offline (odd-width text balloon, 208-272 B spill at 6..8) and replaced the same evening by the kq-SoA
  form: **width 4 IQ4_NL +32..37%, Q3_K +22..24%, Q6_K +12..15%, IQ3_S +67% (native has no small-batch
  IQ3_S kernel)**, widths 3/5 alike; width 1 loses for three formats (Q3_K +24%), widths 2/6..8 lose for
  IQ4_NL/Q6_K on the generic ext SoA reader; width 1 then moved to the same body (f32 products), +2..+36%
  over the shared body, IQ3_S +12% / Q3_K +32% vs native. **Converted file (all four types, 35 tensors,
  +0.05 GiB) through the UD f16 pick, mirrored arms: depth 3 +3.3% at 600 (25.4 -> 26.2), +3.8% at 300
  (24.8 -> 25.7), b1 +0.6%, every arm's text byte-identical to the original (canonical shas), prefill flat;
  the per-op profile attributes the -4.1 ms/round as IQ3_S 2.2 / IQ4_NL 0.8 / Q3_K 0.7 / Q6_K 0.3, within
  0.25 ms of the isolated-timing prediction per format.** KLD 2026-09-09: prefill-path gate identical to V1
  to every digit (bf16 0.012537 / q8_0 0.013508); **decode-path KLD (`-b 4 -ub 4`, the first ever): pairwise
  vs a V1 decode base the new kernels cost 5e-6 mean KLD (1/240 of q8_0's distance from bf16, same-top
  99.935%); the pick's decode path sits 2.6e-5 from its prefill path; the fork's native decode kernels 4.5e-4
  from the pick's.** Widths 2 and 6..8 then moved onto the kq body (merged `c559b12dd`): every format at
  or ahead of native at every width 2..8 except Q6_K w2 (-4%); Q6_K w1 (-5%) PROFILED: issue-bound on both
  sides, the stored kernel executes 16% fewer instructions and loses on a fatter 8/12 B (address) mix; the
  wide-load probe (`exp/q6k-w1-form`, not routed) recovers half. Open: the 32K prefill pair
  (`ud-q3k-long-prefill.md`).
- **`q4-decode-kld.md` - the q4 line's half-product width-4/5 decode kernels PRICED 2026-09-17** (a q4 width-4
  decode base minted; f32-product arms from the regenerated plain twin: 5e-6 / 8e-6 / 1.3e-5 pairwise, +0.00009 vs
  bf16; the decode path is closer to the model than the acch prefill path). Also: the decode bases compress 15x and
  live on the offload volume as zstd archives fed through a FIFO; the overlap floor decomposed (95% the 16-nat
  window, 5% code rounding).
- **`spec-heated.md` - speculation at temperature > 0, FIRST LOOK 2026-09-07 (branch `spec-heated`,
  MERGED to prod the same evening, owner: "Kill the logits, merge the fix"; the active worktree is
  gone; owner's premise: "literally do anything, because so far we know nothing").**
  The DFlash2 sampled path is real rejection sampling (drafter top-16 dist heated at the request
  temperature, accept min(1, p/q), residual otherwise), live in the pick, never run before:
  **under the server's default chain (top_k 40 / top_p 0.95 / min_p 0.05) heated acceptance and
  t/s at 0.7 and 1.0 ARE the greedy numbers (corpus mean 69.3 / 71.7 vs 69.8%, 32.0 / 32.7 vs
  32.2 t/s); with the chain open at 1.0 the target's own entropy costs -11.6 points / -12.6%
  (prose -27 points)**; the sampler's CPU is free (b1 14.08 vs 14.05). Fixed the doubled
  per-position confidence on the sampled path (`LLAMA_SPEC_EV` read misaligned bins heated);
  the server logs `spec-accept route:` once per task. At heat cross-config shas are gone
  (rejection sampling keeps the distribution, not the path) and mean KLD is the only numerics
  gate. Harness `run-spec-heated.sh`. **KLD on greedy vs heated self-text, same evening: the
  weights' price does not move (mean 0.0316 vs 0.0309), heated drift ~4.8%/token vs q8_0 (new
  `Mean overlap (1-TV)` line in `llama-perplexity`, the heated analog of Same top p), Turbo4
  +0.16 pt, acch +0.34 pt; acch's cost is +12.5% at heat = the wikitext figure, +6.6% on greedy
  self-text: price NUM levers on wikitext or heated self-text, never greedy self-text.**
  `run-agreement-heated.sh`, `run-kld-heated.sh`.
- **`spec-verify-narrow.md` - section 11 (2026-09-18): the open "+4 ms target wait under a block-8 draft" ANSWERED - the depth-7 target config (n_rs_seq = draft max = 7 -> 8 conv-state carry copies) defeated the conv+carry+silu fusion's 6-source cap on EVERY round of the q4 pick, ~1.5 ms wait / ~1 ms round; fixed byte-identical on branch `exp/conv-carry-slots` (adoption = owner); the drafter's own block-8 cost (+2.7 ms over block 4) is what remains of the (7,3) tax. Variable speculation depth PRICED 2026-09-07 (branch `spec-verify-narrow`,
  unmerged, owner: "let's see what we can uncover").** 7-depth Turbo4 sweep over the 9-prompt
  corpus with per-round acceptance (`run-depth-corpus.sh`): the block depth does NOT change the
  prefix acceptance (matched-sha prompts within +/-2%), so draft-deep/verify-narrow is dead
  (`occupancy-next.md`'s "best idea" struck) and shortening the block is free; fixed depth 3 is
  optimal on every free-form prompt, depth 7 is +33/+37% on math/JSON; no workload-tracking
  rule (the existing `LLAMA_SPEC_ADAPTIVE` EMA, AIMD) reaches best-fixed in 300 tokens, but
  the **drafter's per-position confidence (`DFLASH_CONF_LOG=1`, softmax top-1 over the selector
  scores) chosen per round by expected value = +14% mean over the corpus at the honest
  deep-block cost (+34/+41% saturated, -1..+4% free-form), beating a workload-oracle fixed
  depth without knowing the workload**; per-round oracle +27%. Replay arithmetic on measured
  rounds (`depth-corpus-sim.py`, `depth-policy-sim.py`, `depth-conf-sim.py`); the build and its
  e2e A/B are the open item. Verbose-arm timing validated against a quiet arm (21/21 within 1.3%).
  **BUILT same day (owner: "build it"): `LLAMA_SPEC_EV=1`, three A/B rounds +10.3 / +12.8 / +14.4% mean
  over the corpus (r3 math/JSON +32/+43%, free-form -3..+4% = the block-8 drafter tax); and the
  width-8 hunt's first find, `GGML_MM_SKINNY_BSPLIT=2` (the unmerged Aug-24 B-stage split + float4
  ported to the SoA skinny body): -5% per width-8 round, byte-identical. Sections 7-8.**
- `benchprompt-framing.md` - **2026-09-17: the benchprompt's instruction line makes the code that follows unlikely text
  (chunk-1 PPL 985 vs 1.26 without it; the model knows whisper.cpp's command.cpp verbatim), the greedy raw
  completion has RESTARTED ONCE since the acch mint (Aug 28; without acch, no restart - a one-step bisection), a
  question framing loops, and the chat template (thinking off) gives clean summaries under both questions at
  62-68% acceptance.** Prompts stay out of agreement corpora; quality judgments use the chat template, never raw greedy.
- `head-to-head-cooled.md` - superseded by `head-to-head-aug22.md`; its llama.cpp
  number (20.39) and gap (1.45x) are dead, though its dflash side reproduced.
- `round-decomp-post-fa-split.md` - superseded by `round-decomp-fused.md`.
- `flash-attn-scoping.md` - its proposed fix was refuted; its model facts are still good.
- `baseline.md`, `mtp-kv-results.md`, `dflash-vs-mtp-uniform.md` - earlier configs.

Tooling, not an experiment:

- **`shaderprof-table.py` - per-instruction profile of any archived replay, headless.**
  For every kernel in a `.gpuprofiler_raw` bundle: each native instruction's offset,
  size, register pressure, execution count, and issue/stall time shares (~8 s per
  archive, `--json` for machine use). This is the per-line stall attribution the skinny
  wall needed; decode notes and struct layouts in `shaderprof-decode.md`, companion
  structural disassembler in `agx-disasm.py`/`agx-disasm.md` (exact offsets and bytes,
  NO mnemonics - blocked in the Xcode host helper, routes exhausted). First result:
  `skinny-stall-attribution.md`. Fleet-wide result: **`instruction-economy-league.md`**
  - every archived replay decoded; all kernels are 64-89% issue-bound, f16y's win is a
  stall win, the mv family amortizes only ~1.5x from widening 1->4 while MMA does 3.6x.
  `shaderprof-typedump.py` dumps any ObjC class's method type encodings for extending
  this.

- **`weighted-round.py` - "where does a round go", in seconds.** Runs each real projection
  once and multiplies by how often the engine actually runs it (weights from the tagged
  profile, cross-checked against the GGUF). **Calibrated 2026-08-23: the weighted sum is
  118.1 ms against the engine's own 120.3 ms of MUL_MAT per round, a 1.8% agreement**, and
  per shape the six large projections agree to 1-8%. Use it to rank kernel work and to A/B a
  routing flag across the whole inventory (`--vs "GGML_MV_EXT_NXPSG=32"`) without a server
  run. **Its two biases are measured and printed**: the sum of parts is not the wall (all-op
  serialized ticks 157.9 against a 130.0 ms wall = 1.21x hiding under concurrent dispatch),
  and small rows are wrong in both directions - isolated measurement understates their
  in-engine per-call cost by ~21%, and they are also the ops that hide, which is the
  small-ne01 trap (2.3x per call, 0.0% e2e). It reports the small-row share of any delta
  separately for exactly that reason.

- **`occupancy-next.md` - START HERE for the counter work.** Routing stub with four options
  (unlock the names via the processor config; identify counters by behaviour without names;
  automate the replay over DY; or drop the counter and attack the shelf directly), each with
  cost, payoff and a concrete first step, plus a do-not-repeat list. It also asks the
  question worth asking first: whether an occupancy number would change any decision.
- **`aps-counters.md` - the runtime GPU counters are in the replay output.** Four sessions
  chased them through Instruments/xctrace (0 rows, "counter profile is not supported on
  target device"). They are in `streamData` under `APSCounterData`, in the same file
  `gpuprofiler-stats.py` already reads: 35 counters across `APS_USC` / `RDE_0` /
  `BMPR_RDE_0` / `Firmware`, `Uarch Enabled` true, 40 sample buffers, ~16 MB per replay,
  readable with plain `plistlib`. **This retracts `toolchain-isa-probe.md`'s "unreachable"
  verdict for the replay path** (it stands for Instruments). Still open: the 35 names are
  hashed with no on-disk table (tested against 535 vendor names x 8 variants x 7 digests).
  **The sample format IS decoded** (round 3): 64-byte `GPRWCNTR` records carrying timestamp,
  value, counter id, sequence and slot - 99,478 of them parse out of one capture, and
  `XRGPUAPSDataProcessor -loadCounterGraphConfig` yields the 456-counter named catalogue
  (saved at `perf/ref/agx-counter-graph.json`). The one missing link is `-loadCounters:`,
  which needs a config the processor has not been given. `aps-counters.py`,
  `aps-samples.py`, `aps-decode.py`, `gtcounter-classdump.py`, `gtcounter-probe.py`.

- **`watch-replays.sh` - run this before clicking "Profile GPU Trace".** Xcode writes replay
  statistics into `/tmp/com.apple.gputools.profiling`, and on 2026-08-23 an entire session's
  worth was gone by morning along with the 95 MB oMLX capture: only eight fields that had
  been hand-transcribed into `width4-verify.md` survived, and `gpuprofiler-stats.py --all`
  had never been run on them. The watcher copies each replay out of `/tmp` as it lands and
  dumps it both ways. Matching is automatic - the archive records its own `traceName`.
  **Corollary for captures: never leave a `.gputrace` in `/tmp` either.**
  `run-capture-set.sh` archives to `~/play/kvquant-experiments/traces/<date>/`.
- **`headless-replay-probe.md` - RESOLVED: the replay is fully headless.**
  `perf/metal-profile-headless.py` (falls back to the DY path on Xcode 26) replays a
  `.gputrace` in ~12 s with no GUI, and its output carries the FULL shader-profiling
  payload, not just APS counters - verified 2026-08-27 by replaying all six
  aug23-skinny captures headless and decoding them with `shaderprof-table.py`; the
  numbers match a GUI-click replay of the same kernel exactly
  (`instruction-economy-league.md`). Capture -> replay -> per-instruction profile now
  runs end to end with no human. The rest of this entry is the investigation history.
  ~~Removing the "Profile GPU Trace" click, which is no longer a convenience: it gates
  the entire GPU counter path (`aps-counters.md`), so every counter measurement costs
  a human at the machine.~~ **2026-08-23: Xcode never calls `-launchReplayService:`.** Traced with
  `NSObjCMessageLoggingEnabled=YES` over a real click - 97,196,011 message sends, and
  `launchReplayService` / `GTLaunchService` / `GTMTLReplayService` / `GTLocalXPCConnection`
  / `MTLReplayerTrampoline` all appear **zero** times, against 268 `DYXPCTransport`. The
  launch is `GPUTraceSession -setupAndStartReplayer:` over the **legacy DY path**. So the
  earlier "it is a permission boundary" verdict is dead - we were testing an API nobody
  uses - and so is the missing-trampoline theory. ~~Still open: driving DY end to end, since
  replayer-band kinds (4096+) return nil on the *agent* transport and the replayer's own endpoint
  is the target.~~ **2026-08-23, third pass: the DY path now runs end to end with no human.**
  `dy-replayer-launch.py` launches `GPUToolsReplayService.xpc` as a guest app, loads a
  `.gputrace` (`4103` + a `sandbox_extension_issue_file` token), replays it (`4106` -> True)
  and the replay service logs `Total RDE Counter Data 12761 kB` over 16 passes. The
  replayer-band kinds DO answer on the session's own transport, confirming the banding
  hypothesis. **The click is gone from the launch.** Still open: the counter data stays inside
  the replay service - `4118` answers `{}` and `4130` answers `{"Streaming APS Data": false}`
  because the request payload is built by `DYMTLShaderProfiler` through the unregistered
  `<DYShaderProfilerDelegate>` protocol, and `/tmp/com.apple.gputools.profiling` is written by
  Xcode-side `GTShaderProfiler`, not by the replayer. Probes: `dy-replayer-launch.py` (the
  driver), `xpc-connect-probe.py`, `dymessage-kinds.py`, `dy-send-probe.py`,
  `gt-replay-chain.py`, `replay-trace-capture.sh`. Refuted en route: the
  `GPUDebugger.ReplayOnOpen` / `ProfileOnTraceLoad` defaults are inert, the "Replay GPU
  Frame Capture" menu command does not appear in the UI, and kind `4098`
  (`ReplayerReplayArchive`) is the experiments path with no caller - it is accepted and
  dropped, the live replay is `4103` then `4106`.

Unrelated to this investigation: `sharp-template.md`.

## Convention

Open tasks are `perf/*.md` stubs with `Status: open` at the top; the same file is
overwritten with findings when done. Starting a session: `git log --oneline` and
`grep -l "Status: \*\*open\*\*" perf/*.md`, rather than trusting a "NEXT EXPERIMENT" note
in an older file - several of those have had to be corrected by later ones.
