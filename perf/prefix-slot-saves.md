# Prefix slot saves: an agent's base prompt restored from disk instead of prefilled (2026-10-02, owner: "I would like to have some slot saves for common prefixes, e.g. the base prompts of the agent software that I run (right now pi and opencode)")

Status: **MERGED to prod 2026-10-02 evening (`2ed5f4a4e`, owner: "Move the test saves to offload and merge"; was `exp/prefix-slot-saves`). Off unless `LLAMA_PREFIX_DIR` is set; `LLAMA_PREFIX_AUTO=1` makes the server write the saves itself, in layers, byte-identical to a fresh prefill (section "Saves made by the server"). Post-merge on the rebuilt prod binary: multi-slot gate PASS both lines (shas held), prefix restart + size-class arms 18/18 at dlogprob 0 against the pre-merge references (`prefixmerge-oct02-*`). The two restore fixes are on the default path. Test saves archived on offload (`play-archive/kvquant-experiments/slots/prefix-*`). Open: the controller arm, `LLAMA_PREFIX_CUT=user` / `LLAMA_PREFIX_NO_DFT=1` / the eviction path ungated, the container's real prompts. The sections below are in the order the work went; the first ones describe hand-made saves.**

## What the clients send (captures, no GPU)

`kvquant-experiments/data/agent-prompts/`: `capture.py` is a fake OpenAI endpoint that records request bodies; pi 1.0.0 (+ goal-x, 15 idasql skills via `--skill`) and opencode 1.18.34 were run against it from two scratch projects (`pi-*.json`, `oc-*.json`; `pi -p` needs `</dev/null`). Host installs, not the owner's container: the elements are there, the exact text is not.

The Qwen3.8 template renders the reasoning-effort line, then the tools JSON, then the client's system text. Tokens on the ud server:

| | pi | opencode |
|---|--:|--:|
| prompt up to the first user message | 3630 | 10712 |
| shared with another project | 2084 (57%) | 7288 (68%) |
| first project-specific token | path of the project's AGENTS.md | working directory in `<env>` |
| after it | project file, skills list, cwd | git / platform / today's date, project file, skills list |

The effort line is token 1 (a thinking-level change invalidates a save). The captures carry no `reasoning_effort` only because both capture configs left `reasoning` unset: once a level is chosen, both clients send `reasoning_effort` on **every** request (2026-10-03, read from the installed code: opencode 1.18 "variants" → `@ai-sdk/openai-compatible` writes `reasoning_effort` per request, built-in variants `high`/`max` - `max` makes the template raise, define `low`/`medium`/`xhigh` in opencode.jsonc; pi 1.0.0 thinking level → `reasoning_effort` per request when the model entry has `reasoning: true`, `minimal` raises and `off` sends nothing = xhigh with thinking on unless `thinkingLevelMap: {off: "none"}`). So a session runs at one level (one head per level is enough) and the invalidation hits on a mid-session level change or a thinking toggle; moving the line later in the template is the fix for that case: **perf/effort-line-position.md** (2026-10-03: the model reads it there; a switch then costs ~500 tokens instead of the prompt). The stock template's `medium` renders no line at all. opencode sends a title request first (593 tokens, no tools, 41 tokens shared with the main prompt). The skills list follows the project file in both clients, so it is not shareable across projects.

## Two kinds of save

- **head**: the tokens every project of a client shares. The cut is mid-system-message, where the server makes no checkpoint, so the save is made by prefilling exactly those tokens (`/completion` with a token-array prompt, `n_predict` 0) and saving the slot: the recurrent state then sits at the cut and a longer prompt continues from it with no checkpoint.
- **project**: a slot saved after a real first request. Its checkpoint at the first user message resumes any new session of that project.

## The lookup (server-context.cpp)

`LLAMA_PREFIX_DIR=<dir>`: the saves in that directory are listed at startup and whenever the directory changes. When a completion task has its slot, the save that resumes the most tokens of the prompt is restored into it if that beats what the slot itself resumes by `LLAMA_PREFIX_MIN_GAIN` (256) tokens; what the slot held goes to the RAM prompt cache first. Resumable tokens = the whole save when the prompt contains it, else its newest checkpoint inside the common prefix (the rule of `server_prompt_cache::effective_reuse`). Clients send nothing special.

`SLOT_SAVE` now writes `<file>.meta`: model file name and size, KV types, `LLAMA_KV_HEAD_MAJOR`. The lookup lists only saves whose line equals the server's, so a save of the other line or KV type is skipped (logged), never loaded. A prompt that no longer matches a save simply does not pick it. `SLOT_RESTORE` and the lookup share `slot_restore_file`.

## Gate (`prefix-oct02-*`, ud, Turbo4, `-c 32768`, depth 3, opencode captures, 64 tokens, thinking on)

| request | prefilled | reused | prefill s |
|---|--:|--:|--:|
| fresh | 10725 | 0 | 84.9 |
| other project, no save (in-process) | 10727 | 0 | 84.9 |
| other project, head save (restart, lookup) | 3439 | 7288 | 28.9 |
| same project, project save (restart, lookup) | 16 | 10709 | 1.2 |
| project A again after the title request took the slot | 4 | 10721 | 0.1 |

- Text: every restored arm produced the fresh arm's 64 tokens. Project save vs in-process reuse: logprobs equal to 4 decimals. Head save vs fresh prefill: max |dlogprob| 0.004 (the tail is prefilled in a different batch shape; `perf/prefix-fork.py` reports the fork and its margin when there is one).
- Without a save a second project re-prefills everything (the divergence is inside the system message, no checkpoint before it).
- Cost: head 280 MiB + 314 MiB `.ckpt` (2 checkpoints) + 153 MiB drafter pair; project 339 + 628 (4 checkpoints) + 132 MiB. Restore 100-210 ms.
- A foreign `.meta` was skipped with a warning.

## Both lines, several slots (2026-10-02 afternoon, `perf/run-prefix-gate.sh`, `prefix-oct02-{q4,q4b,ud,ud-r1,ud-r2}`)

The gate makes the references and the four saves (head + project A, both clients) on a one-slot server, then restarts and sends the captures with no slot id: one slot; `-np 4`; `--ctx-seq-sizes 32768,16384,8192,8192`; each multi-slot layout sequentially and with the four requests at once. A save made in slot 0 of a one-slot server restores into any slot of any layout.

| prefill s | fresh | head (other project) | project (same project) |
|---|--:|--:|--:|
| q4 opencode (10.7K) | 79.2 | 26.8 | 0.5 |
| q4 pi (3.6K) | 26.2 | 11.7 | 0.4 |
| ud opencode | 84.9 | 28.9 | 0.5 |
| ud pi | 28.1 | 12.6 | 0.5 |

Every arm restored the intended save (`prompt_n` 16 for a project save, 3439 / 1560 for a head) on both lines in all five layouts.

Text against the one-slot references:
- **Project saves: the in-process text in every arm**, logprobs equal sequentially, within 0.06 in the concurrent arms (batch composition).
- **Head saves: the fresh text except at near-ties.** A head restore prefills the tail in another batch shape than a fresh prefill; logprobs move by up to 0.004 (ud) / 0.08 (q4). Forks seen, each priced with a no-drafter replay (`NOSPEC=1`, every token then carries logprobs; a draft-accepted token has none):
  - q4 pi project A through the head: token 4, ` to` -0.936 / ` me` -1.040 fresh, -0.985 / -0.975 through the head.
  - q4 opencode other project, sequential arms: token 22, ` working` -0.756 / ` directory` -0.803 fresh, -0.786 / -0.789 through the head. The concurrent arms landed on the fresh text.
  - ud pi other project, concurrent arms only (4 of 4 runs): token 9, ` here` -0.720 / ` in` -0.726.
  So an unaligned head save is not byte-identical to a fresh prefill (the aligned one below is): it is the cached-vs-uncached delta of `ctx-class-cache.md` (first-token shape numerics), and a project save is exact.

### An aligned head is byte-identical (owner: "The tail is prefilled in a different batch shape - why? Does it have to be that way?")

It does not. A prefill is decoded in micro-batches of 512 tokens (`n_ubatch`), and the Metal kernels are not bit-stable across how tokens are grouped. A fresh opencode prefill groups `[0,512) ... [7168,7680) ...` up to its own end-of-prompt breaks. The first head save moved three boundaries: it was cut at 7288 (not a multiple of 512), and the server broke its last batches at `n-4-512` and `n-4` (6772, 7284) to place the near-end checkpoints, so tokens 6144-7288 and everything after 7288 were grouped differently from the fresh run.

Head saves cut at the last multiple of 512 inside the shared prefix (`--backoff`: opencode 7168 of 7288, pi 2048 of 2084) and made on a server with `--ctx-checkpoints 0` (no near-end breaks; a head needs no checkpoint, the prompt contains all of it): **all 8 comparisons (both lines, both clients, project A and B) give the fresh run's tokens with max |dlogprob| 0.0000**, the three near-tie forks included (`prefix-oct02-{q4,ud}-*-al`). Cost: 120 / 36 tokens more to prefill (27.8 vs 26.8 s on q4 opencode), and the save loses its 314 MiB `.ckpt` (opencode head 412 MiB in all, pi 329 MiB).

Rule: cut a head on an `n_ubatch` boundary and prefill it without checkpoint breaks. Not yet in the tooling as a default (the driver takes `--backoff`, the server flag is manual).

### Two restore bugs this found (both fixed on the branch)

1. **A slot save was tied to the server's slot count.** `llama_kv_cache::state_read` refused a file whose stream count differs ("n_stream mismatch"): a save from `-np 1` did not restore under `-np 4`, the lookup logged it and the prompt was prefilled in full. A single-sequence state has cells in one stream and is read into the target sequence's stream, so the check now applies to whole-context states only.
2. **Out-of-bounds read after a single-sequence restore of the recurrent state.** `llama_memory_recurrent::state_read` left `head` at the restored sequence's cell; the server sets a sampler when it launches a task, the next decode re-reserves the graph, and the reserve reads `n_seqs` cells from `head` (`s_copy_view_row0`): past the end when the restored slot is not the first. ud concurrent arms segfaulted 2 of 2 (crash reports `llama-server-2026-10-02-1439/1440`), q4 read garbage and survived. `head = 0` after the restore: 0 of 4 concurrent runs crash. This is reachable from a plain `SLOT_RESTORE` or a RAM prompt-cache load into a slot other than 0 on a multi-slot server, with or without prefix saves.

## Saves made by the server, in layers (2026-10-02 evening, owner: "Do both"; `LLAMA_PREFIX_AUTO=1`, gate `perf/run-prefix-auto-gate.sh`)

With `LLAMA_PREFIX_DIR=<dir> LLAMA_PREFIX_AUTO=1` nothing is captured or prefilled by hand: the server writes saves while it prefills ordinary requests, at no extra prefill (a batch break at the cut and a 50-70 ms write).

- **Project cut**: the last 512-token (`n_ubatch`) boundary that every prompt with this system block passes before its end-of-prompt batch breaks: `floor((U + 4 - 512) / 512) * 512`, U = the first user message (opencode 9728 of 10709, pi 3072 of 3627). `LLAMA_PREFIX_CUT=user` cuts at U instead (a shorter tail, not the fresh grouping; not gated).
- **Head cut**: when the prompt shares a prefix with a save of another prompt (another project, or the same project on another date), the last 512 boundary inside that shared prefix (opencode 7168, pi 2048). The head is written on the way and the project save becomes a **layer** on it.
- **Layer**: the attention cells from the parent's end on, plus the recurrent state (fixed size, always whole) and the drafter pair. `llama_state_seq_set_tail(ctx, p0)` (llama-ext.h) makes the KV writer emit only cells at positions >= p0 and the reader append; restore = parent chain, oldest first. `.meta` line 2: `auto parent=<name|-> start=<n>`; a layer whose parent is missing or does not match is skipped.
- No checkpoints in these saves: a server-made save resumes only a prompt that contains all of it (scored that way).
- A save is written only from a prefill grouped like a fresh one: it starts at 0 or at the end of a restored server-made save, and the slot is alone in each of its batches (else "cancelled" / "none made" in the log).
- Names `auto-<tokens>-<fnv64 of the tokens>`. `LLAMA_PREFIX_MIN_TOKENS` (1024: opencode's 593-token title request makes nothing), `LLAMA_PREFIX_MAX_MIB` (16384: over it the least recently used server-made saves that nothing builds on are deleted; a restore touches `.meta`), `LLAMA_PREFIX_NO_DFT=1` drops the drafter pair (-153 MiB per save; not gated).

What the server did with an empty directory (ud, one slot; q4 the same sequence):

| request | server action | prefilled | prefill s |
|---|---|--:|--:|
| opencode project A | writes A whole at 9728 | 10725 | 84.9 |
| opencode project B | writes head at 7168 + B as a layer | 10727 | 85.1 |
| project A, next day's date | restores the head, writes A' as a layer | 3557 | 29.9 |
| pi project A / B | whole at 3072; head at 2048 + layer | 3642 / 3644 | 28.2 |
| after a restart: any of them | restores head + layer (58-86 ms) | 997-999 (opencode), 571-572 (pi) | 9.2-9.3 / 5.1 |

Sizes: head 412 MiB (opencode) / 329 (pi); project layer 337 / 313 MiB (of which the recurrent state ~150 and the drafter pair 153; the cells themselves 41 / 16 MiB); a whole project save 453 / 346 MiB. Seven saves 2.5 GB.

**Text: every arm equals a fresh prefill of the same request on a server with no prefix saves and no RAM cache** (`*-ref`): the make phase, the restart, per-slot context sizes (layers restored into the 16K and 8K slots) with max |dlogprob| 0.0000, and four requests at once on `-np 4` with the same tokens and |dlogprob| <= 0.002 (batch composition). ud 20/20 comparisons. q4 (`prefix-auto-oct02-q4`): the 16 sequential comparisons at 0.0000 (restart prefill 8.4 s opencode / 4.6 s pi); the concurrent arm 3 of 4 on the fresh text (|dlogprob| <= 0.008) and opencode project B forks at token 22, the ` working` / ` directory` tie priced above at 0.05 logits fresh - four streams in one batch move a logprob more than that, with or without saves.

Against the hand-made project save (checkpoint at the user message, 0.5 s) the aligned cut pays ~1000 tokens per new session (9.2 s opencode, 5.1 s pi on ud) for byte-identity with a fresh prefill and a third of the disk.

## Usage

```
B=<tree> LINE=ud CTX=32768 DEPTH=3 EXTRA_ENV="LLAMA_PREFIX_DIR=<dir>" SLOTDIR=<dir> perf/run-prefix-server.sh   # detached: nohup ... &
perf/prefix-save.py tok a.json b.json            # token counts, common prefixes
perf/prefix-save.py head a.json b.json oc-head   # prefill to the common prefix of two projects, save
perf/prefix-save.py chat a.json label            # send a capture; prompt_n / cache_n / sha of the generated tokens
perf/prefix-save.py save oc-projA
B=<tree> LINE=q4 TAG=prefix-<date>-q4 perf/run-prefix-gate.sh      # PHASES="make one np4 classes", SKIP=seq, REFTAG=<run with the references>
```
`NP=4` / `SIZES=...` / `NOSPEC=1` on `run-prefix-server.sh`; `--slot -1` and `multi` on the driver.
`--slot-save-path` and `LLAMA_PREFIX_DIR` are the same directory here. zsh: call the driver through a function, not `$VAR args`.

## Open

- The controller arm (the gate pins depth 3). A second pass of the crash fix to the owner's bar (x8).
- Slot choice: a new project of a client goes to the slot holding that client's other conversation (similarity pick) even when an empty slot is idle; the displaced conversation goes to the RAM cache.
- The first project of a client is saved whole (no head is known yet) and stays whole until its prompt changes; with the refresh rule the next change (opencode: the next day) replaces it with a layer on the head.
- `LLAMA_PREFIX_CUT=user` and `LLAMA_PREFIX_NO_DFT=1` are built, not gated.
- ~~Refresh: a changed prompt just stops matching; stale files are not removed.~~ BUILT 2026-10-05 on `exp/prefix-refresh` (section below): a superseded save is deleted when its replacement is written. opencode's date still costs one tail prefill per workspace per day.
- Checkpoints are 150 MiB each and a save carries 2-4; a head needs none when the prompt contains all of it.
- A save without `.spec` leaves the previous conversation's drafter ring in place (acceptance only).
- ~~The container's real prompts.~~ DONE 2026-10-04, see the section below.

## 2026-10-04: the container's real prompts, served (q4, `perf/serve.sh q4` with `PREFIX=1`)

Setup facts (owner: "keep it narrow, not 0.0.0.0"): the agents run in Apple `container` images on the bridge `bridge100`
(container 192.168.64.x/24, gateway + DNS = the host at 192.168.64.1). `serve.sh` binds `192.168.64.1` only - proven with a probe
listener: reachable from the container, refused on the LAN address. The image's pi config points at `http://192.168.64.1:8093/v1`
(the q4 port, model id free-form, no `reasoning` field = no `reasoning_effort` sent = the launch's `--reasoning-effort medium`
prevails); opencode's config points at the same URL. `capture.py <port> <outdir> [bind]` now takes a bind address, so a capture
sits on the agents' own URL with no config change in the container; `prefix-save.py` honours `HOST=` (default 127.0.0.1).
Captures: `kvquant-experiments/data/agent-prompts/container-oct04/pi-idasql-00{1,2,3}.json` (image `agent-idasql`, pi 1.0.2 +
goal-x + 15 idasql skills; two turns in a workspace without AGENTS.md, one turn in `llama.cpp`).

Tokens on the q4 server at medium (no effort line): first workspace 5426 / 5449 (same session, 5425 shared), llama.cpp workspace
8565, shared across the two 3985 (73%) = 27 tools (12.2K chars, identical) + pi's system text up to the end of its `<docs>` block;
the divergence is pi's `<project_context>` (AGENTS.md) in one and `<skills>` directly in the other.

Live run, three pi sessions in the container, nothing special sent by the client: session 1 (first workspace) wrote the whole
save `auto-4608` (370 MiB, 67 ms); session 2 (llama.cpp) prefilled 8567 tokens from 0 in 61.9 s (138 t/s - the save of the other
project is not a prefix of it) and wrote the head `auto-3584` + the layer `auto-7680` on it (354 / 362 MiB, 79 / 71 ms); a fresh
session 3 in the first workspace resumed at 4911 from the RAM prompt cache (the disk save is not consulted while RAM has more).
After a server restart, the captured requests replayed with `HOST=192.168.64.1 perf/prefix-save.py --port 8093 --slot -1 chat`:
first workspace `auto-4608` restored (74 ms), prompt_n 818 / cache_n 4608, 6.6 s; llama.cpp `auto-7680` restored (166 ms),
prompt_n 885 / cache_n 7680, 7.2 s (vs 61.9 s fresh). The first project stays whole (known open item). Saves live in
`kvquant-experiments/slots/serve-q4/prefix`, ~1.1 GB per project incl. the drafter pair.

Trap found on the way (owner's image repo `~/play/container_images/image0`, not fixed here): `scripts/entrypoint.sh` runs
`git config --global ... safe.directory /workspace` under `set -e` with the workdir at `/workspace`; in a LINKED WORKTREE the
mounted `.git` is a file whose gitdir points at the main checkout on the host, git's repo discovery dies ("not a git
repository") with 128 and the container never reaches its shell. Fix = `git -C / config ... || true` (reproduced on the host);
git inside such a container also needs the main checkout's `.git` mounted read-only at its host path to read history.

### 2026-10-05 00:xx: the ud line (owner: "I would prefer to do the ud line next")

Served as `PORT=8093 PREFIX=1 perf/serve.sh ud` - the ud line on the q4 port, so the image's pi config needs no change; the saves
directory is per line (`slots/serve-ud/prefix`) and `.meta` refuses the other line's files anyway. Driven entirely from the
harness with the captured requests (the owner did nothing): tokens identical to q4 (5426 / 8565, 3985 shared). Warm prefills
wrote the saves in flight: ws1 5426 tokens 41.9 s -> `auto-4608` whole (64 ms); ws2 8565 tokens 66.4 s -> head `auto-3584` +
layer `auto-7680` (51 / 51 ms). Cold restart, replay: `auto-4608` restored 42 ms, 818 tokens 7.3 s; `auto-7680` restored 74 ms,
885 tokens 8.0 s. Generated-token sha1 cold == warm for both (1c6ce678df11, 7ea39cf8b55e). Same file names as on q4: the name is
a hash of the prompt tokens, which do not depend on the line.

### 2026-10-05 00:30: opencode in the container, both lines (owner: "can you do the opencode saves?" - no owner action needed)

Capture without the owner: `container run --rm --env-file ... -v <ws>:/workspace agent-idasql:latest opencode run "<msg>"`
(no -it, headless) against `capture.py 8093 . 192.168.64.1` in two workspaces (`container_images/image0`, no AGENTS.md;
`llama.cpp`); the ud server is stopped for the minute the capture holds 8093. opencode 1.18.34 sends the title request first
(559 tokens, no tools, 3 tokens shared) then the main one: 11028 / 14144 tokens, 7207 shared (65%) = 10 tools (21.1K chars) +
system text up to the `<env>` block; the divergence is inside `<env>` (git-repo flag / date / AGENTS.md), so TODAY'S DATE sits
in the project layer, not the head: the head survives the day change, a project layer goes stale daily (open refresh item).
Captures `container-oct04/oc-idasql-00{1..4}.json` (001/003 = title requests).

Harness-driven save cycle, same recipe as pi (warm `chat` x2 -> restart -> cold `chat` x2):
- ud: fresh 86.3 / 112.3 s -> writes `auto-10240` whole (461 MiB, 75 ms), head `auto-7168` (412 MiB, 84 ms) + layer
  `auto-13312` (395 MiB, 67 ms); cold restores 54 / 108 ms, 788 / 832 tokens to prefill, 7.4 / 7.8 s; sha1 cold == warm
  (c558b82cb8be, e0b6a6b6e455).
- q4: fresh 80.7 / 105.0 s -> the same three files; cold 6.7 / 7.1 s; sha1 cold == warm (604059255365, 960e8ccccfc5).
Each line's dir now holds six saves (pi + opencode, two workspaces each), 2.3 GB per line, budget 16 GiB (LLAMA_PREFIX_MAX_MIB).
Serving state left: ud on 192.168.64.1:8093 (`PORT=8093 PREFIX=1 perf/serve.sh ud`; status/stop need PORT=8093 too).

## 2026-10-05 01:00: the refresh rule (owner: "Build the refresh rule while we wait for upstream") - BUILT + GATED on `exp/prefix-refresh`, worktree `~/play/llama.cpp-prefixrefresh`, ~~NOT merged (merge = owner)~~ MERGED 2026-12-24 (last section)

Why: opencode's `<env>` block carries `Today's date` (unconditional in its binary, no config switch; the newer system-context
path in the same binary is not wired in 1.18.34), so every project layer goes stale once a day and the dir fills with dead
layers until the LRU budget. The server already writes the replacement on the first prefill of the day; the rule deletes the
stale one at that moment.

Rule (`prefix_refresh`, called from `prefix_evict` after every write): for the just-written save F, any server-made save S
with neither a prefix of the other whose tokens differ from F by at most `LLAMA_PREFIX_REFRESH_DIFF` (32) tokens on each side
after the common prefix and before the common suffix is a stale version of the same prompt: deleted together with the layers on
it (`prefix_delete`, also used by the budget path). Parent kind is ignored (a layer's token list runs from 0), so a stale WHOLE
save gives way to a new layer on the head. Two workspaces of one client differ by their project section (hundreds of tokens),
clients differ by their tools, a client upgrade by its text: all stay. 0 disables.

Gate (ud, the prod ud saves cloned to a scratch dir, experiment binary via `B=... SLOTDIR=... PORT=8093 PREFIX=1 perf/serve.sh
ud`; fixtures `oc-idasql-00{2,4}-nextday.json` = the captures with the date line moved one day):
- Arm A (same day, both opencode workspaces): layers restored, nothing written, nothing deleted.
- Arm B (next day): llama.cpp - head `auto-7168` restored, 6976-token tail prefilled (58.0 s), new layer `auto-13312-4f2e..`
  written, old `auto-13312-7450..` deleted ("13307 tokens shared, 5 / 5 differ after token 7192" = the date tokens);
  image0 - head restored, 3860-token tail (32.0 s), new layer `auto-10240-1abf..` on the head, the old WHOLE `auto-10240-0c9c..`
  deleted (first project re-layered; the dir went 2.3 -> 2.2 GB). pi's saves and the other workspace's untouched (6 files
  before and after).
- Arm C (cold restart): both new layers restore (93 / 96 ms), 832 / 788 tokens to prefill, 7.9 / 7.3 s; generated sha1 cold ==
  warm (4d6520cef718, c558b82cb8be; the image0 next-day answer equals the same-day one, the date did not change the reply).
Serving afterwards: prod binary back on the real ud saves (unchanged); the real dir self-cleans once this is merged and served.
Cost of the date that remains: one tail prefill per workspace per day (32-58 s on opencode). Trap: zsh `$P args` does not split -
call the driver through a function.

## 2026-12-24: the refresh rule MERGED into prod (owner: "merge the prefix-refresh")

`exp/prefix-refresh` (`fea5203c6`) merged onto prod `3f2050286`, no conflict. Gate on the merged tree, ud, an empty save dir, all
five phases: `B=~/play/llama.cpp-prod LINE=ud TAG=prefix-refresh-merge-dec24 perf/run-prefix-auto-gate.sh`.
- 20 / 20 arms give the tokens of the fresh-prefill reference: make 7, restart 5, classes 4 at max |dlogprob| 0.0000; par 4
  (`-np 4`) at max |dlogprob| 0.028.
- The rule fired in make: the next-day request (oad) restored the head `auto-7168`, wrote its layer and the first project's
  whole save `auto-9728-6d7f..` was deleted ("9723 tokens shared, 5 / 5 differ"). pi's saves untouched.
- q4 not gated: its weights are on offload since this date (README, "Workspace state since 2026-12-24").

Behaviour to know, seen in the restart phase: two prompts that differ only inside the 32-token window cannot both keep a layer.
The phase sends the day-A request, then day-B; each write deleted the other's layer and each request paid the 3557-token tail
(29 s) where its own layer would have left 999 tokens (9 s). A real date moves forward only, so that is one switch a day. Two
clients on different dates at the same time (a container in another timezone around midnight, an old capture replayed beside
live use) alternate on every request. `LLAMA_PREFIX_REFRESH_DIFF=0` turns the rule off.

Log: `~/play/kvquant-experiments/logs/prefix-refresh-merge-dec24.gate.log`. The gate's scratch saves (`slots/prefix-auto-ud`,
4.8 GB) were removed after the run. The rule is live on the next `PREFIX=1 perf/serve.sh ud` launch: the real `slots/serve-ud`
dir then cleans itself as the note of 2026-10-05 says.
