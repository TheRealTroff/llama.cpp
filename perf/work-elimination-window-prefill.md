# Deferred windowed DFlash prefill

Experiment branch `exp/dflash-window-prefill`, based on prod
`a2d50249f6cda8f31d2d48093891e476c8918e17`. Production checkout is unchanged.

Opt in with `DFLASH_WINDOW_PREFILL=1`. The server identifies batches containing
only prompt rows. With fused injection, an enabled draft window, no full-context
threshold, and the default `LLAMA_CKPT_NO_DFT=1`, DFlash feeds every feature row
through its existing sink/window ring but skips eager injection for chunks entirely
at positions >= sink + window. The first long-context draft clears that sequence
and rebuilds its cache from the ring. Short prompts retain the original eager
path. Other speculative implementations and callers retain their old
behavior. The pick manifest is unchanged.

For a fresh 8,299-token prompt with sink 64 and window 1,024, the baseline injects
8,299 rows and then reinjects 1,088 retained rows. With default 512-row chunks,
the candidate eagerly injects the first 1,536 rows, then reinjects the same 1,088
retained rows: 6,763 eager rows eliminated. Short N-token prompts still inject
N rows eagerly, with no extra rebuild and no claimed speedup.

The raw target feature exports, concatenation, ring copies, target model graph,
drafter graph math, absolute positions, and exact full-vocabulary top-16 selector
are unchanged. No target-feature export pruning is claimed. Keeping all the ring
updates avoids guessing prompt end positions. The streaming, interruption and
multimodal position paths were reviewed; runtime coverage is stated below.

## Boundaries

- The flag is inert without fused injection, with a disabled window, with a
  positive full-context threshold, or with `LLAMA_CKPT_NO_DFT=0`.
- The server's effective checkpoint default is
  `!(getenv("LLAMA_CKPT_NO_DFT") && atoi(...) == 0)`. DFlash supports partial
  sequence removal, so this default omits its draft KV checkpoint blob.
- Mixed prompt/generation batches use eager injection. Deferring any rows resets
  that sequence's windowed bit: first long-context draft rebuilds from the
  updated ring, including rows from later eager batches.
- Parent prompts for `n_cmpl > 1` use eager injection, because their draft KV is
  copied to child sequences before drafting. The multimodal callback uses the
  same parent guard and an explicit prompt hint.
- The feature ring was already not serialized with DFlash checkpoints. This
  experiment preserves the existing deep-rollback short-view limitation and
  does not claim to repair it.
- API callers that do not supply the new prompt hint keep eager processing.

## Reproduction

Hardware: Apple M4 Pro, Metal device `MTL0`. The correctness logs name the device.

Build matching prod: Release, Metal on, embedded Metal library on,
`GGML_METAL_NDEBUG=OFF`, tests on, Unix Makefiles. This experiment changes no Metal
kernels, so the relevant correctness test is the real-model server path rather
than a synthetic backend operation.
`LLAMA_BUILD_MTMD=OFF` and `LLAMA_CURL=OFF` match the inspected production cache;
the server still builds and links the mtmd library as a dependency.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_MTMD=OFF -DLLAMA_CURL=OFF
cmake --build build --target llama-server -j 8
LINE=q4 ARM=0 TAG=wp-check-q4-base bash perf/run-window-prefill-check.sh
LINE=q4 ARM=1 TAG=wp-check-q4-candidate bash perf/run-window-prefill-check.sh
LINE=ud ARM=1 TAG=wp-check-ud-candidate GGML_METAL_LOG_LEVEL=2 bash perf/run-window-prefill-check.sh
LINE=ud ARM=0 TAG=wp-check-ud-base bash perf/run-window-prefill-check.sh
LINE=q4 bash perf/run-window-prefill-ab.sh
LINE=ud bash perf/run-window-prefill-ab.sh
```

`run-window-prefill-check.sh` sources `perf/pick.sh`, fixes depth 3 for exact
comparisons, and runs eight requests per fresh server. JSON includes full token
IDs, token/text SHA256, prompt/generated timings, cache reuse and draft counts.
`run-window-prefill-ab.sh` invokes the canonical `run-prod-pick.sh` unchanged,
using its 300-token Turbo4 arm with the current controller on, in A-B-B-A order.
It saves each output text separately. All GPU servers run sequentially.

Evidence directory:
`/Users/troff/play/kvquant-experiments/results/work-elimination-20260928/`.

## Correctness on the final implementation

**16/16 matched comparisons:** eight requests on each of q4 and UD, fixed draft
depth 3. Every case matches generated token SHA256, text SHA256, prompt/cache
counts, accepted draft count and generated draft count. Cases: short (22 tokens),
short repeat, short continuation, long (8,299 tokens), long repeat, long
continuation, long checkpoint rollback, and short RAM-cache restore after the
long prompt. The restore logs show `found better prompt`, a saved-state disk read
and the target checkpoint at `n_past=18`; the short cache does not merely stay in
the slot. The long cached cases restore `n_past=8295`.

| Fresh long prompt | Baseline eager rows | Candidate eager rows | Candidate deferred rows | Rebuild rows, both | Accepted / drafted, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| q4 | 8299 | 1536 | 6763 | 1088 | 22 / 25 |
| UD | 8299 | 1536 | 6763 | 1088 | 21 / 29 |

The short RAM restore preserves 18/33 accepted/drafted on q4 and 19/31 on UD.
`wp-correctness-summary.json` contains all 16 comparisons; `wp-final-*.json`,
`wp-final-*.console.log` and `wp-final-*.server.log` contain the complete evidence.
The per-chunk `deferred`/`injected` log lines prove the new host route executes;
`rebuilt drafter cache ... injected=1088` proves the retained work still executes.
No new Metal pipeline was introduced. The UD initial correctness run also used
`GGML_METAL_LOG_LEVEL=2`; its complete pipeline names are in
`wp-check-ud-candidate.server.log` (the final change only tightened the host guard).

Runtime coverage is one sequence. Multimodal absolute-position forwarding,
mixed prompt/generation fallback, `n_cmpl > 1`, interrupted requests, and the
explicit-draft-checkpoint/full-context/non-fused fallback guards were reviewed
but were not exercised. This is an experimental candidate, not a production
integration. Those focused cases are the next correctness checks before adoption.

## Canonical timing

**Assessment: candidate.** Real deleted injection work and a small measured
prefill gain on both lines; no blanket end-to-end identity or speed claim.
These are uncaptured, sequential fresh processes through `run-prod-pick.sh`,
current `pick.sh` Turbo4 flags, adaptive depth controller on, 8,299 prompt tokens
and 300 generated tokens. A is this experiment's binary with the flag 0; B uses
the same binary with the flag 1. The order is A-B-B-A on each line. The full
environment is in each console log. The pick manifest was not modified.

| Line | Run | Prefill s | Generation s | Accepted / drafted | Rounds* | Text SHA1 prefix |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| q4 | A1 | 61.23735 | 8.73404 | 213 / 324 | 86 | 86213d038a29 |
| q4 | B1 | 60.91021 | 8.94962 | 208 / 315 | 91 | 86213d038a29 |
| q4 | B2 | 60.91621 | 8.95027 | 208 / 315 | 91 | 86213d038a29 |
| q4 | A2 | 61.26270 | 8.89965 | 209 / 316 | 90 | 7c5254d01b12 |
| UD | A1 | 65.46783 | 9.60879 | 218 / 301 | 81 | d180ae89f168 |
| UD | B1 | 65.11837 | 9.59930 | 218 / 301 | 81 | d180ae89f168 |
| UD | B2 | 65.13002 | 9.59289 | 218 / 301 | 81 | d180ae89f168 |
| UD | A2 | 65.48631 | 9.61185 | 218 / 302 | 81 | ce826d8a3cbd |

*Rounds inferred from generated tokens minus the first sample minus accepted
draft tokens: `300 - 1 - accepted`. Canonical hashes are of output text, whereas
the fixed-depth correctness cases additionally hash the generated token IDs.

Mean prefill q4: **61.25003 -> 60.91321 s, -0.550%**. Mean prefill UD:
**65.47707 -> 65.12420 s, -0.539%**. These measured changes are roughly 337 ms and
353 ms per fresh 8K prompt. They are not theoretical percentages derived from
row counts. Both repetitions of each arm have close prefill times.

For accounting completeness, mean prompt-plus-generation time was q4
70.06687 -> 69.86316 s (-0.291%) and UD 75.08739 -> 74.72029 s (-0.489%). These
are descriptive totals, **not a matched-output end-to-end speed claim**: both
closing baselines changed text hash under the adaptive controller. q4 generation
also changed acceptance and verification-round count. The fixed-depth 16/16
matches establish behavior on the tested cases; they do not make the adaptive
timing runs byte-identical. No generation-time improvement is attributed to the
prefill change.

Evidence: `wp-perf-{q4,ud}-{a1,b1,b2,a2}.console.log`, corresponding
`*-turbo4-n3-300.server.log`, saved `*.txt` output, and `wp-timing-summary.json`
(full text SHA1/SHA256 and timing/count values). All are under the evidence
directory above. No profiler capture timing is used.

After timing, conservative null-task guards were added to the two server prompt
hints so an absent task falls back to eager injection. This changes only the
untested cancellation/absent-task path; the completed-request branches are
unchanged. The server was rebuilt successfully afterward. The exact tested
source and binary hashes are saved as `01-timed-source.patch` and
`01-timed-binary-sha256.txt`; `01-source.patch` and `01-final-binary-sha256.txt`
describe the final source/build. No GPU runs were repeated after those guards.

Next resume step: test the final cancellation guards and one mixed
prompt/generation batch, multimodal callback, `n_cmpl > 1`, and explicit draft
checkpoint fallback before considering adoption. If a whole-request performance
claim is needed, use fixed depth or controller replay to hold the verify path
and output constant. Keep deeper target-export pruning as a separate change.

## Remaining export work

Every target tap is still exported by `llama_context::extract_layer_inputs()`
before `common_speculative_process()` runs. With five 5,120-wide float taps this
is 100 KiB per target row, followed by the original host packing and ring updates.
Pruning those exports needs a hint before target decode and correct mapping
through target ubatch row ordering, plus a policy for feature state at restored
prefixes. This experiment does not add that API or drop intermediate ring state.

## Rejected first version

The first implementation deferred all prompt rows and forced a rebuild even for
short prompts. Its seven-request comparisons passed on both model lines, but
code review found a resume hole: a short RAM-cache restore can contain valid
draft KV whose feature ring was never serialized. Replacing that KV with the
ring would change the short-context behavior. The final version keeps all chunks
touching positions below sink + window eager and preserves the original short
`apply_window()` return. Initial `wp-check-*` artifacts describe the rejected
version; final validation uses `wp-final-*`, with a short RAM restore after the
long requests added explicitly.
