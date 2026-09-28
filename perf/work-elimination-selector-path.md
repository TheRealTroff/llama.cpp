# DFlash selected-path selector (2026-09-28)

Experiment branch `exp/dflash-selector-path`, based independently on production
`a2d50249f6cda8f31d2d48093891e476c8918e17`. Default-off flag:
`DFLASH_SELECTOR_PATH=1`. The production manifest is unchanged.

Status: **validated experimental candidate; marginal/uncertain end-to-end benefit**.
The fused selector is byte-exact on consumed Metal score rows in the focused tests
and passes both production lines' fixed-depth, request-switching, and mixed-batch
checks. Its isolated graph is 41-58% faster, but three whole-generation comparisons
are effectively flat (0.02-0.20% lower time). The fourth has a 0.91% lower mean with
substantial baseline drift. Preserve this branch for later combination or transport
work; these measurements do not justify enabling it in the production manifest.

## Implementation and contract

The full-vocabulary TOP_K(16), unary gather, hidden projection, and first-position
selector score graph are unchanged. The new `DFLASH_SELECT` operation follows the
greedy predecessor path for positions 2 onward. It directly dequantizes the Q4_0
selector tables, conditions only the chosen predecessor, evaluates all 16 successor
candidates, chooses the first maximum, and advances to the next position. One
32-thread Metal threadgroup owns each independent sequence.

The output keeps the existing 5120-float row transport. All 16 candidate IDs are
retained. The selected score row is repeated 16 times so the existing CPU walk,
confidence calculation, and draft tracing continue to work. Unused lattice rows
intentionally differ; `DFLASH_TRACE`'s whole-lattice hash therefore changes.
`DFLASH_SELECTOR_AUDIT=1` hashes exactly the consumed score rows and prints selected
IDs for meaningful baseline comparison. The existing CPU confidence calculation
continues to use unit-temperature maximum softmax probability on greedy requests.

A positive-temperature drafting sequence disables the path operation for the whole
batch, preserving the existing lattice distributions and RNG consumption. The mode
is set before every drafter decode and participates in `llm_graph_params::allow_reuse`.
Rank/top-k/type/width or MM routing overrides outside the tested contract fall back
to the old graph. Anchor-head pruning and compact transport are outside this branch.

## Arithmetic and executed work

The original first-position score uses
`kernel_mul_mv_f32_f32_4_nsg=2_ne12=1_r2=1_r3=1`; that graph remains intact.
The original later-position score uses
`kernel_mul_mm_f32_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_soa=0`.
It converts both F32 operands to half and accumulates with F32 SIMD-group MMA.
A replacement F32 scalar dot would change that contract.

The new `kernel_dflash_select_q4_0` calls the same `dequantize_q4_0<float4x4>`
helper as GET_ROWS, preserves F32 predecessor conditioning, converts both operands
to half, then uses the same `mb * ma` orientation and successive K=8 reductions.
Two 8x8 accumulator tiles cover 16 successors; the selected predecessor is repeated
across the MMA tile's eight rows. The original 64x32 padded tile executes 32 MMA
operations per K=8 slice across four SIMD groups; the new tile executes two.
At rank 256 this is 1024 -> 64 SIMD-group MMA calls per later position. The
logical scores decrease 256 -> 16, but the new kernel still calculates eight
duplicate predecessor rows internally. This is a source-level work count, not a
hardware instruction-throughput or wall-time claim.

The branch also removes later-position GET_ROWS/intermediate F32 conditioning,
repeat/add, concat and pad dispatches. Padding bytes are still written; compact
readback has not been implemented. CPU support is a half-input scalar reference,
not a claim of byte identity with the original CPU F32 lattice arithmetic.

## Reproduction

Build matches the production configuration: Release, embedded Metal, Metal NDEBUG
OFF, tests ON, MTMD OFF, CURL OFF. Binary and source fingerprints and raw evidence
are in `/Users/troff/play/kvquant-experiments/results/work-elimination-20260928/`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_METAL_NDEBUG=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_CURL=OFF
cmake --build build --target llama-server test-dflash-selector -j 10
GGML_METAL_LOG_LEVEL=2 build/bin/test-dflash-selector
# Under pick_env q4 and ud, repeat the same correctness test.
for arm in base path path base; do
  build/bin/test-dflash-selector --perf "$arm" --width 8 --blocks 1
done
# Repeat width 4 and blocks 3. Each invocation is a fresh process.
LINE=q4 ARM=1 DEPTH=7 NPRED=96 DFLASH_SELECTOR_AUDIT=1 \
  DFLASH_CONF_LOG=1 GGML_METAL_LOG_LEVEL=2 LV=5 perf/run-selector-check.sh
perf/run-selector-validation.sh
perf/run-selector-ab.sh
python3 perf/summarize-selector.py --require-all
```

The custom operator test compares every consumed baseline Metal score bit, candidate
ID, selected index, and confidence sum. It also checks the CPU half-input reference
with a stated tolerance. Widths 4/8, one/three sequences, four random seeds and all-tie
inputs yield 20 cases per invocation. The test fails when MTL0 is unavailable rather
than reporting a skipped pass.

The microbenchmark starts from precomputed first-position scores and omits the
unchanged full-vocabulary top-k/head/hidden work. Tables have 128 synthetic rows;
its repeated-input cache behavior is not a production table-bandwidth measurement.
Each arm warms 10 graphs then measures 1000 synchronous graph executions, uncaptured.
`65` and `173` baseline graph nodes include views; these are not dispatch counts.

## Results

All evidence below is under
`/Users/troff/play/kvquant-experiments/results/work-elimination-20260928/`.
`selector-summary.json` contains the full hashes, raw timing values and comparisons.
`perf/summarize-selector.py --require-all` asserts all eight completed correctness
pairs, four balanced timing groups and two adaptive A-B-A groups; missing audits or differing tokens/counts
fail rather than silently producing a partial successful-looking summary.

### Correctness and route proof

`selector-op-final-{q4,ud}.log`: 20/20 tests passed under each manifest environment.
Every consumed score word, selected candidate/index, confidence-sum word, all
replicated score rows, anchor zeroes and padding zeroes matched their expected
values. The CPU half-input reference tolerance is `3e-5 * (1 + abs(reference))`;
observed maximum error was zero in these fixtures. Tie cases select the first
candidate. Three-block cases check independent paths and block offsets. These are
actual MTL0 computations, not skipped backend tests.

The operator logs prove the old F32 MM route above for one and three blocks and the
new `kernel_dflash_select_q4_0` route. Real-model logs in
`selector-check-*-d*-*.server.log` prove the distinct first-position MV and later
MM routes. Both production environments have the same F32 selector arithmetic;
q4's `GGML_MM_ACC_HALF=1` does not turn this F32 MM instance into a half accumulator.
The shared drafter's selector tables are Q4_0, with 248320 vocabulary rows; the
hidden projection is also Q4_0. No F16/SoA table assumption is used.

Full production chat prompt: 8299 prompt tokens, 96 output tokens, seed 12345,
fresh server per arm, fixed draft depths 3 and 7 (actual widths 4 and 8).

| Line / depth | Audited rounds per arm | Drafted / accepted | Output token SHA256 prefix |
| --- | ---: | ---: | --- |
| q4 / 3 | 30 | 90 / 64 | f1c3a85ec4a17c29 |
| q4 / 7 | 24 | 168 / 70 | f1c3a85ec4a17c29 |
| ud / 3 | 31 | 91 / 64 | f4c061f647d04f52 |
| ud / 7 | 25 | 173 / 69 | f4c061f647d04f52 |

All four pairs have identical token arrays, text, predicted/drafted/accepted counts,
consumed-score bit hashes, selected draft IDs, and logged confidence/margin strings.
The real-model score comparison uses the audit hash of every consumed F32 word;
the focused test directly compares the words. Confidence logs have the existing
four/three-decimal precision; the focused test additionally checks sum bits.

`selector-switch-{q4,ud}-d3-{0,1}.*` contains three requests in each server with
temperatures `0, 0.7, 0`, 907 prompt tokens and 48 output tokens per request.
Candidate mode logs are exactly `1,0,1`, proving graph eligibility changed on each
transition. All outputs, counts, score audits and confidence logs match baseline:
52 audited rounds for q4 and 55 for UD across the three requests.

`selector-mixed-{q4,ud}-d3-{0,1}.*` contains simultaneous greedy/heated requests
pinned to slots 0/1, with two server slots. Decode traces include actual shared
two-sequence width-4 batches. The candidate run never enables the path mode or
compiles its kernel; it takes the conservative whole-batch lattice fallback.
Both requests' outputs, counts, audits and confidence logs match: 32 audited rows
on q4, 38 on UD. This is not merely concurrent requests that happened to serialize.

An earlier unpinned q4 mixed rerun did fail output comparison while neither arm
used the new kernel. LRU assignment swapped greedy/heated slot IDs between arms,
changing sampled-path behavior. Those failed artifacts remain in
`selector-unpinned-mixed/`; they are excluded from passing comparisons. Explicit
slot assignment was then added to the harness and both lines/arms rerun. This
avoids claiming the unpinned failure was a pass or a selector numerical difference.

Current production adaptive controller smoke: `selector-adaptive-{q4,ud}-*.{json,server.log}`
and `selector-adaptive-summary.json`. A-B-A fresh servers, 907 prompt tokens, 300
generated tokens, `ADAPTIVE=1`, seed 12345, score/confidence logging enabled. Both
depths 3 and 7 occurred, and all three runs on each line matched token/text arrays,
consumed-score audits, selected IDs, logged confidences and acceptance counts.
q4: 94 rounds, 294 drafted / 205 accepted, token hash `7e1e207e7e39fc3a...`;
UD: 96 rounds, 324 / 203, hash `458bfaddadb7395f...`. This short smoke is not a
general adaptive-controller stability claim or additional timing evidence. It can
be reproduced with `ADAPTIVE=1 DEPTH=7 NPRED=300`, `PROMPT=perf/prompts/quickprompt-3000.txt`,
`DFLASH_SELECTOR_AUDIT=1 DFLASH_CONF_LOG=1 LV=5`, and `ARM=0,1,0` sequentially through
`perf/run-selector-check.sh`, using tags matching the artifact names.

### Balanced uncaptured timings

Fresh-process ABBA, 10 warmups and 1000 synchronous graph executions per arm:

| Width / blocks | Baseline mean (us) | Path mean (us) | Time change |
| --- | ---: | ---: | ---: |
| 4 / 1 | 245.093 | 144.463 | -41.06% |
| 4 / 3 | 241.515 | 141.106 | -41.57% |
| 8 / 1 | 384.797 | 182.096 | -52.68% |
| 8 / 3 | 414.619 | 175.508 | -57.67% |

Raw logs: `selector-micro-w*-b*-{1-base,2-path,3-path,4-base}.log`.
This is the selected portion of the graph with hot 128-row synthetic tables, not
full drafter latency or production table-bandwidth evidence.

Real-model ABBA: separate fresh server per arm, production `pick.sh` environment,
907-token chat prompt, 300 generated tokens, fixed depths, one slot. No capture,
pipeline/audit/confidence logging, or concurrent GPU job was active. All four runs
within each row had identical token hashes and drafted/accepted counts.

| Line / depth | A1, B1, B2, A2 generation time (ms) | A mean -> B mean (ms) | Time change |
| --- | --- | --- | ---: |
| q4 / 3 | 8558.185, 8549.862, 8559.423, 8562.461 | 8560.323 -> 8554.643 | -0.066% |
| q4 / 7 | 8861.761, 8840.206, 8856.641, 8870.571 | 8866.166 -> 8848.424 | -0.200% |
| ud / 3 | 10523.965, 10531.336, 10515.157, 10526.663 | 10525.314 -> 10523.247 | -0.020% |
| ud / 7 | 13053.243, 12868.700, 12865.935, 12916.892 | 12985.068 -> 12867.318 | -0.907% |

For UD depth 7, A1 -> A2 fell 1.05%; B's mean is only 0.38% below closing A2.
Treat this as modest, uncertain whole-generation evidence. The other three cases
are effectively flat at this sample size. No further sweeps were used to improve
the reported number. Raw `spec-prof` mean `draft_call` times decrease from
9.837 -> 9.789 ms (q4/3), 13.145 -> 12.932 ms (q4/7), 12.392 -> 12.334 ms (ud/3),
and 16.602 -> 16.361 ms (ud/7), consistent with a small localized saving.
These per-round counters cover more than the selector and are not kernel timings.

### Compiler/profile evidence

Final standalone g16s prescreen: 3740 code bytes, zero ordinary per-thread spill
bytes (`selector-prescreen.log`). This is not speed evidence. The offline compiler
required the downloaded Xcode 27 Metal Toolchain and a writable module cache.

Final-kernel capture/replay: `selector-capture-w8.gputrace`, `selector-profile/`,
`selector-profile-stats.txt`, `selector-profile-instructions.txt`. Replay reports
48 temporary and 28 uniform registers; ordinary spilled bytes 0, **thread-invariant
spilled bytes 32**. It reports 398 static instructions (ALU 280, FP32 59, FP16 4,
INT32 49, INT16 39, branches 15, device loads/stores 15/4). Its threadgroup-memory
counter is zero despite explicit threadgroup arrays in source; do not interpret
that field as no shared-memory use. Captured timing was not used for speed claims.

### Source and build provenance

Build host: Apple M4 Pro, macOS 27.0. `selector-metadata.json` records base, branch,
host and CMake values. `selector-source.patch` preserves tracked and new files;
`selector-source-sha256.txt` fingerprints that snapshot and the source file set.

Two small review fixes preceded final timing: padding is now cleared without
overwriting score/ID addresses, eliminating a potential cross-lane device-store
ordering dependency; the test now checks every anchor/padding zero. Also, ARGSORT's
original backend support behavior was restored after catching a switch-case
placement error. The latter host-only support fix does not change any shader or
the route on this M4. Both final environment operator gates passed after it.

The final shader-body microbenchmarks and full-prompt/switch checks precede only
that host capability fix; their binary manifest is
`selector-pre-argsort-binary-sha256.txt`. Final operator gates, profile, pinned mixed
checks and whole-generation timings use `selector-binary-sha256.txt`:

```
llama-server       11144799bf02fcb1815acc6a005d9b12005800d77340241def81b4fc956dc187
libggml-metal     ab8b9efef2956e2e870ad7f1fe54fe779ba94eb525624356e8062ca6c60c1c2b
test-dflash       2a705e8f2b62a584e2a95e118a0c77ef876347ba8167a47834d0bdf27efd9d3d
```

All other library hashes are in that manifest. Earlier pre-clear artifacts are
retained under `selector-preclear/` and are not final-kernel timing evidence.
`selector-final-build.log` covers the store fix;
`selector-capability-build.log` covers the final host capability fix.

## Limits and resumption

Byte-level baseline equivalence is established for the consumed Metal rows on this
M4 with the default routing thresholds. The CPU reference preserves half-input
arithmetic as a reference, not the old CPU lattice's F32 arithmetic. Other GPUs,
types/ranks/top-k, custom routing overrides, NaN/overflow cases, and long-context
quality distributions were not broadly tested. The shape/type/routing guard falls
back where specified. Heated requests use the old graph, not a new GPU sampler.

The selector still writes/transports 5120 floats per position, computes exact
full-vocabulary top16, and retains first-position calculation and anchor-head work.
It is not the complete compact fused proposal. No production manifest changes,
integration with the two preceding experiments, or cross-branch speedup claims
are included.

Resume from `exp/dflash-selector-path` in a fresh linked worktree after it is parked.
Rebuild and run the focused test first. A useful next stage is compact readback,
after auditing all hardcoded nextn allocation/extraction/indexing at embedding
width 5120. Combining anchor-head pruning must reconcile position/row indexing in
`build_post_sampling`; this branch intentionally does not implement that change.
Retain the old first-position MV route and half-input MMA ordering until new
numerical gates explicitly justify another arithmetic class.
