# Turbo4 attention: arithmetic accuracy versus model fidelity (2026-09-08)

Subsequent owner decision: adopt `=7` for Q4_0, retain `=9` for UD, and run no new benchmarks now. Recorded in prod's `perf/pick.sh` and `perf/q4-fa-folded-pick.md`; only the manifest and adoption notes changed. The experimental float kernels below are not adopted. Statements below that prod was unchanged describe the completed test phase before this decision.

Experiment branch `exp/turbo4-fa-accuracy`, based on prod `16c3c84a6`. Neither production
checkout nor either pick manifest is changed. M4 Pro, macOS 26.6.2 (25G83), Apple Metal
compiler 32023.883. Release build with the embedded Metal library, pair LUT and 4-mag
LUT enabled by the runtime on this device.

## Question and answer

The held experiment is **norm folding**, `GGML_FA_TR=6`, and its wide-load version `=7`
(`qtnw` / `qtnw16`; `ud-model.md` step 16 C/D). Current production uses `=9`
(`qtl4w` / `qt16w`), which preserves the previous arithmetic. This is a Turbo4 **KV-cache
attention** change, not a Q4_0 weight-matmul change. It applies to both the uniform Q4_0
and UD weight files when they use Turbo4 KV. It does not affect their F16 draft cache.

The original accuracy hypothesis needs qualifying. Folding avoids rounding the product
of a norm and centroid into half, but the existing folded kernel instead rounds the
centroid itself into half. Those are different error sources; neither dominates on
every input. In real activations the held form improves some layers and worsens others.
Its measured speed advantage remains a valid reason to choose it for Q4_0; it is not
evidence of a universally more accurate calculation.

An experimental **float-centroid** form removes both of those half-rounding choices.
It is substantially closer to exact attention on the *same quantized cache*, but is
slower than `=7`. Staging the float table and reducing V unrolling (`=12`) brings it
close to the production kernel's isolated timing. These are arithmetic-accuracy results,
not evidence of better language-task accuracy or closer decoding to the trained BF16 model.
The UD fidelity decision is still open; there is no basis here to spend its fidelity budget.

## Reference and coverage

`turbo4-fa-accuracy.cpp` executes the actual ggml Metal FLASH_ATTN_EXT operation and compares
its output with FP64 CPU attention (Accelerate double GEMMs, stable double softmax).
The reference decodes the very same Turbo4 bytes using the canonical float centroids,
promoted to double and multiplied by the stored half norm in double. It does **not** use
the GPU's half dequantization or the backend CPU attention implementation as its oracle.
The actual float attention scale and half mask are retained. The query and cache are in
the rotated attention domain; the graph's surrounding Hadamard transforms are outside
this operation. Relative L2 is `||output-reference||2 / ||reference||2`.

Synthetic suite: 53 deterministic cases, D=128/256, GQA=4/6, query widths 3–8, 32 and 512,
cache lengths 512, 8448, 32768 and 98304. Regimes cover normal, sharp attention, small K,
small/large V and independently varying block norms over 12 powers of two. Three seeds
cover the six short-cache regimes. Most queries are rounded to half *before both paths*
to isolate K/V arithmetic; three cases retain original float queries, exposing the shared
query-conversion error. Large-query cases check rows 0, middle and last, all heads;
widths <=8 check every output. A coarse 2% relative-L2 guard is a bug gate, not the claim
of numerical improvement: the measured errors below are much smaller.

Real fixtures: the actual Q, packed Turbo4 K/V and mask from layers 3, 31 and 63 of each
weight model, with the line's unchanged manifest, DFlash depth 3, 102400-cell Turbo4 context,
and `benchprompt.txt` (8288 prompt tokens). These retain the original float Q. Q4 has 18
fixtures, 12 on the changed batched route and six unchanged width-1/2 controls. UD has 18,
15 affected (including three width-3 cases) and three unchanged width-2 controls.
Fixtures are captured on the baseline trajectory, then held identical across variants;
this is not a free-running model-fidelity comparison. The capture timings are meaningless
as speed measurements because capture synchronizes the graph.

## Measurements

### Existing `=7` versus production `=9`

All 53 synthetic cases pass under both. For ordinary cases, `=7` wins 7/23 and its median
error ratio is 1.038. For sharp-attention cases it wins 17/17, median ratio 0.703.
For the four wide-block-norm cases the median ratio is 1.596, ranging 0.358–2.699.
Thus the result depends on the inputs, not just on the nominal precision of the norm multiply.

Captured width-4 decode, relative L2 error (not percent):

| Weights / layer | Production `=9` | Held `=7` | Float centroids |
|---|---:|---:|---:|
| Q4_0 / 3 | 0.0001667 | 0.0001843 | 0.0000536 |
| Q4_0 / 31 | 0.0004141 | 0.0002849 | 0.0001221 |
| Q4_0 / 63 | 0.0001021 | 0.0001313 | 0.0000318 |
| UD / 3 | 0.0001426 | 0.0001831 | 0.0000660 |
| UD / 31 | 0.0003884 | 0.0002368 | 0.0001199 |
| UD / 63 | 0.0001089 | 0.0001304 | 0.0000320 |

Across all affected captured cases, `=7` wins 7/12 on Q4 and 8/15 on UD. In particular,
it worsens two of three captured width-4 layers on **both** model lines. These few layers
and one prompt are not a representative language-model quality benchmark.

### New float-centroid forms

Experimental flags (all opt-in, no pick changes):

| Flag | Q8-tile centroid table | V-loop unroll | Purpose/status |
|---|---|---:|---|
| 10 | constant float | 4 | initial accurate reference candidate |
| 11 | threadgroup float | 1 | tested, slower |
| 12 | threadgroup float | 2 | best tested float-centroid candidate |
| 13 | threadgroup float | 4 | offline probe only; not validated/adopted |

All four use the same constant-float, V-unroll-2 Q16 specialization. Q remains half-staged;
K/V matrices use float operands and norm folding. This is not a full-F32 attention path.

`=10`, `=11` and `=12` each pass all 53 synthetic cases. With half-exact queries, float
centroids reduce the isolated error by hundreds of times in typical cases; the common
float-to-half query conversion becomes the limiting error on original float Q. Do not
translate the isolated improvement into an equivalent model-level accuracy claim.

The first Q4 real-fixture pass used `=10`, the UD pass used `=12`: float centroids improve
12/12 affected Q4 cases (error 0.144–0.333 times production) and 15/15 affected UD cases
(0.156–0.485 times production). All vector-route controls are unchanged. All three main
arms (`=9`, `=7`, `=12`) also pass **41/41 Turbo4 backend correctness cases**, covering
the target and draft geometries, multi-stream and the server's interleaved cache layout.

Final recheck: restored the server's actual head-interleaved cache layout in the oracle
(`ns10=ns20=8`, confirmed in the same process's pipeline logs) instead of packing the
fixtures head-major (`=2`). All three arms pass 18/18 fixtures on **each** model line.
Every reported error metric is unchanged by the layout restoration; Q4's `=12` also
reproduces the earlier `=10` error metrics exactly. Thus the final candidate `=12` has
the stated improvement on **all 27 affected real-activation cases**, with nine unchanged
vector-route controls. The synthetic suite remains head-major to retain both layouts.

### Isolated timing

Fresh processes, actual pipeline names logged in the timing process, uncaptured,
mirrored order `9 7 11 12 12 11 7 9`. Mean microseconds per operation, D256, four KV heads,
GQA6, mask present, both cache types Turbo4, production dispatch flags:

| Cache / query width | Production 9 | Held 7 | Float/staged 11 | Float/staged 12 |
|---|---:|---:|---:|---:|
| 8448 / 4 | 260.82 | 241.57 | 281.25 | 253.17 |
| 98304 / 4 | 2964.07 | 2759.36 | 3393.66 | 2940.56 |
| 8448 / 512 | 22582.38 | 20348.02 | 22439.33 | 21796.94 |
| 98304 / 512 | 256392.38 | 253157.25 | 260055.12 | 260783.25 |

`=7` saves about 7% of width-4 attention time in this sweep. This is **not** 7% faster
whole-model decoding. `=12` is near baseline speed, not consistently faster; at width 4
it costs about 5–7% more than `=7`. The Q16 implementation is identical for 11 and 12,
so differences between those prefill rows are run variation, not an unroll win.
An earlier independent 9/7/10 mirrored sweep also covered width 5 and cache 24576;
the initial float-constant candidate was slower than production. See raw logs.

Offline prescreen at D256, Q8, GQA6, nwg8: float-constant/unroll4 had 144 spill bytes;
staged/unroll1 and staged/unroll2 had zero; staged/unroll4 had 64. These compiler metadata
measurements guided the two runtime tests; neither code size nor zero spill is speed proof.

Headless hardware profiles on the same 8448/width-4 microbenchmark confirm the prescreen:
both `=7` and `=12` use 96 temporary registers, with **32 versus zero spilled bytes**.
Per-dispatch dynamic instructions are 7,499,520 versus 7,672,704 (+2.3% for the float form);
the measured stall fraction of issue+stall rises from 28.6% to 30.5%. The new form can
remove a rounding error and eliminate spills without becoming faster than `=7`.
These profiles explain the measured tradeoff; they are not substituted for uncaptured
timing. Both replays have positive APS counter payloads (36/37 entries); the per-instruction
decoded execution totals match their binary totals. Traces, raw profiles, compiler stats
and decoded tables are retained at `kvquant-experiments/profiles/turbo4-accuracy-sep08/`.
Use `bash perf/run-turbo4-fa-accuracy-profile.sh` with a fresh `OUT` to reproduce.

The benchmark, prescreen and profiling skills governed the experiment: FP64/correctness
checks before ranking, route proof in each timing process, mirrored uncaptured timings,
real-model checks, and hardware profiling only after the candidate was narrowed down.

### Actual Q4_0 server check

Six fresh, unprofiled servers in order `9 7 12 12 7 9`, each using the unchanged Q4_0
manifest except for the explicit FA flag override: the stored uniform Q4_0 SoA model,
F16 draft cache, Turbo4 target cache, 102400 context, DFlash depth 3, one slot. Each request
has the same 8288-token prompt, 128 generated tokens, temperature zero and no prompt-cache
reuse. Route logs confirm the server's head-interleaved `ns10=ns20=8` pipelines.

| Form | Decode tokens/s, two runs | Mean cold-request prefill | Output SHA256 prefix |
|---|---:|---:|---|
| Production 9 | 26.476 / 26.537 | 60.458 s | `b4c1649e4730` |
| Held 7 | 27.168 / 27.210 | 60.243 s | `8b7541095f23` |
| Float/staged 12 | 26.435 / 26.406 | 60.461 s | `4f29233d0b2b` |

Every arm reproduced its own full output hash on the repeat; the three hashes differ.
The held form is **2.57% faster** by mean tokens/s on this request. The float form is
0.32% slower than production, effectively a tie at this measurement depth. Neither
number establishes a broad workload gain. Acceptance differs (`78/143`, `79/140`,
`78/144` respectively), so tokens/s includes changed text and speculation work, not just
FA kernel time. Prefill includes first-request pipeline setup; this is not a warmed
steady-state prefill comparison. No UD default or UD end-to-end speed claim is made.

Decision: Q4_0 `=7` remains reasonable **for speed**, with explicit output lineage change;
the old blanket accuracy argument is withdrawn. The new `=12` is the more defensible
arithmetic-accuracy option if near-production speed is acceptable. Neither local oracle
nor an output hash decides trained-model fidelity. Leave the UD decision for the deferred
decode-fidelity measurement, and leave both production picks untouched during this experiment.

## Reproduction and artifacts

Build: `cmake --build build --target test-backend-ops llama-server llama-bench -j8`.
Each accuracy-driver invocation compiles its standalone reference executable. GPU runs
must execute where the Metal device is visible (the restricted sandbox cannot enumerate it).

```sh
ARMS='9 7 10 11 12' OUT=/tmp/turbo4-accuracy-recheck bash perf/run-turbo4-fa-accuracy.sh
LINE=q4 OUT=/tmp/turbo4-q4-fixtures bash perf/run-turbo4-fa-fixtures.sh
ARMS='9 7 12' OUT=/tmp/turbo4-q4-check bash perf/run-turbo4-fa-accuracy.sh --fixtures /tmp/turbo4-q4-fixtures/fa-*.bin
ARMS='9 7 12 12 7 9' OUT=/tmp/turbo4-speed-recheck bash perf/run-turbo4-fa-compare.sh
ARMS='9 7 12 12 7 9' NPRED=128 OUT=/tmp/turbo4-server-recheck bash perf/run-turbo4-fa-server-compare.sh
```

Durable raw artifacts under `/Users/troff/play/kvquant-experiments/results/`:

- `turbo4-accuracy-sep08/`: initial 53-case 9/7 comparison.
- `turbo4-accuracy-sep08-f32/`: 53-case float-constant 10 comparison.
- `turbo4-accuracy-staged-sep08/`: 53-case 11/12 results and backend 9/7/12 tests.
- `turbo4-accuracy-timing-sep08/`: initial six-arm 9/7/10 timing sweep.
- `turbo4-timing-staged-sep08/`: eight-arm 9/7/11/12 timing sweep.
- `turbo4-fixtures-sep08-{q4,ud}/`: 216 MB per line of reusable FA fixtures, completion,
  capture logs and indices. Incidental generic graph raw dumps were deleted; they are
  reproducible by recapture, not needed by this oracle. Capture now bypasses them.
- `turbo4-accuracy-{q4,ud}-fixtures-sep08/`: FP64 results on captured activations.
- `turbo4-accuracy-{q4,ud}-interleaved-sep08/`: final 9/7/12 fixture rechecks in the
  production server's cache layout; same accuracy results.
- `turbo4-server-accuracy-sep08-q4/`: balanced unprofiled server checks.
- `turbo4-fixture-smoke-sep08/` and `turbo4-fixture-smoke-accuracy-sep08/`: final rebuilt
  fixture-only capture smoke check (short prompt, four generated tokens): 4.8 MB total,
  no generic raw tensor payloads, and 12/12 new fixtures pass on each of 9/7/12.

The new scripts refuse occupied ports and stop only their own server PID. All new kernel
forms remain experimental on this branch. Neither setting is being silently enabled in prod.
Final build, shell syntax checks and `git diff --check` pass. Prod remains clean.
