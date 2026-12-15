---
name: metal-kernel-prescreen
description: Measure register spilling AND rank source-level codegen forms of a Metal kernel offline, without building llama.cpp or running the GPU. Use when tuning Metal kernel shapes (tile sizes, unroll factors, rows/columns per threadgroup), when iterating a kernel's inner-loop source form (indexing, pointer hoisting, operand types), or when a perf claim rests on register-pressure or instruction-count reasoning.
---

# Pre-screen Metal kernels for register spilling

Apple's offline Metal toolchain can translate a `.metallib` to native AGX machine code on
the host. The resulting binary records how many bytes per thread the kernel spills. That
turns "does this shape spill?" into a **0.12 s** question instead of a build plus a
~130 s server start plus a benchmark.

Use this to kill bad kernel shapes cheaply and to check register-pressure claims that
were never measured. Do NOT use it to predict speed - see "What this does not tell you".

Harness: `references/agx-spill-probe.py`, next to this SKILL.md - resolve the path
against this skill's directory (inside the fork it is also `perf/agx-spill-probe.py`,
a symlink). Background and the calibration that validated it:
`perf/toolchain-isa-probe.md` in the fork.

**Validated against ground truth, 2026-08-23.** The spill number comes from an undocumented
FlatBuffer field, so it was worth checking against the compiler itself. For
`kernel_mul_mv_ext_q4_0_f16_r1_4` at `nr0=4`, this probe predicts **32 bytes/thread**, and
the Metal compiler's own `Spilled bytes`, read back via the `metal-gpu-profile` skill, is
**32** - with 0 predicted and 0 reported at `nr0=2`. The field is the real thing. Where that
skill needs an Xcode install and a full GPU replay per run, this stays a 0.12 s offline answer, so prefer it and
escalate only when you need register counts or the instruction mix too.

Cross-checked again 2026-09-02 on the two families that had been unreachable: skinny SoA
mul_mm probes 0 spill (replay: 0, 52 registers) and the Turbo4 GQA6 flash-attention
probes 0 spill (replay: 0, 60 registers). Instruction COUNTS do not cross-check the same
way - see "What this does not tell you". The same sweep found the f16 flash-attention
kernel spilling **400 B/thread** at its production specialization; replay confirmed 400
exactly, and the fix (K-loop unroll 4 instead of full) is a 5-10% kernel win
(`perf/fa-f16-spill.md`). That is the fourth family the spill field has been validated
on. Probe every production kernel once; a spilling one was hiding in the pick for weeks.

## Prerequisites

Xcode 26.x with the Metal Toolchain installed (`applegpu-nt` and `metal-arch` live next
to `metal`; find them with `dirname $(xcrun --find metal)`). Step 2's compile command
assumes the working directory is a checkout of the llama.cpp fork; the probe itself
(step 3) runs on any metallib from anywhere.

## Step 1 - Get the host GPU arch. Do not guess it.

```sh
"$(dirname $(xcrun --find metal))/metal-arch"     # e.g. applegpu_g16s
```

Guessing from the marketing name is how this goes wrong: an M4 Pro is `applegpu_g16s`,
not `applegpu_g16p`. The `*p` archs are legacy and are not even valid targets for
macOS 26. `agx-spill-probe.py` calls `metal-arch` for you; pass `--arch` only to
cross-target another chip.

## Step 2 - Build a metallib

```sh
xcrun metal -c ggml/src/ggml-metal/ggml-metal.metal -o /tmp/x.air \
    -I ggml/src/ggml-metal -I ggml/src -DTURBO_USE_PAIR_LUT=1
xcrun metallib /tmp/x.air -o /tmp/x.metallib
```

~~Under Xcode 27 add `-mmacosx-version-min=26.0`: its `metal` emits AIR 2.9 and `applegpu-nt` targets 2.8 ("incompatible
module, module AIR version (2.9) is bigger than the one of the target (2.8)");~~ 2026-10-24: that error was the probe's
hardcoded `-platform_version macos 26.0` (the macOS-26 backend); `agx-spill-probe.py` now targets the running OS (27.0 ->
`libapplegpu-nt`, no version-min needed, AIR 2.9 fine) - and a 26 target translates kernels 1-3 instructions LONGER than the
runtime's binary on some kernels, so never prescreen against a target the runtime is not compiling for; the Metal Toolchain is a separate
`xcodebuild -downloadComponent MetalToolchain` (2026-09-18). Every Xcode.app update removes that component again (2026-10-24 Xcode 27.1; 2026-11-10 Xcode 27.2 -> Metal Toolchain 27B47, metal 32023.922, same text/spill on the two kernels checked and identical machine IR on five census kernels; 2026-12-15 Xcode 27.3 -> Metal Toolchain 27C47, metal 32023.928, the same result; an OS-only update does not remove it): check `xcrun metal --version` first; without the version-min flag the 27.1 toolchain fails with `image not loaded: object`. `-DTURBO_USE_PAIR_LUT=1` mirrors the runtime's preprocessor macro (`ggml-metal-device.m` sets it before
compiling the embedded source): without it the Turbo4 FA forms fail with "use of undeclared identifier
'turbo_pairs_4bit'" and no `.air` is written (2026-09-16, macOS 27 / Xcode 26.6). Check for other macros in
that file's `preprocessorMacros` block when a new define appears there.

About 7.6 s for the whole ggml shader file. This is the only slow step, and you pay it
once per source variant, not once per kernel.

## Step 3 - Probe

```sh
python3 references/agx-spill-probe.py /tmp/x.metallib kernel_mul_mv_q4_0_f32_nc3 \
    --cv 600=2 --cv 602=1 --cv 603=1 --cv 604=1
```

Function-constant options are typed and repeatable:

- `--cv IDX=VAL`: Metal `short` / `int16_t` (`ConstantShort`)
- `--cvi IDX=VAL`: Metal `int` / `int32_t` (`ConstantInt`)
- `--cvb IDX=VAL`: Metal `bool` (`ConstantBool`)

The option must match the Metal declaration; `applegpu-nt` rejects, for example, an i16
value for an int32 function constant. **You must supply every function constant the kernel
reads**, or translation fails with "cannot lower module with unresolved function constants".
Get the declared types from `ggml-metal.metal`, then get the indices and runtime values from
the pipeline getter in `ggml-metal-device.cpp`. For mul_mv nc that is
`ggml_metal_library_get_pipeline_mul_mv_nc`, which sets `FC_MUL_MV + 0/2/3/4` (base 600)
to short-typed nsg/ne12/r2/r3.

Function constants are specialized offline exactly as the Metal runtime specializes them
at pipeline creation, so the result reflects the real specialized kernel. Kernels behind
function constants are therefore in scope, including flash-attention shapes.

Output is code size (`text`), `spill` bytes per thread, and `via`: which applegpu-nt
route produced the binary. Zero spill means no spilling. `via=pkg` is the normal packaged
`.gpubin`; `via=stage` means the packager failed with "cannot find private metadata at
offset N" and the probe recovered the binary from `-stop-after translate` (see the
private-metadata section below - same native bytes). `--keep DIR` saves each native
binary as `DIR/<kernel>.gpubin` for `perf/agx-disasm.py`.

## Step 4 - Sweep a shape space in one compile

The fast way to map a design space is to instantiate the whole grid as extra kernels in
one source file, compile once, then probe each in 0.12 s:

```python
for R in range(1,9):
  for C in range(1,9):
    emit(f"kernel void probe_r{R}_c{C}(...) {{ my_impl<{R},{C}>(args, ...); }}")
```

Probe kernels can go anywhere in the file, including appended at EOF. ~~Appending at
end of file yields a metallib that `applegpu-nt` rejects with "cannot find private
metadata at offset N" for exactly the new functions; insert them inline instead.~~ That
was the packager bug described under "private metadata" below, and the probe now routes
around it (2026-09-02). Appended kernels simply show `via=stage`.

## Step 5 - Iterate codegen FORMS offline, not just shapes

This is the highest-value use of the pipeline, found 2026-08-27 (the width-4 parity
result, `perf/m4-width4-r4kp.md` in the fork): source-level FORM - how indexing,
pointers and operands are written - moved a kernel 21% where every schedule-level
lever (K-split, unroll, threadgroup packing) had measured +/-3%. The loop:

1. Write candidate variants in a STANDALONE .metal file with plain constant args
   (`constant int & ne00 [[buffer(3)]]` etc). You do not need the project's kargs
   struct to rank codegen - validated: a standalone probe body compiled
   byte-identical (3756 B) to the same body in-tree behind the real struct.
2. Compile + translate each variant (steps 2-3 above), read `text` size and spill.
3. For instruction-level detail, translate to a `.gpubin` with `applegpu-nt`
   (the probe's own `translate()` shows the invocation) and run the fork's
   `perf/agx-disasm.py --json` on it: exact per-instruction offsets, sizes and
   register pressure - no GPU, no mnemonics needed.
4. Compare **encoding-size histograms**, not just counts, to locate the changed region.
   On g16s the families (~6 B f32 FMA short forms, ~10 B compact wide-operand
   arithmetic, ~14 B device loads, ~12 B load-consumers/MMA lowering) are a search
   hint, not opcode identities (`perf/omlx-verify-m4-decode.md`; the iq4_xs table arms
   below, where the 14 B count ranked the forms wrong). For a mechanism claim join the
   final machine IR to the native boundaries and read memory operands, dependencies and
   control flow - `metal-gpu-profile` describes the join.
5. Transplant the winning form in-tree, check that the compiled structure survived
   (text identity to the standalone probe is the cheap check), then benchmark. Static
   text does NOT predict dynamic cost (see below) - the probe RANKS forms; the benchmark
   decides.

Forms measured to matter on AGX/g16s (each worth re-trying on any slow inner loop):

- **Signed-int indexing + per-row planar pointers hoisted out of the K loop**
  (`sp[block]` / `qp[p]` instead of recomputing `base + f(p)` byte offsets per row
  per iteration): -13% static instructions, **-21% measured time** on a q4_0 mv
  kernel. Per-iteration 64-bit address recomputation was both the instruction fat
  AND the load-consumer stall sites. This beat every schedule-level lever combined.
- **f16 sources fold into FMA operands for free; bf16 does not** (and an explicit
  `float(h)` cast does not block the fold). A scalar convert-per-element loop on
  bf16 cost a competitor kernel +16%.
- **Half-precision products** (`float(a_h * b_h)` accumulated in f32): ~-4 to -7%,
  but ONLY with enough independent accumulator chains - measured at width 5 the same
  form pays -6.7% on a 4-row body and INVERTS to +13.8% on the 2-row body
  (2026-08-28, `perf/m4-width5-crossover.md` in the fork). Do not apply it to
  low-row-count bodies on trend; benchmark the row-count pair. It changes rounding -
  a numerics decision, not a free lever - though where the incumbent route is
  `simdgroup_half8x8` MMA, the incumbent is already half-accumulate.
- **A tile does not beat an incumbent that already dequantizes once per weight; check
  what the incumbent IS before attributing a loss** (2026-09-04, `perf/ud-model.md` in the
  fork): the q4_0 skinny MMA tile generalized over the generic `dequantize_*` block
  functions (K-quants, iq4_xs) compiled with zero spill and ran 10-30% SLOWER per call.
  The first write-up blamed a per-column `mul_mv` that re-streams the weights 4x; the
  timing invocation's own stderr then showed the incumbent was the ext r1_4 family
  (dequant-once-reuse-per-column, nr0 rows/thread, f16y) - so the tile removed no
  redundant work and only added the threadgroup round trip plus a fatter dequant form.
  Read the pipeline names FIRST, then the fork's prior record for that kernel family
  (`results.md` had the K-quant ext ceiling on file), then explain the number.
- **A 16-entry lookup table belongs in a `constant` array, not in a lane-held register
  read with `simd_shuffle`** (2026-09-05, `perf/ud-model.md` step 6 in the fork): on the
  iq4_xs SoA kernel the constant table folds into the dequant chain (text 3240 B, 1.31x
  byte floor); the shuffle form doubles the text (6.6 KB) AND the time, losing to the
  incumbent it was meant to replace. The offline text size ranked it correctly before any
  GPU run.
- **A 16-entry `constant` table indexed per element is already in its best place; do not move it** (2026-09-18,
  `perf/w8-decomp-sep18.md` lever 2, seven arms on the iq4_xs width-8 tile): deleting the lookup outright is worth 4-9%
  of the call, and every exact replacement lost - the same 16 floats staged in threadgroup memory (flat to +1.8%: bank
  conflicts on a random gather), a byte-indexed 256-entry pair table with HALF the loads (+9..11% as `constant float2`,
  +2..4% as `constant half2`, +1..2% staged in threadgroup: the loss scales with the constant footprint, not the load
  count - form 3 had 32 fewer load instructions and -13% text), and an exact minimax quartic + `rint` (+10..17%: 320
  more 8 B instructions). The skill's "256-entry float2 table staged in threadgroup was -15%" (Turbo4 FA) was a win over
  a 2 KB CONSTANT table, i.e. over the losing form, not over a 64 B one. Prescreen text and 14 B counts ranked the arms
  by load count and got the order WRONG here; the deletion probe first, then time.
- **Decode a shared header once for the tiles that share it** (same day, lever 4): the skinny K-quant tile dequantizes
  two 16-element tiles of ONE superblock per K-step and decoded d/dmin/the 6-bit scale pair twice; a paired reader (one
  header decode, one `uint2` pack load and one `uint` plane load per tile pair) was -6..-8% per call on q4_K and q5_K,
  byte-identical (same expressions per tile), 0 spill, text -4.4/-6.6%. The prescreen ranked this one correctly.
- **Packed wide loads on a 2-byte-aligned block stream pay in the MMA tile and lose in the scalar ext reader** (same
  day, the q6_K lm_head): `sizeof(block_q6_K)` = 210, so upstream reads `ql`/`qh` as 16 ushort loads per tile; eight
  `packed_ushort4` loads per tile PAIR in the skinny tile were -10.7% per call (text -9%, 0 spill), the identical loads in
  the ext r1_4 reader +6% (it already spills 16 B; the wider live ranges cost more than the load count saved) and the
  ext shape knobs (nr0, nsg, nxpsg) found no better point. Prescreen the spill of the incumbent BEFORE porting a
  load-width win between kernel families: a register-bound reader takes stream levers only.
- **Do not write column streams as `half8 v[NC]` arrays indexed under `#pragma unroll`**
  (same day): templating a measured kernel on the column count with an array form changed
  the codegen - width-4 text shrank 3240 -> 2604, the width-5 instantiation ballooned to
  18-20 KB and the q5_K one started spilling 16 B. Explicit named streams (`v0..v4`, extra
  ones guarded by `if (NC > 3)`) reproduce the measured width-4 text byte-for-byte and give
  sane width-3/5 kernels. Text-size identity to the measured kernel is the cheap regression
  check for any template refactor of a tuned body.
  Reproduced 2026-09-08 on a fresh generic `float x[NC][8]` kernel (`exp/ud-remaining-quants`): w4 7.8 KB,
  w3 11.4 KB, w5 23.3 KB, and w6/7/8 spilled 208/240/272 B - the odd widths timed 7-19x slower than native.
  Probe every width of a templated column kernel before timing any of them. The fix was not tuning: porting
  the incumbent kq-SoA body (named streams, hoisted plane pointers, f16 activations) per format probed
  2.9-5.0 KB / 0 spill at every width and measured +12..+68% at width 4 where the array form had lost 2x.
- **A decode kernel's numerics are priced by a PAIRWISE decode-path KLD, not by the standard KLD and not by
  a sha** (2026-09-09, `perf/ud-remaining-quants.md` in the fork): `llama-perplexity --kl-divergence` scores
  2048-token batches, i.e. the prefill tiles - every KLD row before that date never ran an mv kernel. With
  `-b 4 -ub 4` the same positions go through the width-4 decode kernels (~25 min for 24 chunks); a base written
  the same way from the incumbent (`REF_EXTRA="-b 4 -ub 4"` in `run-quant-kld.sh`, kept at
  `kvquant-experiments/logits/kld-base-kld-pair-v1dec4-sep09.dat` for the UD pick) gives the kernel's own cost
  with the weights' quantization noise removed. Scale: q8_0 sits 0.0012 mean KLD from bf16; the four new
  UD-format kernels measured 5e-6 pairwise, the whole pick's decode path 2.6e-5 from its prefill path, the
  fork's native decode kernels 4.5e-4 from the pick's. Prove the arm's routing with a one-chunk `-v` run
  (pipeline-compile lines are DEBUG level and dropped at default verbosity); `--chunks` is ignored when a KL
  base file is given, so run the proof as plain perplexity.
- **Pre-rounding a per-block scale to half in the layout is free at e2e** where the
  product is already half: iq4_xs/q4_K/q5_K half-planar layouts were 7-11% faster per call
  than the exact d*int8 forms and moved no byte of a 600-token trajectory at any depth.
  Still record it as a numerics decision and keep the exact variant routable.
- Tile shape and K-split across simdgroups: single digits at best (~4.6% and ~1%
  respectively at width 4). Measure them AFTER the form is right.

One caution: the same-compiler assumption holds across frameworks. MLX
`mx.fast.metal_kernel` sources compile through the host's Metal compiler, so probing
a transliteration of a competitor's source form against yours is a valid controlled
comparison (respect any no-copying boundary - probe the FORM, not their code).

## Reading the numbers honestly

- **Always regression-check first.** The spill number comes from an unnamed field in an
  undocumented FlatBuffer. The harness locates it by vtable path (root field 0, subfield
  14) because the blob size varies with which fields are present. An earlier version read
  a fixed byte offset and silently reported false zeros for a whole variant family,
  producing a fake breakthrough. Before trusting a sweep, probe a kernel whose value you
  already know.
- **The metric is noisy near threshold.** Small values (16-48 bytes) sit at the edge and
  cells are not always monotonic - in one measured grid NR0=3 spilled 16 bytes at NC=2
  but zero at NC=3. Allocation and scheduling interact. Treat small numbers as "close to
  the limit", not as precise quantities.
- **Code size is not a substitute.** In the mul_mv nc sweep `text` grew smoothly across
  the whole range with no discontinuity at the shape where spilling starts. Only the
  spill field found it.
- **A translator failure shared by control and candidate is inconclusive.** If a
  known-good kernel and the experimental kernel both fail the same way, do not turn that
  into a spill, register-pressure, or codegen claim about the candidate. Reduce both to
  equivalent standalone probes; if that cannot be done, report the prescreen as
  unavailable and let uncaptured timing plus a survivor-only GPU profile decide.
- **"cannot find private metadata at offset N" is a bug in applegpu-nt's packaging step,
  and the probe routes around it (2026-09-02).** It blocked the skinny mul_mm and Turbo4
  flash-attention families for a week and was misread as a kernel property. Isolated
  with a four-kernel standalone file: specialization succeeds, translation succeeds
  (`-stop-after translate` emits the native Mach-O), only the final package step fails,
  and it fails by the function's position in the metallib's function list, not by
  anything in the kernel (reordering the same four kernels moves the failure with the
  position; in a fresh library only the first two functions package). For kernels that
  package fine, the stage output's native `__TEXT` bytes are byte-identical to the
  packaged `.gpubin`, so `via=stage` numbers are the same numbers. The exact packager
  rule (which original offsets it can map back) is not mapped; the workaround does not
  need it. If a run ever fails on BOTH routes, that is a real error again.

## What this does not tell you

- **Not a speed result by itself.** A spill count is a compile-time register fact. A kernel that stops spilling can
  still benchmark flat, especially if it is memory bound. Always confirm with a real
  benchmark. When it was validated on mul_mv nc the prediction held precisely - no
  measurable change at the shape where neither version spilled, +17.7% at the shape where
  the spill was removed - but the same run also showed the now-faster kernel still losing
  to the default path, so "stopped spilling" is not the same as "worth routing".
- **Not mnemonics.** ~~There is no AGX disassembly.~~ Since 2026-08-26 the fork's
  `perf/agx-disasm.py` decodes a `.gpubin` STRUCTURALLY - exact per-instruction
  offsets, sizes and register pressure (step 5 uses this) - but still no mnemonics:
  `metal-objdump --disassemble` registers the agx targets but ships no instruction
  printer, the translator plugin refuses `AIRNTEmitAssembly`, and the printer inside
  `libapplegpu-nt.dylib` exports no `LLVM*` symbols. The final machine IR (the lldb
  join, `metal-gpu-profile`) exposes operands and dependencies behind the numeric
  opcodes; use it for semantic claims. Size-family histograms locate a change; alone
  they do not say what the instructions are.
- **Offline instruction counts are not replay counts.** The host translator and the
  driver's runtime compiler are different builds. Measured 2026-09-02 on identical
  specializations: skinny SoA mul_mm decodes to 438 instructions offline vs 421 in the
  GPU replay; the Turbo4 GQA6 FA kernel 1,243 vs 992. Spill agreed (0/0) in both. Use
  offline counts to RANK forms against each other in the same run, never to quote a
  kernel's instruction count or compare against a profiled number.
- **Static counts are not dynamic cost.** A 2-row variant with R2-equivalent static
  text measured -21% because the saved instructions were IN the hot loop and attached
  to stall sites; conversely an unroll that cut dynamic instructions 15% measured
  slower because stalls rose. Rank offline, then benchmark, then (if the result
  surprises) attribute per-instruction with the `metal-gpu-profile` skill.
- **Flat registers + better static economy can hide a stall cliff.** Measured
  2026-08-28 (`perf/m4-width5-crossover.md` in the fork): widening a zero-spill mv
  kernel 5->6 columns IMPROVED per-column instruction count and LOWERED the register
  count (80->78), yet wall time rose 40% - the allocator held pressure flat by
  shortening the software-pipelining distance for next-iteration loads, and diffuse
  load-consumer stall went 10.5% -> 22.1%. Single-simdgroup scalar kernels hide
  latency only with register-bounded intra-thread ILP (~3 simdgroups/core inflight is
  a fleet constant - APS counter reads, `perf/aps-counters.md`, `perf/m4-width4-ilp.md`),
  so every added live load stream spends the same slack twice. The spill probe CANNOT
  see this; the final machine IR can (2026-10-29: a moved prefetch load's placement and
  the register copies it cost were read off the MIR before timing, section below). When
  live vector streams grow, read the compiled load placement, then benchmark and check
  the issue/stall pair before trusting any static ranking.
- **Not GPR counts or occupancy.** The plugin contains an AGX3 static performance model
  that reports `AvgGPRDynPressure` and `MeanOccupancyRequirement` into the (empty)
  `__GPU_STATS_MD` segment, but its options are unreachable: `-mllvm` only reaches the
  AIR-level stage and `-mtranslator` is a closed whitelist. `AGX3_TEMP_REG_LIMIT` is
  ignored by the offline tool (it is read by the in-driver runtime compiler only).

- **A small spill is a ranking, not a verdict (2026-10-25, `perf/fa-prefill-200k.md`).** The 32-row Turbo4
  prefill FA tile probed 48 B/thread at its production specialization (160 B with the register head)
  where every 16-row form probed 0 - and ran 7% faster per call at 98K and 5.6% at 8K, bitwise
  identical, the whole 200K prefill ubatch -5.3%. On a kernel whose time is K/V stream plus MMA
  the spill traffic hides; the owner's "we won't know until we try" was the right call. Use the
  spill number to rank forms of ONE tile and to catch the 400 B cliffs; a tile change that trades
  tens of bytes of spill for halving the dequant per query is timed, not refused.

## The benchmark arm must prove its own routing

A synthetic A/B is only as real as the kernel each arm actually ran, and env-gated
routes fail SILENTLY - a declined gate falls through to the default kernel and returns a
plausible number. Measured cost of this failure mode (2026-08-28, `perf/shortk-head.md`
in the fork): a `test-backend-ops` arm carrying `GGML_MV_REPACK=1` never engaged the SoA
kernel under test, because REPACK=1 only accepts weight buffers and test tensors are not
weights - the "A/B" compared the fallback against itself, measured FLAT, and a false
"all routes converge" mechanism was coined from it and briefly stood on record. Two
rules:

- In `test-backend-ops` runs, any repack-gated arm needs `GGML_MV_REPACK=2` (the
  test-buffer variant), not the production `=1`.
- Read the compiled pipeline name from the stderr OF THE TIMING INVOCATION ITSELF
  (`compiling pipeline: ... name = kernel_...`). An engagement check done as a separate
  run with "the same" env is exactly how the phantom slipped through; two arms that
  measure identical to the microsecond are a routing alarm, not a convergence finding.

The same lever then failed silently a SECOND way at the e2e level (same file): in-server
the tensor's first repack-eligible call arrived at a width outside the SoA set, cached
the di layout, and every later SoA-width call mismatched and fell back - a flat e2e that
was nearly recorded as "the win is absorbed by concurrent dispatch". The mixed-width
cache-conflict section below is not hypothetical; it fires on any tensor used at widths
on both sides of a layout decision (the lm_head: prompt-final logits at width 1, verify
at width 5). Before believing a flat e2e for a routed kernel, confirm the route engaged
IN THE SERVER RUN - a per-op profile of the target shape, or a temporary log on the
routing decision (note: ggml INFO logs are dropped at llama-server's default verbosity;
use `-lv 5`). Pipeline-compile lines cannot confirm this when the pipeline is shared
with other shapes.

## Persistent-layout correctness is a separate gate

When a kernel consumes a transformed persistent buffer, treat the byte layout as cache
identity. A cache keyed only by source address or tensor can silently return an incompatible
layout when the same weights are used at another batch width. If residency permits only one
copy per tensor, record the cached layout and fall back to the original weights on a mismatch;
never reinterpret the existing buffer and never replace a buffer still referenced by an
unretained command buffer.

Fixed-shape CPU-reference tests cannot expose this class of defect. Add a mixed-width
end-to-end control that reuses one loaded model, requires stable output/acceptance, and selects
an unaffected width in both A/B arms. Treat corrupted text, collapsed speculative acceptance,
or a moving control as a correctness/routing failure before accepting a speed result.

## When a shape spills, what to try

Look for live state that carries no data. Arrays of `device` pointers are the usual
offender: each is 2 GPRs, and a `ptr[NR0]` plus `ptr[NC]` pair can be a dozen registers
of pure address bookkeeping. Replacing them with one base pointer per operand plus
recomputed offsets removed the spill entirely at the mul_mv nc3 shape. Accumulators are
irreducible; addressing usually is not.

For M4 width-4 q4_0 work, screen accumulator banking before building. On `applegpu_g16s`,
the `mul_mv_ext` 2-row x 4-column f16-src1 shape stayed at zero spill with two independent
accumulator banks, while four banks spilled 272 bytes/thread (`nr0=2`, `nxpsg=8`, `nsg=2`).
This is a measured register-allocation boundary, not a speed result. Keep two banks as the
first performance candidate; do not benchmark the four-bank shape unless its live state is
reduced and the probe returns to zero.

## A tile's rows per threadgroup is not a lever on a small matmul: check T - work before sizing a grid (2026-11-10, `perf/op-interaction.md` section 4c)

A row that reads low against its kernel's ceiling (a 5120-row skinny matmul at 0.60-0.78 of X, 1.5-1.8 simdgroups in flight per
core) looks short of threadgroups. It is not. Its time is work at about the ceiling rate plus a fixed part per dispatch that
follows the chain length K (q4 `ffn_down` at width 8: 349 us = 273 of work + 76; ud q5_K: 512 = 332 + 180), and the ratio is
1 / (1 + fixed / work). Before proposing a tile shape for such a row:

- Compute `T - work` (`work = K*m / (1024*20*X)` us, X from the nine-kernel table in `kernel-perf-model.md`). If the gap is the
  fixed part, no shape with the same K order recovers it.
- A ladder that grows the grid by adding rows (`run-shape-ladder.sh` with s x the rows) measures the fixed part being diluted,
  not what a finer grid of the same rows would do. The probe that separates them is the re-cut: the same rows and the same K in
  twice the threadgroups. It has been built four times - `NR0=16`, 8 rows per simdgroup, `g16` (August, q4_0), and
  `GGML_MM_SKINNY_R16` on `exp/skinny-r16` (2026-11-10, the q4_0 SoA tile and the ud generic tile) - and was flat or slower every
  time (today: q4_0 1.07-1.13, ud 1.005-1.07), byte-identical. Do not build a fifth.
- What does touch the fixed part: a shorter chain (split-K: the summation order changes, a numerics decision), a second op in the
  same concurrency group (it pays only its saturated work), or one dispatch fewer (fusion).
- Freeze the forecast as two readings that disagree on the probe (here "work per core" 1.00 vs "threadgroups per core" 0.91) and
  name the rows that separate them before the first run; a single number cannot be refuted by the direction of its miss.

## Latency-chain scans: rows per simdgroup, and what the residue is (2026-09-06)

The GDN prefill scan (`perf/gdn-prefill-scan.md` in the fork) is the worked case for a kernel
whose per-token work is a dependent chain (exp, dot, `simd_sum`, fma, dot, `simd_sum`) on a
single row of state per simdgroup: 44 instructions per token at 74% issue / 22% stall, 10x its
byte floor, and the profile's stall sites were the reduction and the `exp`, not loads. The lever
is **NR consecutive rows per simdgroup** with the same expressions per row in the same order
(byte-identical by construction, verified by e2e sha): NR=4 interleaves four chains and shares the
token's loads, 27 instructions per row-token, 93% issue / 6% stall, -44% per call. NR=8 buys 2%
more for 2x the state registers. Three things the follow-ups taught:

- **Prefetching the next token's inputs LOST 8-10%** once the chains were interleaved: nothing
  waited on memory any more, and the second live copy of the inputs cost more than it hid (the
  width-5/6 "every added live load stream spends the slack twice" rule, again).
- **Per-iteration 64-bit pointer advances are 12 B ops at 4-8 issue units each.** With five
  advancing pointers they were 22% of the NR=4 loop. Attribute them cheaply: compile throwaway
  variants (delete the advances; delete the store branch) and diff the loop's size sequence
  (`agx-spill-probe.py --keep` + `agx-disasm.py --json`) - the block that disappears is the
  culprit. The signed-32-bit-offset form that fixed the mv kernels did NOT fix this one (+2.7%):
  the add moved from the loop tail into the load block. What would: strides as function constants
  (load immediates) plus a token loop unrolled by U, so the pointers advance once per U tokens.
- **Instructions that do not scale with the row count are per-token overhead** - the NR=1 vs
  NR=4 profile delta separates per-row from per-token cost without any disassembly.

## FA tile forms that paid, and the two that did not (2026-09-06, `perf/fa-long-context.md`)

- **Read the loop nesting before the profile: a tile reloaded per inner iteration is the cheapest
  win there is.** The transposed-Q FA kernel reloaded all 32 Q^T tiles from threadgroup memory for
  EVERY score tile (an outer `cc` loop over score tiles, Q loads inside it). Making `cc` the inner
  loop so one Q load feeds both score tiles (two accumulators, +2 registers) was -3.4% on the kernel
  with a SMALLER text (9832 vs 10416 B); holding the first 8 tiles in registers on top was -7..-8%
  prefill / -6..-10% decode. Same MMAs in the same k order per tile: byte-identical, sha-gated.
- **A register array indexed in a loop needs the loop fully unrolled, and full unroll is what spills**
  (400 B on this kernel once before, 96 B here). The form that fits is a fully unrolled HEAD over the
  register-held tiles plus the existing partially unrolled tail (`#pragma unroll 4`) over the rest.
  Sweep the head length: 8 tiles 16 B spill and -7%, 12 tiles 32 B and slower than 8, 16 tiles 48 B
  and ~1% better than 8. A 16 B near-threshold spill did not show in the timing; 32 B did.
- **Register-resident accumulators are not automatically a win**: keeping the FA O tiles in registers
  across the KV loop (rescale via `thread_elements`) measured flat to -1% - the threadgroup round trip
  overlapped the MMAs. Refuted and removed; do not rebuild it on trend.
- `simdgroup_matrix::thread_elements()` lane map on M4 Pro (`simdgroup_float8x8`, measured with
  `perf/probe-thread-elements.{metal,swift}` in the fork): both elements of a lane share a row,
  row = ((lane >> 1) & 3) + 4*(lane >> 4), columns 2*(lane & 1) + 4*((lane >> 3) & 1). Measure, do not
  assume - and pyobjc is not installed here; a 30-line Swift host is the way to run a probe kernel.
- Timing sweeps run as bash scripts: `env $E cmd` in the zsh tool shell does not word-split `$E`
  (three silent no-op sweeps in one session, each with plausible numbers and the wrong kernel name).
- **A form that wins at one problem size can invert at another - time the kernel at the extremes of
  the shape range before gating it** (2026-09-06): the FA QR form was -7..-10% at 8K-24K caches, -2% at
  48K and +15..+29% at 96K, where the 8-query threadgroup's full-cache stream makes the kernel
  K/V-stream-bound (5.5 -> 4.8 TFLOPS with no code change) and a 16-48 B per-chunk spill turns into
  DRAM traffic. The route is gated by cache length; the two e2e 96K pairs had shown a 2-3% loss that
  single 20-minute arms could not have separated from noise without the kernel table.
- **Scaling a tile: add simdgroups before adding registers** (2026-09-06, the FA 16-row query tile):
  at 4 simdgroups the doubled per-simdgroup work (4 score accumulators, 4 P tiles) spilled 32 B and
  lost 20-25% everywhere; at 8 simdgroups (one score tile, 4 output tiles per simdgroup) it spilled
  nothing at any register-head length and was -21% at a 96K cache. The per-simdgroup load-per-MMA
  ratio did not improve (K loads halve, Q^T loads double) - what the bigger tile buys is half the
  cache stream per query, so it pays only where that stream is the bound (> ~32K here) and costs 7% at
  8K. Gate by the size that sets the bound; the sweep across 8K/24K/48K/96K is the whole measurement.
- The kernel's shared-memory formula is the first thing to evaluate for a bigger tile: at Q = 16 and
  head 256 it lands on exactly the 32 KB threadgroup limit, which is why the tile was possible at all
  without moving the accumulator to registers.

## Register-direct A tiles on the skinny MMA tile: what the count predicts and what it does not (2026-09-30, `perf/skinny-direct-mma.md`)

The q4_0 SoA skinny tile (32 x 8 x 64, 2 simdgroups) had its A stage (dequant -> threadgroup `sa` -> barrier ->
`simdgroup_load`) replaced by dequantizing each 8x8 K-tile straight into `simdgroup_half8x8::thread_elements()` by the
measured lane map. Twenty-four standalone forms prescreened in one compile, all 0 spill; seven timed. Lessons:

- **The direct `half2` dequant costs the same per ELEMENT as the staged `half4` one** (4 instructions/element: two
  variable shifts, two masks, convert, arithmetic). Deleting the stores, loads and barriers alone was -22 of 367
  instructions per K-step. `fma(half2(nib), d, -8d)` (exact: -8d is a power-of-two scale, the fma rounds the exact
  (nib-8)*d once) folded the subtract and convert and made the pair 6 instead of 8. Every other spelling of the
  extraction (`extract_bits`, exponent-bias `0x6400 | nib`, 16-bit shift vectors, the `* 0x1001` trick) compiled to the
  same shifts and masks or worse - the compiler canonicalizes; 4 extraction instructions per pair is the floor from
  source.
- **Fewer instructions, slower: -46 static per K-step, +3..+7% per call** for the fma form while the B stage stayed
  staged (two barriers per K-step). The direct kernel issues its pack loads after the barrier and nothing hoists a device
  load across `threadgroup_barrier`; the staged kernel had prefetched the next slice's words before its MMAs. The only
  form that paid was the fully direct one (B read straight from `src1` into the B tile too: no threadgroup memory in the
  loop, no barriers): -5.5 / -3.4 / -1.5% on the three verify shapes at width 8, reproduced four times, from a 30%
  smaller hot loop (228 -> 159 rows). The profile explains the ratio: issue 82.6 -> 86.0, stall 17.4 -> 14.0, the load
  stall gone (5.1 -> 0.4) and the residual on the MMAs waiting for their operands (4.9 -> 8.5). Prescreen counts rank
  the A-side forms; the barrier structure decides whether the saving shows, and only the timing pair sees it.
- **Source order around `simdgroup_multiply_accumulate` is not a lever**: dequantizing 8 or 16 tiles ahead of their MMAs
  compiled to a byte-identical instruction stream (or a register renaming) of the per-tile form. Check with
  `agx-disasm.py --json` before timing a "live tiles" or "software pipelining" spelling - the scheduler already did it.
- **Explicit next-block prefetch in the direct form: +40 instructions per K-step and +5..+20% per call.** The compiler's
  own placement of the plain loads beats the staged kernel's prefetch pattern once the barriers are gone; the doubled
  live word set costs more than it hides. (The same rule as the GDN scan's prefetch loss.)
- **A 1 KB `constant half2[256]` pair table by runtime byte lost again** (+6..+13% here, vs +2..+4% on the iq4_xs tile
  2026-09-18), with the fewest instructions of every form (3-4 per pair) - the third time the constant-footprint rule
  beat the count; a threadgroup copy of the table lost the same way. Stop proposing byte-indexed pair tables for the
  skinny tile.
- **Geometry: one simdgroup per threadgroup owning 4 row tiles (15 instructions per MMA instead of 21, 0 spill) was
  +10..+28%; four simdgroups per 64-row threadgroup timed the same as two per 32.** Fewer resident simdgroups lose;
  more do not win. `dispatch_threadgroups` must take `nr0`/`nsg` from the pipeline for such arms, and a getter that
  changes the threadgroup memory layout (a double-buffered `sb`) must size `smem` for it - the fixture passed with the
  second buffer past the allocation, the compact `m=256,k=512` test shapes caught it. Run the small shapes too.
- Harness traps that bit again: `env $E cmd` under zsh tested the staged kernel seven times with plausible output (the
  gate script is bash now, `perf/run-skinny-direct-gate.sh`); `-p "m=[0-9]+,n=[678],"` matched five of the built-in
  eval cases because the width-6..8 projection shapes live in the perf list - the 18-case fixture
  `perf/skinny-soa-real-projections.ops` is the coverage.
- **The isolated per-call pair is not the in-graph per-call number (2026-09-30, later that day).** Profiled inside the
  round (`GGML_METAL_PROFILE=1`, one encoder per op, nothing overlapped) the direct tile kept -4% on the K=17408 ffn_down
  shape and LOST the -3.4 / -1.5% on every K=5120 shape (flat to +3% slower); the wall round moved by exactly the
  serialized delta (-0.5..-0.7 ms), so nothing was hidden under concurrency. `test-backend-ops perf` repeats one op on
  warm buffers; the round streams each weight once, cold. End a per-call campaign with the in-graph profiled ABAB
  (`perf/run-skinny-direct-ingraph.sh` pattern, `perf/metalprof-ab.py` to diff, ctl-vs-ctl for the floor) before quoting
  a per-call number as the lever's value or explaining its round shortfall by overlap.

## Quantized K/V tiles dequantized straight into the simdgroup matrix (2026-09-06, `perf/ud-model.md` step 16 B)

- **The lane map holds for `simdgroup_half8x8` too, in both directions** (`perf/probe-thread-elements-half.*`
  in the fork: load -> `thread_elements()` matches the f32 map; write via `thread_elements()` -> `simdgroup_store`
  round-trips exactly). Each lane owns two ADJACENT columns of one row, so any format whose byte holds two
  adjacent values (Turbo4 nibble pairs) dequantizes into the matrix registers with one byte load + one table
  lookup + the arithmetic per tile per lane - no threadgroup scratch, no barrier, no transposed load. The
  "quantized K/V branch, not optimized yet" of the batched FA kernel was doing scratch + barrier + transposed
  loads + an O round trip per key tile: same static size as the f16 kernel, 3.2x its dynamic instructions.
  The register form is -38..-45% per call and byte-identical (same arithmetic, same k order).
- **A 32 B spill can be free and an unroll not**: the register-resident V loop at unroll 2 spilled 32 B and
  beat the zero-spill unroll 1 by 5-10%; unroll 4 (16 B) another 3-5%; unroll 8 (64-112 B) not tried on the
  GPU. Prescreen ranks the spill, the timing pair decides - always time the unroll pair around the threshold.
- **A constant-memory table indexed by a runtime byte is a device load per lookup; staging it in threadgroup
  memory once per threadgroup** (2 KB for a 256-entry float2 table, in scratch the kernel no longer used) was
  -15% on the prefill form and -2..-4% at decode. A half table with one packed multiply saved only 1-4% more
  and changed the numerics - refuted; check the table's values are half-exact before assuming a half form is
  free (the Turbo4 centroids are not).
- `#pragma clang loop unroll_count(N)` accepts a template parameter, so unroll factors can be routed as
  kernel variants (one metallib, A/B by pipeline name) instead of rebuilt.
- **Fold a per-row scale out of a per-element dequant into the accumulator** (2026-09-06, `perf/ud-model.md`
  step 16 C): the Turbo4 block norm multiplied every dequantized element (2 FMUL + 2 cvt per tile per lane);
  applying it once per key tile to the score tile instead (one accumulator per block on the K side, the P
  tile's key columns on the V side) was another -11..-14% per call. It changes the rounding (the scale lands
  in float instead of in the half operand) - a numerics decision, KLD-priced a wash against q8_0 (since 2026-09-08 a bf16 as-trained reference exists, `perf/kld-bf16-reference.md`: q8_0 sits 0.0012 mean KLD from the model and the 99.9% column moves 5-17% between references, so a numerics form's tail claim needs the bf16 file AND the pairwise KLD against its byte-identical twin). Loop per block so the
  accumulator index is a compile-time constant: the dynamic register-array index spilled 1280 B.
- **Fewer, wider loads beat lane-cooperative shuffles for a per-lane byte stream** (2026-09-07, `perf/ud-model.md`
  step 16 D): replacing 8 single-byte loads per chunk with four 2-byte-aligned 8-byte loads (`packed_ushort4`)
  plus a shift/mask per byte was -6..-9% per call; loading one slice per lane and fetching each byte from
  its holder by `simd_shuffle` was +15..+25%. The offline text size ranked them the same way (14.4 KB vs
  19.8 KB against a 16.0 KB base) - a shuffle-heavy form ballooning the text is the tell, as with the
  iq4_xs table. Vector loads need their natural alignment in device memory (`ushort4` = 8, `uint4` = 16);
  the `packed_` types are how a 2-byte-aligned stream takes a wide load.

## Sizing a bigger FA decode tile: budget, then registers, then the prize (2026-09-30, `perf/fa-w8-gqa-tile.md` Form B)

The 48-row Turbo4 decode tile (the 24-row OR tile at Q = 48, one KV pass per KV head instead of two) was drawn and refuted
without a GPU launch, in this order:

- **The threadgroup-memory formula first, with the device limit next to it.** The OR layout `Q x (DK + 4C) + 16 x 32 x nsg`
  halves is exactly 32 KB at Q = 24 and 56 KB at Q = 48 against a 32 KB `maxThreadgroupMemoryLength`; enumerate the trims
  (C = 32, the K scratch cut to the table, nsg 16 -> needs C = 128) and name the item that cannot shrink (the Q^T staging,
  read per chunk). A form that misses the budget is over before the register question; still probe it, the register curve
  says whether a layout rewrite could ever pay.
- **The spill curve over the tile size, with the shipped tile as the calibration row**: 16-row 0 B, 24-row 48 B (the record),
  32-row 144 B, 48-row 336 B at qr 0 (`qtnw` class +32 B per row), ~96 B per 8 rows. One compile, 18 probes, 5 minutes.
- **Price the prize from the profile before building**: the two 24-row threadgroups per KV head already overlapped to 1.91x
  one tile (per-call pair at the real KV length), so the one-pass tile's ceiling was the duplicated dequant share (~13% of
  the call = ~5% of the round) - not worth a layout rewrite plus a 336 B spill.
- Probe mechanics for the FA family: pass FC 300-307 as `--cvb`, 320-325 as `--cvi`, and OMIT `bc_mask` (FC + 10 = 310):
  with it every FA kernel fails "cannot locate all required functions". The FA kernels package via the `stage` route;
  `--keep` works there. And the zsh trap again: a `CV="--cvb ..."` string expanded unquoted in the tool shell is ONE
  argument (the probe then reports the same "cannot locate" error) - run sweeps under `bash -c`.

## A default-off lever must leave the plain kernel's instruction stream identical (2026-10-05, exp/mm-token-scale)

The mul_mm per-token activation scale (`GGML_MM_TOKSCALE`) added a pass loop around the K loop. Gated by a
FUNCTION CONSTANT, the plain specialization still changed codegen (q8_0 tile 3506 -> 3494 B at bco=0, 4360 -> 4364 at
bco=1; f16 3148 -> 3146): function constants are resolved after AIR generation, so the loop's structure reaches the
backend even when its trip count specializes to 1. As a TEMPLATE parameter (`bool TSC = false`, separate `_tsc`
instantiations) it folds at AIR time - but only once the setup code was back in its original order and position
(statements moved into the loop scope still perturbed one variant with the template form).

- Check with instruction streams, not text size: equal `text` is not identity, and two `.gpubin`s of the same kernel
  differ in their Mach-O metadata. `references/plain-stream-identity.sh <dir>` translates the plain kernels from a
  `prod.metallib` and a candidate metallib in `<dir>` and compares the concatenated instruction bytes from
  `perf/agx-disasm.py --json` (edit the kernel list and FCs inside; it names the candidate `p7.metallib`).
- Every spelling of the lever's live state costs registers in the HOT loop even when the code that uses it is rare:
  rebuilding x/y in a redo pass kept the setup values live through the K loop; rewinding the pointers by the known
  per-step advance (y -= nsteps*NK, x -= nsteps*((2 + nl - 1)/nl) for nl <= 2) keeps them dead.

## Prefetch on the skinny q4_0 SoA tile lost a third time, with the forecast frozen first (2026-10-29, `exp/m4-skinny-prefetch` + `exp/m4-skinny-pingpong`)

Width-8 FFN gate/up (M=17408, K=5120, N=8, 2 simdgroups) as a standalone metallib, uncaptured GPU elapsed time in a
paired fresh-process harness with A/A and B/B controls (`exp/m4-measurement-harness`). Both forms probed 0 spill.

- **Two-slice prefetch** (a second pack/scale bank held across iterations): 54 -> 59 registers, +16 hot-loop
  instructions per K step, **+3.8% per call**, reproduced. **Earlier single-slice prefetch** (the next slice's fetch
  moved before the current slice's first barrier): 55 registers, +9 instructions, **+0.4..0.5%**, reproduced. The MIR
  showed the compiler kept the moved load early and paid with register copies - moving a load in the source is not a
  free schedule change. Same rule as the GDN scan's prefetch loss and the direct tile's explicit prefetch.
- A `#pragma unroll 2` hint compiled byte-identical to the unhinted kernel on both variants - a native no-op, not timed.
- The forecasts sealed before the first GPU run both lost: "half the footprint excess hidden" (-3.6%) rejected, and
  scaling the two-slice loss by 9/16 instructions (-2.1%) overpredicted the 0.4% loss. Neither a register count nor a
  hot-loop instruction count is a cost law on this tile.
- Same compiled code under a runtime address mask (tiny repeated window vs full weights): earlier prefetch costs 3.3%
  at the tiny window and 0.6..0.9% at full weights, two valid cohorts. Directional evidence that it hides something
  footprint-dependent which its copies then cancel; it does not name latency or a resource. Two-slice showed no such
  interaction. Explicit paired K steps removed the copies offline but raised the MIR register span 54 -> 86..91 (not timed).
- Measurement: the first calibration cohort failed its controls in four of five comparisons and one later cohort
  failed its null/order checks; both were kept and left unscored. A passing session qualification does not qualify
  every later comparison - keep the A/A and B/B arms contemporaneous.
- Evidence: `kvquant-experiments/results/m4-prefetch-*oct29/`; write-ups `perf/skinny-prefetch-results.md`
  (`exp/m4-skinny-prefetch` a338a2b23) and `perf/prefetch-window-results.md` (`exp/m4-skinny-pingpong` 542d1dfd6);
  the timing host `perf/metal-measurement.md` (`exp/m4-measurement-harness` 41d5ffa8b). Worktrees may be parked;
  the branches hold the files.

## Port costs per opcode on the M4 Pro, and the check every micro-benchmark needs (2026-10-30, `perf/kernel-perf-model.md` on `exp/kernel-perf-model`)

Measured with `perf/agx-latency` (Swift harness + MSL probes, one threadgroup = one core, 4-16 simdgroups): a core has four ports
chosen by simdgroup index; behind each port the pipes FP32, FP16 (+MMA), INT (+converts +bitfield), tile load, threadgroup store
and device load run concurrently and hide 76-100% of each other. Port time per 32-lane instruction: f32/f16 math, int add/and/
select, f32->half: 1 clock; **int<->float and int<->half converts, bitfield extract: 3.5-4 clocks** (a quarter-rate path);
MMA 8x8x8: 16 clocks (the matrix work runs on the FMA lanes - 7.8 TFLOPS is the FMA roof; the mul_mm tiles are at 97-99%);
tile load 4; 2-byte tg store 4. Design rules: converts and bit extracts are the expensive dequant instructions; FP16 math competes
with the MMAs while FP32 and integer work hides under them. Per-core DRAM stream 37 KB/us; the fleet's 9 KB/us/core is the chip share.
`perf/pipe-ceiling.py --skinny` turns a census join into per-pipe port time and a throughput ceiling (5 of 7 skinny kernels within 6%).

**Check the loop body before timing it** (`perf/agx-latency/mir-check.py <kernels.metal> <kernel>...`, the backend MIR per loop
block). Three probe families were not what their source said: four MMA accumulator chains with identical inputs folded into one
(the morning's MMA throughput was 4x too good and reopened the mm family for six hours); a shift/xor chain folded to 21 of 128
ops; `thread_elements()[0]` turned a 128-byte tile load into a 2-byte load; `float(half(v))` became one round op;
`simdgroup_barrier(mem_none)` fences are dropped and MMAs regrouped regardless of source order. Independent chains must differ
in their inputs; consume whole values; read the histogram.

- 2026-10-31 night (perf/kernel-perf-model.md "The skeleton in the harness"): **a harness replica of a kernel's loop beats probing the
  kernel itself.** perf/agx-latency/kernels.metal skel_* runs the skinny tile's k-step in 2-simdgroup threadgroups on the REAL grid
  and REAL threadgroup memory (`bench --tg 544 --threads 64 --smem 5184+pad`) with the real footprints (shared activations, contiguous
  weight stream) and lands within 5-10% of the real tile with and without the dequant; every part is then removable and
  `mir-check.py` says what the compiler kept. Deletion arms inside the real kernel need the same care: consume every element the
  deleted part produced (or 3/4 of the dequant goes with the stores) and keep the byte stream's SHAPE (arm 6 walked 32 rows per
  threadgroup and became DRAM-bound). Standalone opcode probes often cannot emit the kernel's opcode (the compiler rewrites the
  select, the fused f32-mul-to-half, the ushort extract): A/B the source form inside the real kernel and verify the swap with the
  translator before timing.
- 2026-10-31 later: **to make the compiler emit the kernel's opcode in a probe, match the kernel's TYPES, not its expression** - a
  device-loaded `ushort` gives the 16-bit immediate extract (17168), a `constant` table indexed by a register gives the invariant
  constant-space gather (13555); `ushort(d[t])` and arithmetic stand-ins get rewritten. Two prices this fixed in perf/agx-pipes.py:
  the immediate bfe 17165 is ~0.9 ns (2.33 is the register-offset form 17166) and 13555 is one issue slot + ~25 ns latency (its MIR
  text is `(invariant load ... addrspace 2)` - regexes wanting `(load` miss it). The simulator's MMA rule (nstream-sim --mma-fp32 8
  --mma-fp32-h 6: the MMA holds the FP32 pipe for most of its 10.6 ns) brought the six skinny ladders within 7% mean.
- 2026-11-01 evening (the line model, perf/kernel-perf-model.md "The batch-latency issue model"): **a miss model's phase is in the
  join, not in a knob** - the census join's device loads carry their base register and immediate offset; consecutive loads with one
  base and advancing offsets are slices of lines already in flight (the FA chunk's 16 K loads = one miss), a base change or a
  non-advancing offset is a new row, and narrow loads (`s16` norms, `<2 x s16>` scales, `<4 x s32>` mask) are header bytes or
  L2-resident and never open lines. A width-blind rule opened 28 of 44 loads and over-priced the stream; the width-filtered one opens
  9. Print the miss count beside the time whenever a miss rule changes.
- 2026-11-01 afternoon (the stream probe, perf/kernel-perf-model.md "The miss rule, reconciled and probed"): **a load probe must
  copy the kernel's load SHAPE, not its byte count** - the Turbo4 tile's load instruction reads 8 rows with four lanes per row on the
  same 8-byte slice (~9 lines); one-row-per-lane (33 lines) read 5x the unit cost and piled up on shared lines. Three codegen traps on
  the way: `ulong` loads merge into 16-byte loads (use `packed_ushort4` = the tile's `<4 x s16> align 2`), a runtime modulo for a ring
  is ~130 ALU ops per iteration (power-of-two mask), and a tiny shared ring makes every simdgroup hit the same lines. **A simulator
  knob that fits every arm within 2% can still be the wrong mechanism**: the 4 ns per-load unit rule fit both residencies and six
  arms; the probe measured 1.6 ns, and the cost is exposed latency in the load->extract->MMA chain (~30 ns per load from SLC). Keep
  such a rule labelled as a fit and measure the unit it names before building on it. The reconciliation first (no GPU) told which
  probe to build: the per-site stall at the load consumers was 37 ns against a 770 ns stream cost, so the probe had to carry the
  consumer chain, not just the loads.
- 2026-11-01 (the barrier probe, perf/kernel-perf-model.md "The barrier probe"): **a micro-probe's residency is a measurement, not a
  dispatch parameter** - 20 threadgroups on the 20-core M4 Pro put two on one core in most grid shapes (18 fill, the 19th doubles the
  time; 2-sg threadgroups step at 37, 1-sg at 55), while an 80-threadgroup kernel uses all 20 in strict rounds: check the step with a
  threadgroup-count ladder on the pipe-bound form before reading any "one per core" row, and run one-per-core rows at 18. Two
  compiler traps for barrier probes: adjacent barriers with no threadgroup-memory op between them are merged (mir-check shows one
  fence where the source has four - put a scalar tg store per segment), and a float accumulator tile does not load as a half tile.
  A CPU gap between command buffers is not a placement test (the clock drops in the gap; the slope method needs a warm clock). The
  finding itself: threadgroup_barrier = 32 ns at 1-2 per port, no drain, no wait for device loads, a late simdgroup costs only its
  extra work; a kernel's measured per-barrier cost above 32 is arrival skew (model it with per-stream random misses, not a cost).
- 2026-10-31 night (FA decode, perf/kernel-perf-model.md "FA decode"): **a new kernel family can emit MMA opcodes the pipe map has never
  seen** - the FA tile's PV multiply (float score tile x half register pair) is opcode 2868, a register-pair form is 2864; both were
  priced as f32 adds and the simulator was 28% short. Before trusting a simulator number on a new family, count the MMAs the
  source has against the MMAs the join counts (fa-chunk-join.py prints both; mir-check.py's MMA class now holds 2884/860/2868/2864)
  - a shortfall is an unpriced opcode, not a hardware finding. A kernel with inner loops needs the whole outer iteration in the
  simulator (perf/fa-chunk-join.py expands one chunk from the per-block executed counts; the hot-block rule took one inner loop) and
  a kernel with threadgroup barriers needs them synced (nstream-sim --tg N). Deletion arms that fill a matrix with a CONSTANT let
  the compiler fold the MMAs that consume it (the FA arm 1 lost 93 QK MMAs with its tile loads): keep deleted operands
  runtime-valued (probe 8: the tiles loaded once and reused). The matrix pipe is not pipelined (a dependent MMA pair costs what an
  independent pair costs: mma_qk_chain2 probe), so reordering MMAs inside a chain cannot pay - forecast 'no gain', measured -0.3%.

## Micro-probe construction and reading, learned 2026-11-01 evening (fa-decode-model, `perf/kernel-perf-model.md` "the one-per-port residual taken apart")

- **Check the compiled loop before timing, every time** (`mir-check.py` + a position dump of the loop block): the compiler
  (a) deleted whole loops whose tail read a tile the form never loaded (UB), (b) composed affine filler chains (`fma(h, a, b)`,
  `(u >> 3) ^ k`) into a handful of ops - use `fma(x, x, b)` and `(u ^ k) + (u >> 5)`, (c) hoisted an MMA to sit right after its tile
  load whatever the source order, (d) forwarded a stored tile to the following load of the same address when no barrier sat between
  (the load vanished), (e) narrowed an 8x8 tile load to a 2-byte load when only `thread_elements()[0]` was used. The opcode in the
  MIR is the probe's identity, not the source.
- **Filler chains: four or more independent, and check the register pattern.** Two alternating chains were latency-bound at 2/port
  (132.8 vs 119.4 ns for the same body with four chains), identical at one simdgroup.
- **Freeze the forecast as the simulator's own number on the probe's MIR** (`mir2join.py` + `nstream-sim.py`) next to a hand model;
  write it to the results file before the first GPU run. The scorers `perf/probe-rule-score.py` (every probe + the FA bodies) and
  `perf/skinny-rule-score.py` (the six skinny ladders) take one rule string, so a candidate rule is judged on everything at once:
  a rule that fixes the FA body and breaks the skinny ladders is a fit, not a mechanism.
- **The profiler charges a wait to the instruction AFTER the one that waited** (`fa-wait-vs-stall.py --shift 1`): a load, its
  consumer at 0 ns, the next instruction with the stall. Any per-producer stall attribution without the shift is off by one site.
- **A deletion arm with the body intact beats one that removes work**: `GGML_METAL_PROBE_RES=1` (the runtime-compile probe hook: branch
  `exp/fa-decode-model` eb8495914 only, not on prod) wraps the K/V key index to a
  128-key window (one AND added) and priced the stream at 5.5% / 12.9% where the no-stream arm had folded 100 MMAs away with it.
- zsh does not word-split `$VAR` in a command line: run multi-argument loops under `bash -c` or `bash <<'BASH'`; macOS bash has no
  associative arrays (`declare -A`) - use python for tables.

## Heterogeneous-stream and residency probes, learned 2026-11-01 night (the MMA port-hold ladder)

- **Run every unit rule at 3 and 4 per port before believing it.** The 'MMA holds the port' rule fit 1 and 2 per port and failed by
  filler class at 3-4 (`--threads 384 / 512` on the one-TG-per-core bench geometry). A rule that fits only the residencies it was fit
  at is a fit, not a mechanism.
- **Do the desk check before the probe**: counts x unit costs x streams against the measured ladder says whether the contradiction is
  in the hardware or only in the simulator (here: four of six skinny tiles beat the strict sum, so the hardware).
- **Heterogeneous kernels are bimodal across dispatches.** The simdgroup -> port placement is a per-dispatch state; the (sg & 4) split
  gives one-plus-one per port in only some dispatches (4 of 20). bench reports min-of-reps, which lands on either mode: sample single
  dispatches (`--reps 1 --n N,N`, 20 times) and read the modes. The fast mode is the overlap measurement, the slow mode is 'two MMA
  streams on one port'. Homogeneous probes are immune; a real kernel with heterogeneous phases across simdgroups is not.
- **Class-neutral consumers**: consume probe loads with FP32 adds (one issue slot each at every residency, never hidden under an MMA),
  never with half->float converts (the core-wide convert unit saturates at 12-16 streams).
- **Fixed per-slot addresses for memory fillers.** `((i + k) & 7)` rings let the compiler merge loads k and k+8 (16 requested, 9 kept);
  `fr + k * 64` with a 16-slot ring per `(sg % 6)` region (6 x 4 KB fits the 26208 B smem) keeps every load. mir-check every time.
- **An INT-only stream is the INT pipe's rate, an MMA + INT differential is not**: dense INT beside MMAs read 0.72-0.77 per op because
  part of it hid under the MMAs; INT-only streams at 2-4 per port issue one op per 0.87-0.93 ns. Price pipes from single-class streams.
- **FP16 does not dual-issue**: FP16-only and FP32-only streams are identical (one instruction per 0.63-0.65 ns per port at 2-4
  streams); a sub-slot FP16 reading beside MMAs is FP16 hiding under the MMA, not a second issue slot.
- **Use the deletion ladder as the in-situ check of a rule**: the sim's full-tile error can be small while its deletion delta is 3x the
  measured one (arm 4: -12% hw, -38% sim) - cancelling errors. Score deletion ratios, not only totals.
- `MIR_CHECK_DIR=... rm -rf` before a partial re-check deletes the other probes' MIR; re-run mir-check for the whole family or never rm.
- zsh again: `$K` with a space-separated kernel list is one argument; `bash -c` or a heredoc.
- **Core-wide vs per-port is one comparison**: time a single-class ring at 1 sg (`--tg 1 --threads 32`) and at one per port (`--tg 18 --threads 128`,
  four streams per core). Equal = per port; 4x = a core-wide unit. Converts and the immediate bit-field extract 17165 are core-wide (one per clock
  for the whole core); adds, xors, shifts, FP32, FP16 are per port at one per clock. Dense dequant bodies are bounded by that unit before the port.
- **Rings of 8 independent accumulators** (`a_k = a_k OP a_{k+1}`) measure a class's issue rate without chain latency; xor rings fold (linear over
  GF(2): 128 -> 75 kept), add rings do not. mir-check the count.
- **Heterogeneous fillers must be light** (filler loop alone well under the MMA stream's 58 ns): a 16-step convert-heavy filler alone equals two
  MMA streams, so the placement modes coincide and 20 dispatches say nothing. 8 steps separated them (fast mode 2 of 20).
- **Pipe held vs stream stalled are different rules** (the store-forwarding shape again): dependent fma chains cannot tell them apart, mixed bodies
  can. Test a hold rule on a body whose held-class ops are consumed late (`--fp32-queue`).
- **Lines, not bytes.** A load or store costs the 128-B lines its 32 lanes touch on a core-wide line path (loads ~2.2 lines/ns, stores ~3.1), not the
  bytes it moves: a 2-byte store at 16-B lane stride is 4 lines, a half4 at 64-B stride 16. The MIR shows the width, never the stride: take strided
  footprints from the source. The compiler narrows a wide load whose other components are unused (uint4 -> s32), so consume every component.
- **Store probes need an address ring and a loop-carried value.** Same-address stores are combined before they cost anything (16 stores in 13 ns at
  four per port); a store loop with no other side effect is deleted; overlapping ring slots re-create the same-address case at high residency.
- **Loops without MMAs can lose the hot-block pick**: mir2join takes the largest block, and a 15-25-instruction store loop loses to the prologue.
  Check the chosen block's instruction count against mir-check, use `--block`.
- **Every opcode in a body gets a class before the body is scored**: 17168 (bfe from a 16-bit source) and 17195 (16-bit shift) were 'INT per port' in
  the table and are core-wide; a ring with the exact MIR operand shape (half-register source: `as_type<ushort2>(x)[0]`) is how an opcode gets its probe.
- **Score the real kernel with its barriers** (`--tg N`): the skinny scorer ran barrier-free for a week; at three per port the two barriers are 5% of the k-step.
- **Check the pipeline name before timing a form**: `type_a=q4_0_soa` at width 8 runs `kernel_mul_mm_skinny_q4_0_soa_f32`, not
  `kernel_mul_mm_skinny_q4_0_f32`; the first ladder of the bit-trick form timed an untouched kernel (flat, void). test-backend-ops `test` prints
  the pipeline per case; `perf` may not.
- **Translate the real kernel with its runtime function constants** (`agx-nt-opt.py mir ... --cv 702=1 --cv 708=2 --cv 713=0 --cv 714=0` for the
  skinny tiles: ne12, bsplit, probe, regpad; base FC_MUL_MM = 700) and build the whole-loop join by marking every loop block executed
  (mir2join marks one; the skinny loop is a dequant block plus an MMA block). Compare opcode counts between forms over the whole kernel.
- **A unit's busy share is not its criticality.** Freeing 52 of a k-step's core-wide ops moved the time 2% where the simulator said 12-14%.
  Before building a form on a unit-share argument, price it with a deletion that only touches that unit, or accept the build as that probe.
- **Software pipelining inside one stream needs the compiler's cooperation**: moving the dequant into the MMA block (FORM 3) produced loads, 16
  contiguous MMAs, then the dequant - the same clusters in a new order, +8% at the ceiling. mir-check the MMA positions in the block before timing
  an "interleaved" form; `simdgroup_barrier(mem_none)` does not pin the schedule.
- **Read the profiler's issue share as a sum test**: issue table = 90% of the wall at three per port means the streams' table costs add with no
  overlap; the stall column then names what is exposed inside that sum, not what sets the ceiling.

## Pricing and building a split-K form of a small-row matmul (2026-11-10, `perf/splitk-single-op.md`; the kernel is on `exp/splitk-single-op` only, parked 2026-11-11 for the next lineage change)

A matmul that runs alone in its concurrency group pays a fixed part per dispatch that follows its chain length K
(`perf/op-interaction.md` section 4c). Splitting K shortens the chain. What was learned building it:

1. **Price it before writing a kernel: run the existing kernel on `(m*s, K/s)`** (`perf/run-shape-ladder.sh`, the
   `GGML_TEST_MM_SHAPES` hook). Same weight bytes, `s` times the threadgroups, chains `s` times shorter. On the M4 Pro this
   stand-in was the built kernel's time within 0.01-0.03 on q4_0, q4_K, q5_K and iq4_xs SoA rows. It saturates at 8 slices
   (16 add nothing).
2. **Put the slice in the grid, not in the threadgroup.** `tgpig.y = tile*KS + slice`, the base threadgroup unchanged, partial
   tiles to a scratch after dst, a second dispatch behind a barrier sums them in slice order: 0.82-0.88 per call. `KS` pairs of
   simdgroups inside one threadgroup (64 x KS threads, KS x the staging) was 0.97 / 1.04 / 1.25 at 2 / 4 / 8 on a
   160-threadgroup grid: the scheduler places threadgroups, and a KS-fold one is one long unit. That form only paid on a grid
   that does not fill the cores (the October k/v rows, 32 threadgroups).
3. **The combine is nearly free, the barrier is not.** A float4-per-thread sum over 40960 outputs costs 0-4 us behind a
   barrier in the same encoder. But a barrier inside an op ends its concurrency group: on a row that shares its group it cost
   +35 us per group. Route by shape to the rows that run alone, and decide the route from the op alone (the allocation hook
   that reserves the scratch and the encode must agree).
4. **Add the form under a function constant with a `_v` default** (`is_function_constant_defined(..) ? .. : 1`) so the
   unsplit pipeline does not set it and folds to the old code; prove it with seeded dumps of the whole MUL_MAT suite against the
   previous binary's (1676 of 1676 per line here).
5. **It is a numerics change: gate and report it as one.** Slices cut on the format's block (64 for q4_0 SoA, 256 for the
   K-quants - K = 17408 takes 4, not 8). Pairwise decode KLD at `-b 8 -ub 8` against the unsplit tile with a self arm for the
   floor (7e-6 / 1.3e-5 mean here). The text forks, so a recorded pick trace cannot pair it (the replay runs 0 desync on a
   different text); controller arms fork run to run. Speed evidence = the pinned-width round, the controller's own per-width
   cost line (`spec-ev: ... cost [..]`: only the routed widths move), and the arms whose text happens to hold.
   **The pairwise number is the size of the move, not its sign - run the paired bf16 step before reporting, not when asked.**
   Both arms' logits written with `--kl-divergence-base` at the routed width (24 chunks, to match the reference), then
   `perf/kld-fisher.py bf16.dat unsplit.dat split.dat --out rows.npz` and `perf/kld-paired.py rows.npz` (the per-position
   difference: mean with its sem, the same without the worst chunk, the sign split, top-token discordants). ~45 min for both lines; here +1.8e-5 +- 2.1e-5 (q4) and +6.1e-5 +-
   7.5e-5 (ud, one position of chunk 6 = the whole mean; -1.3e-5 without it) = indistinguishable. "Neither summation order is
   the more exact one" is an argument; the first report carried it in place of this run. An independent perturbation of
   pairwise size e raises the expected distance from a third point by e's own KL, so a tilt of that size is not a sign either.
6. **Scale the round gain by the share of rounds that run the routed widths.** -3..-4% of the width-8 round was +0.8..0.9% at
   the picks on the standard prompt (wide rounds 18-26% of round time) and ~0.3% on a prompt where the controller rarely
   goes wide. Read `k hist` and the cost line before quoting a pick-level number for any width-6..8 lever.

## Widening a tuned tile to more columns: read the incumbent's route first, and aim for bitwise identity to it (2026-11-12, `perf/ud-skinny-n16.md`)

The ud line had no matmul tile for 9..16 columns. A 16-column form of the generic skinny tile took the pinned width-16 round
from 348.6 to 216 ms, bitwise identical. What carried over as method:

1. **Find what runs at the width today before sizing anything** (the pipeline getter and the route conditions, then the
   pipeline name in a `test` run). Here it was the 64x32 prefill tile with the bounds-checked store: MMA work for 32 columns to
   produce 9..16, behind a cast and a concurrency reset per op. The waste was the route, as with the wide attention the day before
   (`perf/fa-w16-gqa.md`); a census row that reads 2.4x its narrower call is a route question first.
2. **Two MMA tiles of different shape can be bitwise identical.** Half x half products into float accumulators, 8-K MMA steps in
   ascending K, the same dequant function under the same function constants, activations rounded through half: the per-element
   arithmetic does not depend on the tile, and not on the operand order either (the mul_mm tile computes B x A, the skinny tile
   A x B; 1852 of 1852 seeded dumps). So on a line whose mul_mm tile accumulates in float, a skinny tile at a new width is class
   BI, not a numerics change. It is NOT so where the mul_mm tile accumulates in half (the q4 line's `GGML_MM_ACC_HALF`). Check
   which accumulator the incumbent uses before promising either.
3. **Write the wider form as its own template**, not as a column parameter on the tuned kernel: the tuned kernels' source stays
   untouched, and "flag off = prod" is then a dump comparison instead of an instruction-stream audit. When the eval list grew,
   compare the old binary's dumps with the new flag-off set as a multiset of content hashes (indices shift).
4. **The pipeline getter owns every lever constant.** Reuse it with a flag (base name, `nr1`, `smem`) so the new tile inherits
   the pair readers and scale forms; switch off, in the getter, the forms the new template does not implement (a staged table,
   a float-product variant, split-K) instead of trusting the env not to carry them.
5. **Identity cases need the shapes the route can meet**: every column count of the range, a tail row count below one tile, a
   row count below one simdgroup (48), the block formats beside the stored ones, and folded batches (`nr = {3,1}` with n = 4
   = 12 columns). A form `test-backend-ops` cannot reach (the f16 twin as the B source) is covered only end to end: pin the
   depth, compare the sha, and grep the server log at `-lv 5` for the `_hb=1` pipeline.
6. **Multi-sequence graphs at the new width need the slot budget lifted** (`LLAMA_SPEC_SLOT_BUDGET=16`, pinned depth 3 or 4 at
   three slots = 12 or 15 columns): the standard multi-slot gate runs 6 columns and never reaches a 9..16 route. PASS = the same
   sha per slot with the flag off and on.
7. **A per-call forecast from a sibling kernel's ratio was pessimistic, and the in-graph gain beat the isolated one**: q4's
   width-16 / width-8 ratio (1.5-1.7) forecast 0.63-0.72 per call, ud measured 0.57-0.64 (its heavier dequant amortizes over
   twice the columns), and the round lost 4 ms more than the matmul rows did because the incumbent's casts and resets went too.
   When the incumbent carries per-op side dispatches, say so in the forecast.
8. Harness facts: the full `MUL_MAT` eval suite is 13 minutes per arm under a pick env (run identity pairs detached);
   `test-backend-ops perf` prints no pipeline name; in a `test` log the compile lines are not next to their case (stdout is
   block-buffered into the file, stderr is not) - count pipelines, do not attribute them by position. And the census join needs
   every always-set function constant defaulted in `agx-cost-dataset.py` (`'hb': 0` was missing: the 8-column tile still
   matched, the 16-column one read "profile does not match this binary" on all ten rows).

## Pricing a multi-stream policy: measure the window in which every stream generates (2026-11-13, `perf/ud-skinny-n16.md`)

A kernel that makes a wider verify cheap is worth what the scheduler does with it, and the two obvious multi-stream numbers both
mislead. Tokens over the phase wall is set by the slowest stream; the sum of per-stream t/s includes each stream's tail with fewer
slots generating. On the first slot-budget table they disagreed by 19 points at four slots.

- Use the window from the first token of the last stream to start to the last token of the first to finish, and count every
  stream's tokens inside it (`slot-mix-driver.py` writes it as `steady`). Report the per-stream rates inside the same window:
  a deeper shared verify moves time from the streams that accept little to the ones that accept a lot (+13..+35% against -10%).
- Keep the streams the same length (a prompt that stops early ends the window; put it last so only the widest arm runs it).
- Run the pinned-depth ladder beside the controller arms. When the controller reads far below the pinned arm of the same verify
  depth, the policy and the controller disagree somewhere: here a budget cap of 4 against verify widths {3,7} drafted tokens that
  were never verified and read -14% where the pinned depth read +12%.
- These arms repeat to the token here (same accepted counts and texts across reps), so a second rep buys nothing; spend the
  time on another slot count.

