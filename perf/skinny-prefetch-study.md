# M4 Pro skinny prefetch prediction study, October 29, 2026

Branch `exp/m4-skinny-prefetch`, based on prod `22ca4a4db`. Target: `kernel_mul_mm_skinny_q4_0_soa_f32`, M=17408, K=5120, N=8, B split=2, zero register padding. The intended optimization prefetches two 64-element K slices ahead instead of one, preserving the quantized values, MMA order, output and threadgroup allocation. A second live pack/scale bank is its resource cost. Its compiled survival and cost must be inspected before any candidate GPU execution.

## Before calibration

Reuse the qualified v2 host and library byte-for-byte for calibration. Requalify in this session. Keep the same paired, shared-output, two-dispatch measurement unit, frozen randomization, eight process repetitions, null controls and order/output diagnostics. The metric is complete command-buffer GPU elapsed time, not instruction latency. All earlier footprint observations are prior information; remeasurement is replication/calibration.

Calibration comparisons:

- Two-block window versus full weights, with no additional threadgroup allocation.
- No padding versus +8192 and +16384 bytes, separately at two-block and full windows.

Each comparison includes contemporaneous A/A and B/B controls. The window kernel is the previously verified diagnostic, not a useful model-matmul replacement. Allocation sensitivity does not measure actual resident groups. The new candidate itself is the unmeasured intervention reserved for the prediction test.

## Competing candidate forecasts

Declare the model rules before calibration, then freeze numerical bands after calibration and offline code inspection, before candidate warmup, correctness execution, capture or timing:

1. **Exposed-delay model.** Let `c = full_time / two_block_time` in the unpadded paired calibration. The hypothesis treats the footprint excess as exposed weight-load delay and assumes two-slice lookahead halves that excess without a material resource penalty. Predicted candidate/base ratio is `0.5 + 0.5/c`. Transform the control-expanded calibration interval through this function and add an absolute ratio tolerance of 0.015 on each side.
2. **Unchanged-throughput model.** Additional lookahead does not materially change the limiting service rate; candidate/base is in [0.985,1.015]. Extra state or changed scheduling can refute this model too.

These are deliberately testable empirical approximations, not identified hardware laws. The footprint excess need not be pure latency, and extra live registers can offset the lookahead. The padding response supplies evidence about this interaction but is not converted into an occupancy count or a numerical register-cost penalty. If code inspection fails to retain the intended second bank, the proposed intervention is not ready for this test.

Require numerical correctness and a valid comparison with contemporaneous null controls. Compare its control-expanded decision interval with each frozen band: contained means compatible, disjoint means rejected, otherwise inconclusive. Invalid measurement controls leave the prediction unscored. The 0.015 tolerance is a prespecified model tolerance, not a confidence interval. A useful speed claim additionally requires the harness's practical 2% improvement criterion, replication and real-graph transfer checks.

Preserve failed controls, original predictions and all observations. A loss is evidence for revising the model, not an optimization to promote.
