# First prediction pilot: cache and allocation interact

Local date October 27, 2026. Built from prod `22ca4a4db` in the `exp/m4-prediction-lab` worktree. Source kernels and routing are unchanged. Device: Apple M4 Pro. Metal: `32023.921.6`, target macOS 27. The exact scope and definitions are in [prediction-lab.md](prediction-lab.md).

Artifacts: `/Users/troff/play/kvquant-experiments/results/prediction-m4-v1a-oct27/`. The initial protocol, source/build provenance, raw commands, logs, prediction seal, completed calibration, and completed holdout are retained. `runner.py` is the exact source used for this pilot; the development runner subsequently gained normalization of omitted unit dimensions for the separate graph phase. That correction does not change these isolated measurements or predictions. The graph phase has not been run.

## Gates and calibration

Base and padded arms each passed `1/1` compact correctness cases on `m=256,n=8,k=512`, with the expected skinny SoA pipeline. All measured observations selected `kernel_mul_mm_skinny_q4_0_soa_f32_ne12=1_r2=1_r3=1_bsp=2_probe={0,2}_rp=0` as appropriate. All timing used uncaptured fresh processes and the real `m=17408,n=8,k=5120` shape.

Calibration: four alternating bracketed blocks after one discarded warmup per arm. Median of all baseline controls: 311.23 us. Cached/base ratios: approximately 0.909-0.919. Padded/base: 1.299-1.357. The controls passed the predeclared drift gates.

Predictions were frozen at **2026-10-26 23:32:30 UTC**, before any joint-arm warmup or measurement. The prediction file's seal and the raw command timestamps record the ordering. Bands include the prespecified 0.03 margin and calibration-block envelope; they are not confidence intervals.

## Held-out outcome

Four fresh `base,joint,joint,base` blocks after discarded warmups. Joint/base ratios:

| Block | Joint/base |
|---|---:|
| 1 | 1.03890 |
| 2 | 1.03348 |
| 3 | 1.01823 |
| 4 | 1.02924 |

Median ratio: **1.03136**, or +3.14% amortized time per matmul. Control drift and phase-shift gates passed. This is a throughput-style wall-clock metric, not a direct measurement of dependency or memory-access latency; see the metric definition in `prediction-lab.md`.

| Model | Frozen ratio band | Observed block range | Verdict |
|---|---|---|---|
| Additive effects | 1.18749-1.29915 | 1.01823-1.03890 | Rejected |
| Proportional effects | 1.16316-1.26793 | 1.01823-1.03890 | Rejected |
| Cache relieves padding | 0.87930-1.12080 | 1.01823-1.03890 | Compatible |

The combination is substantially faster than adding or multiplying the separately observed penalties predicts. The result is compatible with the predeclared hypothesis that the cached-address probe removes at least half of the added-memory penalty. This is evidence of an interaction under these probes and this schedule.

It does **not** prove that baseline occupancy is low, identify the outstanding-load limit, or quantify how much a useful kernel change could recover. The cache probe produces different numerical outputs, changes addresses, and may change scheduling/code generation. No fresh capture was taken in this setup pilot, so instruction identity and a specific hardware mechanism have not been established. Existing October 26 captures are prior context, not verification of this build.

No production speedup is claimed. The only new source change outside this harness is making `run-w8-decomp.sh` accept an output-directory override. Neither the production checkout nor the production pick was changed.

## Next discriminating experiment

The isolated result favors testing how the padding response changes with the active weight footprint while keeping the loop, useful arithmetic, dispatch dimensions, and numerical behavior controlled as closely as possible. A future probe could sweep a bounded repeated-address window, with two window sizes reserved before measurement. That requires a new experiment protocol and generated-code checks; it is a proposal, not a measured result.

Graph transfer remains a separate validation. The existing graph results in `issue-probes.md` are prior evidence, so repeating the padding arm is a transfer replication. The new harness checks the actual group membership, correct output, call counts, route, and unprofiled throughput. Its parser and rejection gates have synthetic checks and were matched against the saved real group logs; eight fresh server sessions have not been run as part of this setup.

To reproduce this pilot's report with its original runner:

```sh
python3 /Users/troff/play/kvquant-experiments/results/prediction-m4-v1a-oct27/runner.py report /Users/troff/play/kvquant-experiments/results/prediction-m4-v1a-oct27
```

The earlier `prediction-m4-v1-oct27` directory contains only a protocol from an initialization attempt blocked by sandboxed CPU metadata access; it has no measurements. The completed `v1a` directory is the pilot dataset.
