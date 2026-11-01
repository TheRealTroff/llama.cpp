#!/usr/bin/env python3
"""Join the simulator's per-site operand waits (nstream-sim --dump-waits) with the profiler's per-site stall (cost2 share x chunk wall) on one FA chunk
join, by consumer class of the waited-on producer (perf/kernel-perf-model.md, 2026-11-01 evening).
    fa-wait-vs-stall.py <chunk.join.json> <waits.json> <chunk_wall_us> [--top 20]"""
import json, sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); pipes = importlib.import_module('agx-pipes')
join, waits, wall = sys.argv[1], json.load(open(sys.argv[2])), float(sys.argv[3]); top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 20
shift = int(sys.argv[sys.argv.index('--shift') + 1]) if '--shift' in sys.argv else 0   # the profiler charges a wait to the instruction AFTER the one that waited (2026-11-01 night: TLD -> FP32 (0 ns) -> FP32 (66 ns) at @1016-1018 of nsg4res): --shift 1 moves each site's stall one instruction back
body = pipes.hot_body(json.load(open(join))['instructions'])
meas = [i.get('cost2', 0.0) / 100.0 * wall * 1000.0 for i in body]   # ns per chunk per simdgroup at this site
if shift: meas = meas[shift:] + meas[:shift]
simw = {int(k): v for k, v in waits.items()}
by_prod_sim = Counter(); by_prod_meas = Counter(); by_cons_sim = Counter(); by_cons_meas = Counter()
for pc, v in simw.items():
    by_prod_sim[v['prod_sub']] += v['wait']; by_cons_sim[v['sub']] += v['wait']
for pc, i in enumerate(body):
    sub = pipes.classify(i)[0]; by_cons_meas[sub] += meas[pc]
    if pc in simw: by_prod_meas[simw[pc]['prod_sub']] += meas[pc]
print(f"sim operand wait {sum(v['wait'] for v in simw.values()):.0f} ns/chunk/sg over {len(simw)} sites; profiler stall {sum(meas):.0f} ns over the hot loop ({sum(1 for m in meas if m > 0)} sites)")
print("by WAITED-ON producer (sim sites only):  " + '  '.join(f"{k}: sim {by_prod_sim[k]:.0f} / meas {by_prod_meas[k]:.0f}" for k, _ in by_prod_sim.most_common(8)))
print("by STALLING instruction class:          " + '  '.join(f"{k}: sim {by_cons_sim[k]:.0f} / meas {by_cons_meas[k]:.0f}" for k, _ in by_cons_meas.most_common(9)))
print(f"top {top} sim-wait sites (sim ns | profiler ns | consumer <- producer, distance):")
for pc, v in sorted(simw.items(), key=lambda kv: -kv[1]['wait'])[:top]:
    print(f"  @{pc:4d} sim {v['wait']:5.0f} | meas {meas[pc]:5.1f} | {v['sub']:6s} <- {v['prod_sub']:6s} d={pc - v['prod_pc'] if v['prod_pc'] >= 0 else -1:4d}  {v['text'][:80]}")
