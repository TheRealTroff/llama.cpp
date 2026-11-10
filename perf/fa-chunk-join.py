#!/usr/bin/env python3
"""One outer-loop iteration of a kernel with inner loops, as a census-style join the simulators can take whole
(perf/kernel-perf-model.md, fa decode 2026-10-31): the FA chunk loop runs a QK 64-dim loop, the softmax and a PV key-tile loop
per 64-key chunk, and kstep-sim.py / nstream-sim.py pick only the hottest blocks. This expands the chunk body in program order,
each block repeated as often as it runs per chunk, executed = 1 on the body and 0 elsewhere.

    fa-chunk-join.py <row.join.json> <out.join.json> [--outer N] [--min-share 0.003] [--list]

The outer count (runs of the chunk loop) defaults to the most common per-instruction executed count among the blocks that hold a
threadgroup barrier (op 466: the chunk barriers run once per chunk), else to the per-instruction executed count whose blocks (those holding at least --min-share of the
executed instructions) together carry the largest executed share; a block's repeat = round(per / outer), 0 = prologue/epilogue, left out."""
import argparse, json, re
from collections import Counter, OrderedDict
ap = argparse.ArgumentParser(); ap.add_argument('join'); ap.add_argument('out'); ap.add_argument('--outer', type=float, default=0)
ap.add_argument('--min-share', type=float, default=0.003); ap.add_argument('--list', action='store_true')
a = ap.parse_args()
J = json.load(open(a.join)); ins = J['instructions']
bb = OrderedDict()
for i in ins:
    b = bb.setdefault(i['bb'], dict(n=0, ex=0, ins=[]))
    b['n'] += 1; b['ex'] += i['executed']; b['ins'].append(i)
tot = sum(b['ex'] for b in bb.values()) or 1
per = {k: b['ex'] / b['n'] for k, b in bb.items()}
bar = Counter()   # the chunk loop's barriers run once per chunk: their blocks' per-count is the outer count (prologue/epilogue barriers are rarer)
mma_per = [per[k] for k, b in bb.items() if any(i['op'] in (2884, 860, 2868, 2864) for i in b['ins'])]
for k, b in bb.items():   # prologue/epilogue barriers run once per threadgroup: below half the MMA blocks' count they are not chunk barriers
    if any(i['op'] == 466 for i in b['ins']) and (not mma_per or per[k] >= 0.5 * min(mma_per)): bar[round(per[k])] += 1
if a.outer: outer = a.outer
elif bar: outer = max(bar.items(), key=lambda kv: (kv[1], kv[0]))[0]
elif any(any(i['op'] in (2884, 860, 2868, 2864) for i in b['ins']) for b in bb.values()):   # no barriers (probe arm 3): the QK block runs once per chunk
    outer = min(per[k] for k, b in bb.items() if any(i['op'] in (2884, 860, 2868, 2864) for i in b['ins']))
else:
    c = Counter()   # the per-count carrying the largest share of the executed instructions (the chunk-level blocks together)
    for k, b in bb.items():
        if b['ex'] / tot >= a.min_share: c[round(per[k])] += b['ex'] / tot
    outer = max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]
out = []; off = 0; reps = OrderedDict()
for k, b in bb.items():
    r = int(round(per[k] / outer)) if outer else 0
    reps[k] = r
    for n in range(r):
        for i in b['ins']:
            j = dict(i); j['bb'] = k if r == 1 else f'{k}#{n+1}'; j['executed'] = 1; j['offset'] = off; off += 8; out.append(j)
for k, b in bb.items():
    if reps[k] == 0:
        for i in b['ins']:
            j = dict(i); j['executed'] = 0; j['offset'] = off; off += 8; out.append(j)
body = [i for i in out if i['executed']]
mma = sum(1 for i in body if i["op"] in (2884, 860, 2868, 2864)); bar = sum(1 for i in body if i['op'] == 466)
dld = sum(1 for i in body if re.search(r':: \(load [^)]*\)[^\n]*?addrspace 1', i['text'])); tld = sum(1 for i in body if re.search(r':: \(load [^)]*\)[^\n]*?addrspace [^1]', i['text']))
tst = sum(1 for i in body if re.search(r':: \(store [^)]*\)[^\n]*?addrspace [^1]', i['text']))
print(f"{a.join}: outer count {outer:.0f}; body {len(body)} instructions = {mma} MMA, {bar} barriers, {dld} device loads, {tld} tg loads, {tst} tg stores; blocks: " +
      ', '.join(f"{k} x{r}" for k, r in reps.items() if r))
if a.list:
    for k, b in bb.items(): print(f"  {k:34s} n={b['n']:4d} per={per[k]:11.1f} share={100*b['ex']/tot:5.1f}% rep={reps[k]}")
json.dump({'source': a.join, 'outer': outer, 'instructions': out}, open(a.out, 'w'))
