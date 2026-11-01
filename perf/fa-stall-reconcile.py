#!/usr/bin/env python3
"""Reconcile the FA tile's measured per-site stalls with the simulator's miss rule (perf/kernel-perf-model.md, 2026-11-01).
    fa-stall-reconcile.py <row.join.json> <chunk_wall_us> [--top 20]
Reads the census join (cost2 = the profiler's measured stall share of kernel time per static instruction). A site's stall per
64-key chunk per simdgroup = cost2/100 x the chunk's wall time (the share covers every execution of the site in a chunk).
Attributes each hot-loop stall to the pipe of the instruction it waits on (latest earlier definer of a used register, wrapping)
and prints: total hot-loop stall per chunk, the split by producer pipe, every consumer of a device load, and the opcode-class
histogram of the hot loop (to diff a deletion arm's body against the real one)."""
import argparse, json, os, re, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importlib; pipes = importlib.import_module('agx-pipes')
REG = re.compile(r'\$(r\d+(?:_r\d+)*)([lh]?)\b')
def regs(s):
    out = []
    for m in REG.finditer(s):
        for r in m.group(1).split('_'): out.append(r + (m.group(2) or ''))
    return out
def comps(r):
    base = r.rstrip('lh'); suf = r[len(base):]
    return {base + 'l', base + 'h'} if not suf else {r}
ap = argparse.ArgumentParser(); ap.add_argument('join'); ap.add_argument('wall', type=float); ap.add_argument('--top', type=int, default=20); a = ap.parse_args()
J = json.load(open(a.join)); ins = J['instructions']; body = pipes.hot_body(ins)
ns = lambda share: share / 100.0 * a.wall * 1e3
P = []
for i in body:
    t = i['text']; lhs, _, rhs = t.partition(' = ') if ' = ' in t else ('', '', t)
    d = set(); u = set()
    for r in regs(lhs): d |= comps(r)
    for r in regs(rhs): u |= comps(r)
    sub, pipe, cost = pipes.classify(i); P.append(dict(i=i, d=d, u=u, sub=sub))
n = len(P)
for k, p in enumerate(P):
    p['prod'] = None; p['dist'] = None
    for back in range(1, n):
        q = P[(k - back) % n]
        if q['d'] & p['u']: p['prod'] = q; p['dist'] = back; break
tot = sum(p['i']['cost2'] for p in P); allst = sum(i['cost2'] for i in ins); alliss = sum(i['cost'] for i in ins)
print(f"{os.path.basename(a.join)}: hot loop {n} static instructions; profiler shares whole kernel: issue {alliss:.1f}% stall {allst:.1f}%; hot-loop stall {tot:.1f}% = {ns(tot):.0f} ns per chunk per simdgroup at {a.wall} us wall per chunk")
by_prod = Counter(); cnt = Counter()
for p in P:
    ps = p['prod']['sub'] if p['prod'] else '-'; by_prod[ps] += p['i']['cost2']; cnt[ps] += 1
print("stall by the pipe WAITED ON (ns per chunk per sg, sites):  " + '  '.join(f"{k} {ns(v):5.0f} ({cnt[k]})" for k, v in by_prod.most_common()))
dl = [p for p in P if p['prod'] and p['prod']['sub'] == 'DLD']
print(f"device-load consumers: {len(dl)} sites, {ns(sum(p['i']['cost2'] for p in dl)):.0f} ns per chunk per sg; device loads in the hot loop: {sum(1 for p in P if p['sub'] == 'DLD')}")
for p in sorted(dl, key=lambda p: -p['i']['cost2'])[:a.top]:
    i = p['i']; print(f"   {ns(i['cost2']):6.1f} ns  d={p['dist']:3d}  {p['sub']:5s} op {i['op']:5d} <- DLD op {p['prod']['i']['op']}  {i['text'][:90]}")
cls = Counter(p['sub'] for p in P); print("hot-loop class histogram: " + ' '.join(f"{k}:{v}" for k, v in sorted(cls.items())))
st = Counter()
for p in P: st[p['sub']] += p['i']['cost2']
print("stall by the STALLING instruction's class (ns): " + ' '.join(f"{k}:{ns(v):.0f}" for k, v in st.most_common()))
