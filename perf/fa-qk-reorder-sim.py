#!/usr/bin/env python3
"""Forecast for the QK MMA reorder form of the FA decode tile (perf/kernel-perf-model.md fa decode, 2026-10-31): in the QK block
the two MMAs of each accumulator (mk[0] then mk[1]) are issued back to back, so the second waits the full MMA latency; the form
issues the three accumulators' mk[0] MMAs first, then their mk[1] MMAs (same per-accumulator order: bitwise identical). This
rewrites a chunk join by permuting the MMAs of each six-MMA window whose accumulators read A A B B C C into A B C A B C, leaving
every other instruction in place, so the simulators can price the form before it is built.
    fa-qk-reorder-sim.py <chunk.join.json> <out.join.json>"""
import json, re, sys
J = json.load(open(sys.argv[1])); ins = J['instructions']
ACC = re.compile(r'killed \$(r\d+_r\d+), 16$')
qk = [k for k, i in enumerate(ins) if i['executed'] and i['op'] in (2884, 860, 2868, 2864) and ACC.search(i['text'])]
def acc(k): return ACC.search(ins[k]['text']).group(1)
moved = 0; k = 0
while k + 6 <= len(qk):
    w = qk[k:k + 6]; a = [acc(x) for x in w]
    if a[0] == a[1] and a[2] == a[3] and a[4] == a[5] and len({a[0], a[2], a[4]}) == 3:
        texts = [ins[x]['text'] for x in w]; order = [0, 2, 4, 1, 3, 5]
        for dst, src in zip(w, order): ins[dst]['text'] = texts[src]
        moved += 6; k += 6
    else: k += 1
print(f"{sys.argv[1]}: {len(qk)} accumulating MMAs, {moved} reordered in windows of six")
json.dump(J, open(sys.argv[2], 'w'))
