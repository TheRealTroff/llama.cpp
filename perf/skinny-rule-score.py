#!/usr/bin/env python3
"""Score one nstream-sim rule set against the six skinny width-8 tiles' measured pad ladders (perf/kernel-perf-model.md, the 10-31 mma-fp32 grid):
per-simdgroup k-step ns at 1 and 3 simdgroups per port, sim --sgs 1,3 --loads 200 --tg 2 (two simdgroups per threadgroup, the tile's two barriers per k-step; added 2026-11-02 - earlier scores ran barrier-free) on the census joins.    skinny-rule-score.py "<sim args>" """
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); C = '/Users/troff/play/kvquant-experiments/census'
ROWS = [('q4_0', C + '/census-1024-q4-w8-dec/dec01-mul_mat-q4_0_soa-17408x5120-n8.join.json', 396, 887),
        ('q4_K', C + '/census-1024-ud-w8-dec/dec10-mul_mat-q4_K_soa-17408x5120-n8.join.json', 633, 1000),
        ('q5_K', C + '/census-1024-ud-w8-dec/dec02-mul_mat-q5_K_soa-17408x5120-n8.join.json', 712, 1126),
        ('q3_K', C + '/census-1024-ud-w8-dec/dec15-mul_mat-q3_K_soa-5120x17408-n8.join.json', 614, 1106),
        ('iq4_xs', C + '/census-1024-ud-w8-dec/dec03-mul_mat-iq4_xs_soa-17408x5120-n8.join.json', 643, 1062),
        ('q6_K', C + '/census-1024-ud-w8-dec/dec08-mul_mat-q6_K_soa-5120x248320-n8.join.json', 670, 1204)]
rules = sys.argv[1].split(); e1 = []; e3 = []
for name, j, m1, m3 in ROWS:
    out = subprocess.run([sys.executable, os.path.join(HERE, 'nstream-sim.py'), j, '--sgs', '1,3', '--loads', '200', '--tg', '2'] + rules, capture_output=True, text=True).stdout
    v = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r'^\s+(\d+)\s+\d+\s+(\d+)\s', out, re.M)}
    a, b = v.get(1, float('nan')), v.get(3, float('nan')); x, y = (a - m1) / m1 * 100, (b - m3) / m3 * 100; e1.append(abs(x)); e3.append(abs(y))
    print(f"  {name:7s} ladder {m1:4d}/{m3:5d}  sim {a:5.0f}/{b:5.0f}  {x:+5.0f}% / {y:+5.0f}%")
print(f"RULES {sys.argv[1]} | skinny mean |err| 1/port {sum(e1)/len(e1):.1f}%  3/port {sum(e3)/len(e3):.1f}%")
