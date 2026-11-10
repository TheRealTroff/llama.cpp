#!/usr/bin/env python3
"""Score one nstream-sim rule set against every timed micro-probe and the FA bodies at once (perf/kernel-perf-model.md, 2026-11-01 evening).
    probe-rule-score.py "<sim args>" [--probes tll,tlm] [--fa] [--quiet]
Probes: measured ns per iteration from results/fa-model-oct31/{tll,tlm}-probe.txt (bench lines; tg=1 threads=32 = one simdgroup, tg=18
threads=128 = 1/port, threads=256 = 2/port), joins from the scratch mir dirs (mir2join of each probe's MIR). FA: the arm-9 (resident stream)
bodies, nsg 8 at 2/port 5660 and nsg 4 at 1/port 7430 ns per chunk, joins profile-kv8448-nb4/nsg{8,4}-chunk.join.json, --loads cached.
Prints sim / measured / error per row and the mean absolute error per group."""
import argparse, glob, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RES = '/Users/troff/play/kvquant-experiments/results/fa-model-oct31'
SCR = glob.glob('/private/tmp/claude-501/-Users-troff-play/*/scratchpad')
ap = argparse.ArgumentParser(); ap.add_argument('rules'); ap.add_argument('--probes', default='tll,tlm'); ap.add_argument('--fa', action='store_true'); ap.add_argument('--quiet', action='store_true')
ap.add_argument('--joins', default=os.environ.get('PROBE_JOINS', ''), help='dir holding <probe>.join.json (default: the scratch mir-tll / mir-tlm dirs)')
a = ap.parse_args(); rules = a.rules.split()
def sim(join, extra):
    out = subprocess.run([sys.executable, os.path.join(HERE, 'nstream-sim.py'), join] + rules + extra, capture_output=True, text=True).stdout
    for l in out.split('\n'):
        m = re.match(r'\s+(\d+)\s+\d+\s+(\d+)\s', l)
        if m: return float(m.group(2))
    return float('nan')
RESID = {('1', '32'): ('1sg', ['--sgs', '1', '--ports', '1']), ('18', '128'): ('1/port', ['--sgs', '1']), ('18', '256'): ('2/port', ['--sgs', '2']), ('18', '384'): ('3/port', ['--sgs', '3']), ('18', '512'): ('4/port', ['--sgs', '4'])}
RESID[('1', '32')] = ('1sg', ['--sgs', '1', '--ports', '1'])
JOINDIR = {'mmx2': 'mmx', 'mmx3': 'mmx3', 'mem': 'mem', 'rng': 'rng'}   # mem group: dldw* excluded (the lane stride is invisible in the MIR), tsto16/tstw16/tsts64/tstv64 excluded (same-address stores, elided by the hardware)   # probe group -> scratch mir dir; group mmx2 = the mmx2_* rows plus the mmx_f0 control, from mmx-probe.txt and mmx-resid-probe.txt
def joindir(prefix):
    if a.joins: return a.joins
    for s in SCR:
        d = os.path.join(s, 'mir-' + JOINDIR.get(prefix, prefix))
        if os.path.isdir(d): return d
    return None
errs = {}
for pfx in a.probes.split(','):
    if not pfx: continue
    d = joindir(pfx); rows = []
    files = [os.path.join(RES, JOINDIR.get(pfx, pfx) + '-probe.txt'), os.path.join(RES, JOINDIR.get(pfx, pfx) + '-resid-probe.txt')]
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            m = re.match(r'^(\w+) tg=(\d+) threads=(\d+) .*-> ([\d.]+) ns per iteration', l)
            if m and (m.group(1).startswith(pfx + '_') or (pfx in ('mmx2', 'mmx3') and m.group(1) == 'mmx_f0') or (pfx == 'mem' and m.group(1) in ('tldo16', 'mixo', 'tsts2', 'tsts16', 'tstv16', 'mixS8', 'mixL8', 'mixC8', 'mixSL', 'mixSC', 'mixLC'))): rows.append((m.group(1), m.group(2), m.group(3), float(m.group(4))))
    seen = set()
    for k, tg, th, meas in rows:
        if (k, tg, th) in seen: continue   # first measurement of a repeated row
        seen.add((k, tg, th)); name, extra = RESID[(tg, th)]; j = os.path.join(d, k + '.join.json')
        if not os.path.exists(j) or meas <= 0: continue
        s = sim(j, extra); e = (s - meas) / meas * 100; errs.setdefault(pfx + ' ' + name, []).append(abs(e))
        if not a.quiet: print(f"{k:14s} {name:7s} sim {s:6.0f} meas {meas:6.1f} {e:+6.1f}%")
if a.fa:
    J = os.path.join(RES, 'profile-kv8448-nb4')
    for name, join, extra, meas in [('fa nsg8 2/port', 'nsg8-chunk', ['--sgs', '2', '--tg', '8', '--loads', 'cached'], 5660), ('fa nsg4 1/port', 'nsg4-chunk', ['--sgs', '1', '--tg', '4', '--loads', 'cached'], 7430)]:
        s = sim(os.path.join(J, join + '.join.json'), extra); e = (s - meas) / meas * 100; errs.setdefault(name, []).append(abs(e))
        print(f"{join:14s} {name:7s} sim {s:6.0f} meas {meas:6.0f} {e:+6.1f}%")
print('RULES ' + a.rules + '  | mean |err| ' + '  '.join(f"{k}: {sum(v)/len(v):.1f}% (n={len(v)})" for k, v in errs.items()))
