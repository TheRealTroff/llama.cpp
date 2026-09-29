#!/usr/bin/env python3
"""perf/ud-w4-probe-table.py <TAG> - line up the run-ud-w4-probe.sh arms per (type, shape): us/run of the base kernel,
the three probes and the width-1 reader, x the plain-file byte floor and x the bytes the width-4 kernel actually reads
(the half-planar scale/min planes: iq4_xs 144, q4_K 160, q5_K 192 B per 256 weights vs the file's 136/144/176)."""
import glob, os, re, sys, statistics as st
tag = sys.argv[1]
out = os.environ.get('OUT', os.path.expanduser('~/play/kvquant-experiments/results'))
BW = 273e9
PLAIN = {'iq4_xs': 136, 'q4_K': 144, 'q5_K': 176}
READ  = {'iq4_xs': 144, 'q4_K': 160, 'q5_K': 192}
rx_name = re.compile(r'MUL_MAT\(type_a=(\w+?)_soa,type_b=f32,m=(\d+),n=(\d+),k=(\d+),')
rx_runs = re.compile(r'(\d+) runs -\s+([\d.]+) us/run')
data = {}    # (type,m,k,n) -> arm -> [us]
loaded = {}  # arm -> set of pipeline names loaded (the routing proof)
for f in glob.glob(f'{out}/{tag}-*-r*.txt'):
    arm = os.path.basename(f)[len(tag)+1:].rsplit('-r', 1)[0]
    pending = None
    for line in open(f):
        if 'compile_pipeline: loaded ' in line:
            loaded.setdefault(arm, set()).add(line.split('loaded ')[1].split()[0])
        mn = rx_name.search(line)
        if mn:
            pending = (mn.group(1), int(mn.group(2)), int(mn.group(4)), int(mn.group(3)))
        mr = rx_runs.search(line)
        if mr and pending:
            data.setdefault(pending, {}).setdefault(arm, []).append(float(mr.group(2)))
            pending = None
def med(v): return st.median(v) if v else float('nan')
print(f'{"type":7} {"m x k":14} {"n":>2} | {"base":>7} {"ld":>7} {"dq":>7} {"wt":>7} | {"floor(file)":>11} {"x file":>6} {"floor(read)":>11} {"x read":>6} | {"w1":>7} {"x file":>6} | reps')
for (t, m, k, n) in sorted(data, key=lambda x: (x[0], -x[1]*x[2], x[1], x[3])):
    if n != 4: continue
    d = data[(t, m, k, n)]
    w1 = data.get((t, m, k, 1), {}).get('base', [])
    nw = m*k
    ff = nw/256*PLAIN[t]/BW*1e6; fr = nw/256*READ[t]/BW*1e6
    b = med(d.get('base', []))
    print(f'{t:7} {m:>6}x{k:<7} {n:>2} | {b:7.1f} {med(d.get("ld",[])):7.1f} {med(d.get("dq",[])):7.1f} {med(d.get("wt",[])):7.1f} | {ff:11.1f} {b/ff:6.2f} {fr:11.1f} {b/fr:6.2f} | {med(w1):7.1f} {med(w1)/ff:6.2f} | {len(d.get("base",[]))}')
print('\nper-arm raw (us/run, all reps):')
for key in sorted(data, key=lambda x: (x[0], -x[1]*x[2], x[1], x[3])):
    print(' ', key, {a: [round(x, 1) for x in v] for a, v in sorted(data[key].items())})

print('\npipelines loaded per arm (routing proof):')
for arm in sorted(loaded):
    print(' ', arm, sorted(n for n in loaded[arm] if 'soa_w' in n))
