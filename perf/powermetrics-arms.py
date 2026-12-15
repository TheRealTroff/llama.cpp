#!/usr/bin/env python3
"""GPU frequency-state residency per mint arm, from a powermetrics text log.

The owner runs the sampler (root) beside a mint:

    sudo powermetrics --samplers gpu_power,cpu_power,thermal -i 1000 -n 7200 -o <pm.txt>

then:

    python3 perf/powermetrics-arms.py <pm.txt> <TAG> [<TAG> ...]

TAG is a run-prod-pick.sh TAG; the arms come from <results>/<TAG>.log and the
decode window of an arm from its <TAG>-<arm>.server.log: the file's birth time
plus the log-relative time of the last print_timing line is the end, n / (t/s)
before that is the start. The window edges are approximate (a second or so), so
an arm a few points under 100% active is an edge, not idle time in decode.

Prints one row per arm, then the thermal-pressure timeline and the share of all
GPU-busy time spent in the top state per pressure level.
"""
import collections
import datetime as dt
import os
import re
import sys

RESULTS = os.environ.get('OUT', '/Users/troff/play/kvquant-experiments/results')


def read_samples(path):
    samples, cur = [], None
    for l in open(path, errors='replace'):
        m = re.match(r'\*\*\* Sampled system activity \((\w+ \w+ +\d+ [\d:]+ \d+) [+-]\d+\)', l)
        if m:
            cur = {'t': dt.datetime.strptime(m[1], '%a %b %d %H:%M:%S %Y').timestamp()}
            samples.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r'GPU HW active residency:\s*([\d.]+)% \((.*)\)', l)
        if m:
            cur['act'] = float(m[1])
            cur['res'] = [(int(f), float(p)) for f, p in re.findall(r'(\d+) MHz:\s*([\d.]+)%', m[2])]
            continue
        m = re.match(r'GPU Power: (\d+) mW', l)
        if m:
            cur['gpw'] = int(m[1])
            continue
        m = re.match(r'Combined Power.*: (\d+) mW', l)
        if m:
            cur['pw'] = int(m[1])
            continue
        m = re.match(r'Current pressure level: (\w+)', l)
        if m:
            cur['th'] = m[1]
    return [s for s in samples if 'res' in s]


def arms(tag):
    out = []
    for l in open(os.path.join(RESULTS, tag + '.log'), errors='replace'):
        m = re.match(r'\[(\S+)\s*\].*?([\d.]+) t/s.*?n=(\d+)', l)
        if m:
            out.append((m[1], float(m[2]), int(m[3])))
    return out


def window(tag, name, tps, n):
    p = os.path.join(RESULTS, f'{tag}-{name}.server.log')
    if not os.path.exists(p):
        return None
    st = os.stat(p)
    rel = None
    for l in open(p, errors='replace'):
        if 'print_timing' in l:
            m = re.match(r'(\d+)\.(\d+)\.(\d+)\.(\d+)', l)
            if m:
                rel = int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1e3
    if rel is None:
        rel = st.st_mtime - st.st_birthtime
    end = st.st_birthtime + rel
    return end - n / tps + 1.5, end


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    samples = read_samples(sys.argv[1])
    freqs = [f for f, _ in samples[0]['res']]
    hms = lambda t: dt.datetime.fromtimestamp(t).strftime('%H:%M:%S')
    print(f"samples {len(samples)}  {hms(samples[0]['t'])} .. {hms(samples[-1]['t'])}")
    print('states MHz:', freqs)
    print(f"\n{'arm':44s} {'t/s':>6s} {'win s':>5s} {'act%':>5s} {'GPU W':>6s} {'tot W':>6s}  residency by state (>= 1%)")
    for tag in sys.argv[2:]:
        for name, tps, n in arms(tag):
            w = window(tag, name, tps, n)
            if w is None:
                continue
            ws = [s for s in samples if w[0] <= s['t'] <= w[1]]
            if not ws:
                print(f'{tag + " " + name:44s} no samples')
                continue
            k = len(ws)
            res = [sum(s['res'][i][1] for s in ws) / k for i in range(len(freqs))]
            rs = ' '.join(f'{f}:{r:.0f}%' for f, r in zip(freqs, res) if r >= 1)
            print(f"{tag[-12:] + ' ' + name:44s} {tps:6.2f} {k:5d} {sum(s['act'] for s in ws) / k:5.1f} "
                  f"{sum(s.get('gpw', 0) for s in ws) / k / 1e3:6.1f} {sum(s.get('pw', 0) for s in ws) / k / 1e3:6.1f}  {rs}")

    print('\nthermal pressure timeline:')
    prev, start = None, None
    for s in samples:
        th = s.get('th')
        if th != prev:
            if prev is not None:
                print(f'  {hms(start)} - {hms(s["t"])}  {prev}')
            prev, start = th, s['t']
    print(f'  {hms(start)} - {hms(samples[-1]["t"])}  {prev}')

    busy = [s for s in samples if s['act'] >= 50]
    tot = collections.Counter()
    for s in busy:
        for i, (f, p) in enumerate(s['res']):
            tot[(i, f)] += p
    T = sum(tot.values())
    print(f'\nGPU-busy samples (>= 50% active): {len(busy)}')
    print('  active time by state:', ' '.join(f'{f}:{100 * v / T:.2f}%' for (i, f), v in sorted(tot.items()) if v / T >= 0.0005))
    for th in sorted({s.get('th') for s in busy}, key=str):
        b = [s for s in busy if s.get('th') == th]
        top = sum(s['res'][-1][1] for s in b) / sum(s['act'] for s in b)
        print(f'  {str(th):9s} n={len(b):5d}  share of active time in the top state {100 * top:.2f}%')


if __name__ == '__main__':
    main()
