#!/usr/bin/env python3
"""Score the FA decode deletion ladder against the simulators (perf/kernel-perf-model.md fa decode, 2026-10-31): for every arm
with a join in the profile dir, build its chunk join, simulate one chunk alone (kstep-sim) and at the pick's residency
(nstream-sim --sgs 2 --tg 8, the pad-ladder rules), and print the predicted and measured ratio to the real kernel.
    fa-ladder-score.py <profile-dir> <timing-dir> [--kv 204800] [--arms 0,1,2,...]
Measured = the clean KV timing (nsg-timing-ud-kv<kv>-nb4-probe<n>.txt, mean of the nsg 8 rows); chunk time = us/run / (waves x chunks per threadgroup)."""
import argparse, glob, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('prof'); ap.add_argument('timing'); ap.add_argument('--kv', type=int, default=204800); ap.add_argument('--arms', default='0,1,2,3,4,5,6,7')
ap.add_argument('--sim', default='--tgmem-core --mma-fp32 8 --mma-fp32-h 6 --iters 12'); a = ap.parse_args()
waves = 80 / 20; chunks = a.kv / 64 / 20
def measured(n):
    fs = glob.glob(os.path.join(a.timing, f'nsg-timing-ud-kv{a.kv}-nb4-probe{n}.txt'))
    if not fs: return None
    v = [float(x) for x in re.findall(r'nsg 8 rep \d+ ([0-9.]+) us/run', open(fs[0]).read())]
    return sum(v) / len(v) / (waves * chunks) * 1e3 if v else None
def sim(join):
    cj = join.replace('.join.json', '-chunk.join.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'fa-chunk-join.py'), join, cj], check=True, capture_output=True)
    k = subprocess.run([sys.executable, os.path.join(HERE, 'kstep-sim.py'), cj], capture_output=True, text=True).stdout
    lone = float(re.search(r'steady-state iteration: ([0-9.]+) ns', k).group(1)); body = int(re.search(r'loop body (\d+) instr', k).group(1))
    n = subprocess.run([sys.executable, os.path.join(HERE, 'nstream-sim.py'), cj, '--sgs', '2', '--tg', '8'] + a.sim.split(), capture_output=True, text=True).stdout.strip().split('\n'); n = [l for l in n if ' FP16 ' in l][-1]
    f = n.split(); return body, lone, float(f[2]), re.search(r'FP16 ([0-9.]+)', n).group(1)
rows = []
for n in [int(x) for x in a.arms.split(',')]:
    join = os.path.join(a.prof, ('nsg8' if n == 0 else f'probe{n}') + '.join.json')
    if not os.path.exists(join): print(f'arm {n}: no join'); continue
    body, lone, t2, fp16 = sim(join); m = measured(n); rows.append((n, body, lone, t2, fp16, m))
base = next((r for r in rows if r[0] == 0), None)
print(f"arm  body  sim lone ns  sim 2/port ns  MMA pipe busy  measured ns/chunk   sim ratio  measured ratio   (ratio = arm / real kernel)")
for n, body, lone, t2, fp16, m in rows:
    sr = t2 / base[3] if base else float('nan'); mr = m / base[5] if base and m and base[5] else float('nan')
    print(f"{n:3d} {body:5d} {lone:11.0f} {t2:14.0f} {fp16:>13s} {m if m else float('nan'):17.0f} {sr:10.3f} {mr:14.3f}")
