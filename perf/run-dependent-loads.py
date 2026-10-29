#!/usr/bin/env python3
"""Frozen GPU-timestamp experiments with fixed preconditioning (protocol v2)."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys

TREE = Path(__file__).resolve().parents[1]
BUILD = TREE / 'build-latency'
FOOTPRINTS = [4096, 65536, 1048576, 16777216, 67108864]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def provenance():
    paths = [BUILD / 'dependent-loads', BUILD / 'dependent-loads.metallib',
             TREE / 'perf/dependent-loads.metal', TREE / 'perf/dependent-loads.mm', Path(__file__)]
    return {str(p): sha(p) for p in paths}


def cell(name, size, chains, steps, lanes=1, groups=1, kind='chase', rep=0, prime=None):
    return dict(id=name, bytes=size, slot_bytes=128, seed=271828, chains=chains,
                steps=steps, lanes=lanes, groups=groups, kernel=f'{kind}{chains}', rep=rep,
                prime_steps=steps if prime is None else prime)


def prepare(root, phase):
    check(provenance() == read(root / 'provenance.json')['files'], 'Build or source changed; start a new campaign.')
    cases = []
    if phase == 'smoke':
        for chains in (1, 2, 4, 8):
            for kind in ('chase', 'alu'):
                for steps in (0, 1, 17, 513):
                    cases.append(cell(f'{kind}{chains}-n{steps}', 1048576, chains, steps, lanes=32, groups=2, kind=kind, prime=0))
    elif phase.startswith('lat-'):
        holdout = phase == 'lat-holdout'
        if holdout:
            check((root / 'lat-predictions.json').exists(), 'Freeze latency predictions first.')
        for r in range(4):
            for size in (FOOTPRINTS if r % 2 == 0 else list(reversed(FOOTPRINTS))):
                base = max(131072, size // 128)
                mults = [2, 3] if holdout else [1, 4]
                if r % 2: mults.reverse()
                for mult in mults:
                    cases.append(cell(f'lat-{size}-r{r}-n{mult}', size, 1, mult*base, rep=r, prime=base))
        if not holdout:
            for r in range(4):
                for steps in (131072, 524288, 2097152):
                    cases.append(cell(f'alu-r{r}-n{steps}', 4096, 1, steps, kind='alu', rep=r, prime=131072))
    elif phase.startswith('ilp-'):
        holdout = phase == 'ilp-holdout'
        if holdout:
            check((root / 'ilp-predictions.json').exists(), 'Freeze ILP predictions first.')
        for r in range(4):
            for size in (65536, 67108864):
                total = max(262144, size // 128)
                cs = [8] if holdout else ([1, 2, 4, 1] if r % 2 == 0 else [1, 4, 2, 1])
                for i, c in enumerate(cs):
                    cases.append(cell(f'ilp-{size}-r{r}-c{c}-{i}', size, c, total//c, rep=r))
    elif phase.startswith('groups-'):
        holdout = phase == 'groups-holdout'
        if holdout:
            check((root / 'groups-predictions.json').exists(), 'Freeze threadgroup predictions first.')
        size = 67108864
        for r in range(4):
            gs = [16, 256] if holdout else [1, 4, 64, 1]
            if r % 2: gs.reverse()
            for i, g in enumerate(gs):
                cases.append(cell(f'groups-r{r}-g{g}-{i}', size, 1, (size//128)//(32*g), lanes=32, groups=g, rep=r))
    else:
        raise ValueError('Unknown phase')
    if phase != 'smoke':
        cases = [dict(cell('precondition-chase1', 67108864, 1, 524288), purpose='precondition'),
                 dict(cell('precondition-chase8', 67108864, 8, 65536), purpose='precondition')] + cases
    path = root / f'{phase}-plan.json'
    predictions = root / f'{phase.split("-")[0]}-predictions.json'
    pred_sha = sha(predictions) if 'holdout' in phase else None
    write(path, {'created': stamp(), 'phase': phase, 'predictions_sha256': pred_sha, 'cases': cases})
    write(root / f'{phase}-seal.json', {'plan_sha256': sha(path), 'files': provenance(), 'created': stamp()})
    print(f'Prepared {phase}: {len(cases)} dispatches, predictions hash {pred_sha}')


def initialize(root):
    meta = dict(created=stamp(), files=provenance(), tree=str(TREE),
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=TREE, text=True).strip(),
                protocol={
                    'version': 2,
                    'metric': 'One dispatch GPU end minus start; CPU commit/wait is a separate field and excludes encoding.',
                    'memory': 'Seeded single-cycle random permutation; one uint link per 128-byte slot. No hardware cache-line size is assumed.',
                    'starts': 'Evenly spaced positions around the randomized cycle; every final chain state is checked.',
                    'priming': 'A separate untimed dispatch before every observation, with the same starting states. This is not a cold-DRAM measurement.',
                    'preconditioning': 'Each non-smoke process first traverses the 64 MiB ring with one and eight chains. These labeled observations are retained but excluded from fits and reports.',
                    'latency': 'Train on N and 4N, predict 2N and 3N; N >= one full cycle. Fit GPU time = intercept + steps*slope.',
                    'latency_margin': 'Envelope of endpoint repetitions, interpolated, expanded by 5% or 2000 ns, whichever is larger.',
                    'ilp': 'Same total logical loads and footprint, 1/2/4 chains train; 8 chains held out. Fit time = A/chains + B.',
                    'groups': 'One full traversal overall, same footprint and total loads, 32 lanes/group. Train groups 1/4/64; hold out 16/256. Fit time = A/groups + B.',
                    'parallel_margin': 'Per-repetition model envelope, expanded by 10%, twice the maximum calibration residual, or 2000 ns, whichever is largest.',
                    'limits': 'Effective chain-step time includes address, load, dependency, and loop cost. A fit is not an identification of cache level or raw DRAM latency.',
                    'replicates': 4,
                })
    root.mkdir(parents=True, exist_ok=False)
    write(root / 'provenance.json', meta)
    print(root)


def run(root, phase):
    plan = root / f'{phase}-plan.json'
    seal = read(root / f'{phase}-seal.json')
    check(sha(plan) == seal['plan_sha256'], 'Plan changed.')
    check(provenance() == seal['files'], 'Build/source changed.')
    if phase != 'smoke':
        smoke = read(root / 'smoke-complete.json')
        check(sha(root / 'smoke.jsonl') == smoke['results_sha256'], 'Smoke results changed.')
        gate = read(root / 'code-validation.json')
        check(gate['metallib_sha256'] == sha(BUILD / 'dependent-loads.metallib'), 'Code validation is for another build.')
        check(gate['passed'], 'Compiler/runtime validation has not passed.')
    data = read(plan)
    if data['predictions_sha256']:
        check(sha(root / f'{phase.split("-")[0]}-predictions.json') == data['predictions_sha256'], 'Predictions changed.')
    with open('/tmp/llama-latency-experiments.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        procs = subprocess.check_output(['ps', '-axo', 'pid=,comm='], text=True)
        busy = [ln for ln in procs.splitlines() if Path(ln.split(maxsplit=1)[1]).name in
                ('llama-server', 'test-backend-ops', 'llama-bench', 'gpudebug', 'dependent-loads')]
        check(not busy, 'Another GPU experiment is running: ' + '; '.join(busy))
        env = {k: v for k, v in os.environ.items() if not k.startswith(('MTL_', 'GGML_', 'LLAMA_', 'DYLD_'))}
        awake = subprocess.Popen(['caffeinate', '-dimsu', '-w', str(os.getpid())])
        try:
            with (root / f'{phase}.jsonl').open('x') as out, (root / f'{phase}.stderr').open('x') as err:
                subprocess.run([str(BUILD / 'dependent-loads'), str(BUILD / 'dependent-loads.metallib'), str(plan)],
                               stdout=out, stderr=err, env=env, check=True, timeout=600)
        finally:
            awake.terminate()
            awake.wait()
    rows = measurements(root, phase, include_precondition=True)
    check(len(rows) == len(data['cases']), 'Incomplete phase.')
    check(all(not r['captured'] for r in rows), 'Captured timing cannot enter the dataset.')
    write(root / f'{phase}-complete.json', {'finished': stamp(), 'rows': len(rows),
                                         'results_sha256': sha(root / f'{phase}.jsonl'), 'plan_sha256': sha(plan)})
    print(f'{phase}: {len(rows)} GPU measurements; all final states correct.')


def measurements(root, phase, include_precondition=False):
    return [r for r in map(json.loads, (root / f'{phase}.jsonl').read_text().splitlines())
            if r['kind'] == 'measurement' and (include_precondition or r.get('purpose') != 'precondition')]


def linear_fit(points):
    mx, my = st.mean(x for x, y in points), st.mean(y for x, y in points)
    slope = sum((x-mx)*(y-my) for x, y in points) / sum((x-mx)**2 for x, y in points)
    intercept = my - slope*mx
    residual = max(abs(y-(intercept+slope*x)) for x, y in points)
    return slope, intercept, residual


def freeze(root, family):
    phase = family + '-cal'
    complete = read(root / f'{phase}-complete.json')
    check(sha(root / f'{phase}.jsonl') == complete['results_sha256'], 'Calibration changed.')
    check(not (root / f'{family}-holdout.jsonl').exists(), 'Holdout already opened.')
    rows = [r for r in measurements(root, phase) if r['kernel'].startswith('chase')]
    models = []
    for size in sorted({r['bytes'] for r in rows}):
        rs = [r for r in rows if r['bytes'] == size]
        if family == 'lat':
            steps = sorted({r['steps'] for r in rs})
            n1, n4 = steps
            t1 = [r['gpu_ns'] for r in rs if r['steps'] == n1]
            t4 = [r['gpu_ns'] for r in rs if r['steps'] == n4]
            slope = (st.median(t4) - st.median(t1)) / (n4-n1)
            intercept = st.median(t1) - slope*n1
            for mult in (2, 3):
                w = (mult*n1-n1)/(n4-n1)
                lo, hi = (1-w)*min(t1)+w*min(t4), (1-w)*max(t1)+w*max(t4)
                center = (1-w)*st.median(t1)+w*st.median(t4)
                margin = max(center*0.05, 2000)
                models.append(dict(bytes=size, steps=mult*n1, prediction_ns=[lo-margin, hi+margin],
                                   slope_ns_per_step=slope, intercept_ns=intercept))
        else:
            axis = 'chains' if family == 'ilp' else 'groups'
            models_by_rep = []
            for rep in range(4):
                rr = [r for r in rs if r['rep'] == rep]
                xs = sorted({r[axis] for r in rr})
                points = [(1/x, st.mean(r['gpu_ns'] for r in rr if r[axis] == x)) for x in xs]
                models_by_rep.append(linear_fit(points))
            for x in ([8] if family == 'ilp' else [16, 256]):
                estimates = [a/x+b for a, b, e in models_by_rep]
                residual = max(e for a, b, e in models_by_rep)
                margin = max(0.1*abs(st.median(estimates)), 2*residual, 2000)
                models.append(dict(bytes=size, **{axis: x}, prediction_ns=[max(0, min(estimates)-margin), max(estimates)+margin],
                                   fits=models_by_rep, model='time = A/parallelism + B',
                                   calibration_us={str(x): st.median(r['gpu_ns'] for r in rs if r[axis] == x)/1000 for x in sorted({r[axis] for r in rs})}))
    out = dict(frozen=stamp(), family=family, calibration_sha256=sha(root / f'{phase}.jsonl'), models=models)
    write(root / f'{family}-predictions.json', out)
    print(json.dumps(out, indent=2))


def report(root, family):
    predictions = read(root / f'{family}-predictions.json')
    complete = read(root / f'{family}-holdout-complete.json')
    check(sha(root / f'{family}-holdout.jsonl') == complete['results_sha256'], 'Holdout changed.')
    rows = measurements(root, family+'-holdout')
    axis = {'lat': 'steps', 'ilp': 'chains', 'groups': 'groups'}[family]
    result = []
    for m in predictions['models']:
        values = [r['gpu_ns'] for r in rows if r['bytes'] == m['bytes'] and r[axis] == m[axis]]
        check(len(values) == 4, 'Incomplete held-out repetitions.')
        lo, hi = min(values), max(values)
        a, b = m['prediction_ns']
        v = 'compatible' if lo >= a and hi <= b else ('rejected' if hi < a or lo > b else 'inconclusive')
        result.append({**m, 'observed_ns': [lo, hi], 'median_ns': st.median(values), 'verdict': v})
    out = dict(family=family, results=result)
    write(root / f'{family}-report.json', out)
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['init', 'prepare', 'run', 'freeze', 'report'])
    ap.add_argument('root', type=Path)
    ap.add_argument('phase', nargs='?')
    args = ap.parse_args()
    root = args.root.resolve()
    if args.action == 'init': initialize(root)
    elif args.action == 'prepare': prepare(root, args.phase)
    elif args.action == 'run': run(root, args.phase)
    elif args.action == 'freeze': freeze(root, args.phase)
    else: report(root, args.phase)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
