#!/usr/bin/env python3
"""A frozen calibration -> prediction -> holdout protocol. See prediction-lab.md."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREFIXES = ('GGML_', 'LLAMA_', 'MTL_', 'TURBO_', 'PICK_', 'DYLD_')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
TIMING = re.compile(r'(\d+) runs\s+-\s+([\d.]+) us/run')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    # Exclusive creation preserves failed attempts and prevents retroactive replacement.
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(PREFIXES)}


def command_text(argv, cwd=None):
    return subprocess.check_output(argv, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def fingerprint(tree):
    files = {tree / 'build/bin/test-backend-ops', tree / 'build/bin/llama-server'}
    files.update(p.resolve() for p in (tree / 'build').rglob('*.dylib'))
    files.update(p.resolve() for p in (tree / 'build').rglob('*.metallib'))
    files.update(tree / 'perf' / n for n in (
        'pick.sh', 'run-w8-decomp.sh', 'census-groups.py', 'kernel-census.py', 'metalprof-buckets.py'))
    return {str(p): digest(p) for p in sorted(files)}


def initialize(run, protocol, tree):
    tree = tree.resolve()
    p = read(protocol)
    require(p['blocks'] >= 4, 'At least four blocks are required.')
    require(p['warmup_per_arm'] >= 1, 'Each arm requires a discarded warmup.')
    require(p['arms']['joint']['probe'] == 2 and p['arms']['joint']['pad'] > 0, 'Invalid joint arm.')
    fp = fingerprint(tree)
    provenance = {
        'created': now(), 'tree': str(tree), 'files': fp,
        'runner_sha256': digest(__file__),
        'commit': command_text(['git', 'rev-parse', 'HEAD'], tree),
        'branch': command_text(['git', 'branch', '--show-current'], tree),
        'status': command_text(['git', 'status', '--short'], tree),
        'source_diff_sha256': hashlib.sha256(command_text([
            'git', 'diff', 'HEAD', '--', 'ggml', 'src', 'tests', 'common', 'tools', 'cmake', 'CMakeLists.txt'], tree).encode()).hexdigest(),
        'os': command_text(['sw_vers']),
        'cpu': command_text(['sysctl', '-n', 'machdep.cpu.brand_string']),
        'metal_toolchain': command_text(['xcrun', 'metal', '--version']),
        'removed_environment_names': sorted(k for k in os.environ if k.startswith(PREFIXES)),
    }
    run.mkdir(parents=True, exist_ok=False)
    save(run / 'protocol.json', p)
    provenance['protocol_sha256'] = digest(run / 'protocol.json')
    save(run / 'provenance.json', provenance)
    with (run / 'runner.py').open('xb') as f:
        f.write(Path(__file__).read_bytes())
    print(f'Initialized {run}; joint arm is unopened in this run. See prior_evidence for earlier observations.')


def load_run(run):
    provenance = read(run / 'provenance.json')
    require(digest(run / 'protocol.json') == provenance['protocol_sha256'], 'Protocol changed; start a new study.')
    require(digest(__file__) == provenance['runner_sha256'], 'Runner changed; start a new study.')
    tree = Path(provenance['tree'])
    require(fingerprint(tree) == provenance['files'], 'Build or graph harness changed; start a new study.')
    return read(run / 'protocol.json'), tree


@contextlib.contextmanager
def gpu_session():
    with open('/tmp/llama-prediction-lab.lock', 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another prediction-lab session is running.')
        processes = command_text(['ps', '-axo', 'pid=,comm='])
        busy = [ln for ln in processes.splitlines() if ln.split() and
                Path(ln.split(maxsplit=1)[1]).name in ('llama-server', 'llama-bench', 'test-backend-ops', 'gpudebug')]
        require(not busy, 'GPU work is already running; leave it alone and retry later: ' + '; '.join(busy))
        awake = subprocess.Popen(['caffeinate', '-dimsu', '-w', str(os.getpid())])
        try:
            yield
        finally:
            awake.terminate()
            awake.wait()


def execute(argv, env, cwd, log, timeout):
    with log.open('x') as f:
        p = subprocess.Popen(argv, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            raise
    require(code == 0, f'Command exited {code}; see {log}')
    return ANSI.sub('', log.read_text(errors='replace'))


def arm_env(p, arm):
    a = p['arms'][arm]
    return {**p['env'], 'GGML_MM_SKINNY_PROBE': str(a['probe']), 'GGML_MM_SKINNY_SMEM_PAD': str(a['pad'])}


def filter_for(shape):
    return ('type_a=q4_0_soa,type_b=f32,m={m},n={n},k={k},'.format(**shape) + r'bs=\[1,1\],nr=\[1,1\]')


def pipeline_for(p, arm):
    return p['kernel'] + f"_ne12=1_r2=1_r3=1_bsp=2_probe={p['arms'][arm]['probe']}_rp=0"


def parse_micro(text, pipeline, mode):
    require('Apple M4 Pro' in text, 'This study is scoped to Apple M4 Pro.')
    routes = re.findall(r"compiling pipeline: base = '([^']+)', name = '([^']+)'", text)
    matmuls = [name for base, name in routes if base.startswith(('kernel_mul_mm', 'kernel_mul_mv'))]
    require(matmuls == [pipeline], f'Wrong or missing route: expected {pipeline}; got {matmuls}')
    if mode == 'test':
        counts = re.findall(r'(\d+)/(\d+) tests passed', text)
        require(counts == [('1', '1')], f'Correctness must run exactly one passing case, got {counts}')
        return {'passed': 1, 'pipeline': pipeline}
    matches = TIMING.findall(text)
    require(len(matches) == 1, f'Expected one timing row, got {matches}')
    n, us = int(matches[0][0]), float(matches[0][1])
    require(n > 0 and math.isfinite(us) and us > 0, 'Invalid timing.')
    return {'us': us, 'internal_runs': n, 'pipeline': pipeline}


def micro(run, p, tree, folder, index, arm, mode='perf'):
    shape = p['correctness_shape'] if mode == 'test' else p['shape']
    argv = [str(tree / 'build/bin/test-backend-ops'), mode, '-o', 'MUL_MAT', '-b', 'MTL0', '-p', filter_for(shape)]
    env = arm_env(p, arm)
    log = folder / f'{index:03d}-{arm}-{mode}.log'
    save(log.with_suffix('.command.json'), {'argv': argv, 'environment': env, 'started': now(), 'mode': mode})
    text = execute(argv, {**clean_env(), **env}, tree, log, p['timeout_seconds'])
    record = {**parse_micro(text, pipeline_for(p, arm), mode), 'arm': arm, 'log': str(log), 'log_sha256': digest(log), 'finished': now()}
    save(log.with_suffix('.result.json'), record)
    print(f"  {arm}: {record.get('us', 'PASS')} {'us' if mode == 'perf' else ''}", flush=True)
    return record


def block_ratios(records, p):
    require(records[0]['arm'] == records[-1]['arm'] == 'base', 'Block requires bracketing controls.')
    a, b = records[0]['us'], records[-1]['us']
    control = (a + b) / 2
    drift = abs(b - a) / control
    require(drift <= p['max_bracket_drift'], f'Bracket drift {drift:.1%} exceeds the frozen limit.')
    ratios = {}
    for arm in {r['arm'] for r in records[1:-1]}:
        ratios[arm] = statistics.mean(r['us'] for r in records[1:-1] if r['arm'] == arm) / control
    return {'control_us': control, 'drift': drift, 'ratios': ratios, 'records': records}


def check_controls(blocks, p):
    controls = [r['us'] for b in blocks for r in (b['records'][0], b['records'][-1])]
    spread = (max(controls) - min(controls)) / statistics.median(controls)
    require(spread <= p['max_control_spread'], f'Control spread {spread:.1%} exceeds the frozen limit.')
    return statistics.median(controls)


def measure(run, p, tree, phase):
    require(not (run / 'predictions.json').exists() or phase == 'holdout', 'Calibration is already frozen.')
    prediction = None
    if phase == 'holdout':
        prediction = load_predictions(run)
    folder = run / phase
    folder.mkdir(exist_ok=False)
    save(folder / 'started.json', {'started': now(), 'phase': phase})
    # Warmups are discarded and belong to their phase; never warm up the holdout early.
    arms = ('base', 'cached', 'padded') if phase == 'calibration' else ('base', 'joint')
    index = 0
    if phase == 'calibration':
        for arm in ('base', 'padded'):
            micro(run, p, tree, folder, index, arm, 'test')
            index += 1
    for arm in arms:
        for _ in range(p['warmup_per_arm']):
            micro(run, p, tree, folder, index, arm)
            index += 1
    blocks = []
    for k in range(p['blocks']):
        order = (['base', 'cached', 'padded', 'base'] if k % 2 == 0 else ['base', 'padded', 'cached', 'base'])
        if phase == 'holdout':
            order = ['base', 'joint', 'joint', 'base']
        print(f'{phase} block {k + 1}/{p["blocks"]}: {order}', flush=True)
        records = []
        for arm in order:
            records.append(micro(run, p, tree, folder, index, arm))
            index += 1
        block = block_ratios(records, p)
        save(folder / f'block-{k}.json', block)
        blocks.append(block)
    control = check_controls(blocks, p)
    if prediction:
        shift = abs(control / prediction['calibration_control_us'] - 1)
        require(shift <= p['max_phase_shift'], f'Operating point moved {shift:.1%}; holdout is inconclusive.')
    save(folder / 'complete.json', {'finished': now(), 'blocks': blocks, 'control_us': control})


def model_ranges(blocks, margin):
    values = {'additive': [], 'proportional': [], 'cache_relieves_padding': []}
    for b in blocks:
        c, p = b['ratios']['cached'], b['ratios']['padded']
        require(p > 1 + margin, 'Padding effect is too small to discriminate these models.')
        values['additive'].append(c + p - 1)
        values['proportional'].append(c * p)
        values['cache_relieves_padding'].extend([c, c + 0.5 * (p - 1)])
    return {k: [min(v) - margin, max(v) + margin] for k, v in values.items()}


def freeze(run, p):
    require(not (run / 'holdout').exists(), 'Holdout was already opened; predictions cannot be retrospective.')
    calibration = read(run / 'calibration/complete.json')
    blocks = calibration['blocks']
    require(len(blocks) == p['blocks'], 'Incomplete calibration.')
    for b in blocks:
        for r in b['records']:
            require(digest(r['log']) == r['log_sha256'], 'Calibration log changed.')
    check_controls(blocks, p)
    ranges = model_ranges(blocks, p['prediction_margin'])
    padded = [b['ratios']['padded'] for b in blocks]
    pred = {
        'frozen': now(), 'protocol_sha256': digest(run / 'protocol.json'),
        'calibration_sha256': digest(run / 'calibration/complete.json'),
        'calibration_control_us': calibration['control_us'],
        'models': ranges,
        'graph_padding_ratio': [min(padded) - p['prediction_margin'], max(padded) + p['prediction_margin']],
        'interpretation': 'Ranges are prespecified operational acceptance bands, not statistical confidence intervals. Overlap can leave multiple models compatible.',
    }
    save(run / 'predictions.json', pred)
    save(run / 'prediction-seal.json', {'sha256': digest(run / 'predictions.json'), 'created': now()})
    print(json.dumps(pred, indent=2))


def load_predictions(run):
    require(digest(run / 'predictions.json') == read(run / 'prediction-seal.json')['sha256'], 'Predictions changed after freezing.')
    pred = read(run / 'predictions.json')
    require(digest(run / 'protocol.json') == pred['protocol_sha256'], 'Protocol changed after freezing.')
    require(digest(run / 'calibration/complete.json') == pred['calibration_sha256'], 'Calibration changed after freezing.')
    return pred


def verdict(observed, predicted):
    lo, hi = observed
    a, b = predicted
    if lo >= a and hi <= b:
        return 'compatible'
    if hi < a or lo > b:
        return 'rejected'
    return 'inconclusive'


def report(run):
    pred = load_predictions(run)
    result = read(run / 'holdout/complete.json')
    ratios = [b['ratios']['joint'] for b in result['blocks']]
    observed = [min(ratios), max(ratios)]
    out = {'observed_joint_ratio': observed, 'median': statistics.median(ratios),
           'models': {k: {'prediction': band, 'verdict': verdict(observed, band)} for k, band in pred['models'].items()},
           'scope': 'Synthetic probe; wrong numerical output. No production speedup or hardware mechanism established.'}
    print(json.dumps(out, indent=2))
    return out


def graph_commands(run, p, tree):
    load_predictions(run)
    g = p['graph']
    for i, arm in enumerate(g['arms']):
        require(p['arms'][arm]['correct_output'], 'Wrong-output arms cannot enter graph transfer.')
        env = {
            'B': str(tree), 'OUT': str(run / 'graph'), 'TAG': f'graph-{i}-{arm}',
            'LINES': g['line'], 'DEPTHS': str(g['depth']), 'KV': g['kv'],
            'NPRED': str(g['n_predict']), 'PORT': str(g['port']), 'STEPS': 'anchor metalgroups',
            'EXTRA_ENV': ' '.join(f'{k}={v}' for k, v in arm_env(p, arm).items()),
            'PICK_CHAT_DIR': str(run / 'graph/chat'),
        }
        yield arm, env, ['bash', str(tree / 'perf/run-w8-decomp.sh')]


def canonical_member(key):
    parts = key.split()
    require(len(parts) == 6, f'Invalid group member: {key}')
    shapes = []
    for dims in parts[3:]:
        dims = dims.split(',')
        require(1 <= len(dims) <= 4 and all(v.isdigit() for v in dims), f'Invalid member dimensions: {key}')
        shapes.append(','.join(dims + ['1'] * (4 - len(dims))))
    return ' '.join(parts[:3] + shapes)


def graph_metrics(folder, tag, p, tree, arm):
    g = p['graph']
    prefix = folder / f'{tag}-{g["line"]}-d{g["depth"]}'
    replies = [read(str(prefix) + f'-{step}.json') for step in ('anchor', 'metalgroups')]
    for r in replies:
        require('error' not in r and r.get('timings', {}).get('predicted_n') == g['n_predict'], 'Incomplete graph completion.')
    require(replies[0]['content'] == replies[1]['content'], 'Profiling changed the output; graph comparison invalid.')
    for step in ('anchor', 'metalgroups'):
        log = Path(str(prefix) + f'-{step}.server.log').read_text(errors='replace')
        require(f"name = '{pipeline_for(p, arm)}'" in log, 'Graph did not compile the expected pipeline.')
        require(not re.search(r'untimed groups = [1-9]', log), 'Some concurrency groups were not timed.')
    spec = importlib.util.spec_from_file_location('groups', tree / 'perf/census-groups.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    groups, members, _, _ = module.parse_mode2(str(prefix) + '-metalgroups.server.log')
    members = {gid: [canonical_member(k) for k in keys] for gid, keys in members.items()}
    target = canonical_member(g['target_member'])
    targets = {gid: v for gid, v in groups.items() if target in members.get(gid, [])}
    require(targets, 'No matching width-8 concurrency group.')
    require(all(len(members[gid]) == v['n'] for gid, v in targets.items()), 'Incomplete group membership.')
    signatures = sorted([sorted(members[gid]) for gid in targets])
    count = sum(v['count'] for v in targets.values())
    require(count > 0, 'No target calls.')
    return {'target_us': sum(v['total'] for v in targets.values()) * 1000 / count,
            'signatures': signatures, 'calls': count,
            'output_sha256': hashlib.sha256(replies[0]['content'].encode()).hexdigest(),
            'tokens_per_second': replies[0]['timings']['predicted_per_second'],
            'draft_n': replies[0]['timings'].get('draft_n')}


def graph_run(run, p, tree):
    folder = run / 'graph'
    folder.mkdir(exist_ok=False)
    records = []
    for i, (arm, env, argv) in enumerate(graph_commands(run, p, tree)):
        print(f'graph {i + 1}/4: {arm}', flush=True)
        save(folder / f'command-{i}.json', {'argv': argv, 'environment': env, 'started': now()})
        execute(argv, {**clean_env(), **env}, tree, folder / f'run-{i}.log', 1800)
        r = graph_metrics(folder, env['TAG'], p, tree, arm)
        r['arm'] = arm
        save(folder / f'result-{i}.json', r)
        records.append(r)
    for field in ('signatures', 'calls', 'output_sha256', 'draft_n'):
        require(all(r[field] == records[0][field] for r in records), f'Graph {field} changed between arms.')
    control = (records[0]['target_us'] + records[-1]['target_us']) / 2
    require(abs(records[0]['target_us'] - records[-1]['target_us']) / control <= p['max_bracket_drift'], 'Graph controls drifted.')
    observed = sorted(r['target_us'] / control for r in records if r['arm'] == 'padded')
    predicted = load_predictions(run)['graph_padding_ratio']
    out = {'finished': now(), 'records': records, 'padding_ratio': observed, 'prediction': predicted,
           'verdict': verdict(observed, predicted), 'scope': 'Group wall tests isolated-to-graph transfer. Unprofiled throughput is reported separately.'}
    save(folder / 'complete.json', out)
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['init', 'calibrate', 'freeze', 'holdout', 'report', 'graph-plan', 'graph'])
    ap.add_argument('run', type=Path)
    ap.add_argument('--protocol', type=Path, default=HERE / 'prediction-study.json')
    ap.add_argument('--tree', type=Path, default=HERE.parent)
    args = ap.parse_args()
    run = args.run.resolve()
    if args.action == 'init':
        initialize(run, args.protocol, args.tree)
        return
    p, tree = load_run(run)
    if args.action == 'freeze':
        freeze(run, p)
    elif args.action == 'report':
        report(run)
    elif args.action == 'graph-plan':
        print(json.dumps([{'arm': a, 'environment': e, 'argv': cmd} for a, e, cmd in graph_commands(run, p, tree)], indent=2))
    else:
        with gpu_session():
            if args.action == 'graph':
                graph_run(run, p, tree)
            else:
                measure(run, p, tree, 'calibration' if args.action == 'calibrate' else 'holdout')
                if args.action == 'holdout':
                    save(run / 'holdout/report.json', report(run))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
