#!/usr/bin/env python3
import json
import re
import statistics
import sys
from pathlib import Path

args = [arg for arg in sys.argv[1:] if not arg.startswith('--')]
out = Path(args[0] if args else '/Users/troff/play/kvquant-experiments/results/work-elimination-20260928')
require_all = '--require-all' in sys.argv
report = {'micro': {}, 'correctness': {}, 'perf': {}, 'adaptive': {}}
for width in [4, 8]:
    for blocks in [1, 3]:
        values = {'base': [], 'path': []}
        for name in out.glob(f'selector-micro-w{width}-b{blocks}-*.log'):
            text = name.read_text()
            match = re.search(r'arm=(base|path).* us=([\d.]+)', text)
            if match:
                values[match[1]].append(float(match[2]))
        if all(values.values()):
            a, b = [statistics.mean(values[k]) for k in ['base', 'path']]
            report['micro'][f'w{width}-b{blocks}'] = dict(values=values, base_us=a, path_us=b, change_pct=(b/a-1)*100)

for prefix in ['check', 'switch', 'mixed']:
    for line in ['q4', 'ud']:
        for depth in [3, 7]:
            names = [out/f'selector-{prefix}-{line}-d{depth}-{arm}' for arm in [0, 1]]
            if not all(p.with_suffix('.json').exists() for p in names):
                continue
            data = [json.loads(p.with_suffix('.json').read_text()) for p in names]
            assert len(data[0]) == len(data[1]) and data[0], f'{names}: missing or unequal cases'
            logs = [p.with_suffix('.server.log').read_text() for p in names]
            keys = ['predicted_n', 'draft_n', 'draft_n_accepted']
            checks = []
            for a, b in zip(*data):
                assert a.get('tokens') and a['tokens'] == b.get('tokens'), f'{names}: token mismatch or missing tokens'
                assert isinstance(a.get('content'), str) and a['content'] == b.get('content'), f'{names}: text missing or unequal'
                for key in keys:
                    assert key in a['timings'] and key in b['timings'], f'{names}: missing {key}'
                    assert a['timings'][key] == b['timings'][key], f'{names}: {key} mismatch'
                checks.append(dict(tokens=a.get('tokens') == b.get('tokens'),
                    text=a.get('content') == b.get('content'),
                    counts={k: [a['timings'].get(k), b['timings'].get(k)] for k in keys},
                    token_sha256=a['_case']['token_sha256']))
            audits = [re.findall(r'dflash-selector-audit (.*)', s) for s in logs]
            confs = [re.findall(r'dflash-conf (.*)', s) for s in logs]
            assert audits[0] and audits[1] and audits[0] == audits[1], f'{names}: score audits missing or unequal'
            assert confs[0] and confs[1] and confs[0] == confs[1], f'{names}: confidences missing or unequal'
            mode_changes = re.findall(r'set_dflash_selector_path: value = (\d)', logs[1])
            if prefix == 'switch':
                assert mode_changes == ['1', '0', '1'], f'{names}: greedy/heated/greedy modes not observed'
            report['correctness'][f'{prefix}-{line}-d{depth}'] = dict(cases=checks,
                audit_rows=[len(a) for a in audits], exact_consumed_scores=audits[0] == audits[1],
                exact_logged_confidences=confs[0] == confs[1],
                mode_changes=mode_changes)

for line in ['q4', 'ud']:
    for depth in [3, 7]:
        records = []
        for i, arm in enumerate([0, 1, 1, 0], 1):
            p = out/f'selector-perf-{line}-d{depth}-{i}-{arm}.json'
            if not p.exists():
                continue
            d = json.loads(p.read_text())[0]
            log = p.with_suffix('.server.log').read_text()
            prof = dict((k, float(v)) for k, v in re.findall(r'spec-prof (\S+)\s+n =\s+\d+, avg =\s+([\d.]+) ms', log))
            records.append(dict(run=i, arm=arm, timings=d['timings'], case=d['_case'], prof=prof))
        if len(records) == 4:
            means = {arm: statistics.mean(r['timings']['predicted_ms'] for r in records if r['arm'] == arm) for arm in [0, 1]}
            report['perf'][f'{line}-d{depth}'] = dict(records=records, predicted_ms=means,
                change_pct=(means[1]/means[0]-1)*100,
                same_tokens=len({r['case']['token_sha256'] for r in records}) == 1,
                same_counts=len({(r['timings'].get('predicted_n'),r['timings'].get('draft_n'),r['timings'].get('draft_n_accepted')) for r in records}) == 1)
            assert report['perf'][f'{line}-d{depth}']['same_tokens'], f'{line} d{depth}: timing token mismatch'
            assert report['perf'][f'{line}-d{depth}']['same_counts'], f'{line} d{depth}: timing count mismatch'
for line in ['q4', 'ud']:
    names = [out/f'selector-adaptive-{line}-{run}-{arm}' for run, arm in [(1, 0), (2, 1), (3, 0)]]
    if not all(p.with_suffix('.json').exists() for p in names):
        continue
    data = [json.loads(p.with_suffix('.json').read_text()) for p in names]
    assert all(len(d) == 1 and d[0].get('tokens') for d in data), f'{line}: missing adaptive cases'
    data = [d[0] for d in data]
    logs = [p.with_suffix('.server.log').read_text() for p in names]
    audits = [re.findall(r'dflash-selector-audit (.*)', s) for s in logs]
    confs = [re.findall(r'dflash-conf (.*)', s) for s in logs]
    assert all(audits) and audits[0] == audits[1] == audits[2], f'{line}: adaptive audit mismatch'
    assert all(confs) and confs[0] == confs[1] == confs[2], f'{line}: adaptive confidence mismatch'
    for d in data[1:]:
        assert d['tokens'] == data[0]['tokens'], f'{line}: adaptive token mismatch'
        assert isinstance(d.get('content'), str) and d['content'] == data[0].get('content'), f'{line}: adaptive text mismatch'
        for key in ['predicted_n', 'draft_n', 'draft_n_accepted']:
            assert key in d['timings'] and key in data[0]['timings'], f'{line}: missing adaptive {key}'
            assert d['timings'][key] == data[0]['timings'][key], f'{line}: adaptive {key} mismatch'
    depths = sorted({len(row.split(' ids=')[1].split(',')) for row in audits[1]})
    assert 3 in depths and 7 in depths, f'{line}: both adaptive depths not exercised'
    assert re.findall(r'set_dflash_selector_path: value = (\d)', logs[1]) == ['1'], f'{line}: adaptive path not enabled'
    report['adaptive'][line] = dict(exact_tokens_text_counts_audits_confidence=True,
        audited_rounds=[len(a) for a in audits], draft_depths=depths,
        records=[dict(case=d['_case'], timings=d['timings']) for d in data])

report['correctness_complete'] = len(report['correctness']) == 8
report['timing_complete'] = len(report['perf']) == 4
report['adaptive_complete'] = len(report['adaptive']) == 2
if require_all:
    assert report['correctness_complete'], 'Missing completed correctness pairs'
    assert report['timing_complete'], 'Missing balanced timing groups'
    assert report['adaptive_complete'], 'Missing adaptive smoke groups'
(out/'selector-summary.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
