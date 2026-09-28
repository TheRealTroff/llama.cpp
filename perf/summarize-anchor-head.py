#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

out = Path(sys.argv[1]) if len(sys.argv)>1 else Path('/Users/troff/play/kvquant-experiments/results/work-elimination-20260928')
results = {}
for line in ['q4','ud']:
    for depth in [3,7]:
        rows=[]
        for p in sorted(out.glob(f'anchor-perf-{line}-d{depth}-*.json')):
            d=json.load(p.open())[0]
            prof={m[0]:dict(n=int(m[1]),ms=float(m[2])) for m in re.findall(r'spec-prof (\S+)\s+n =\s+(\d+), avg =\s+([\d.]+) ms',p.with_suffix('.server.log').read_text())}
            assert d['timings']['predicted_n']==300, (p, 'expected 300 predicted tokens')
            for counter in ['draft_call','dec_syn_tg']:
                assert counter in prof and prof[counter]['n']>0 and prof[counter]['ms']>0, (p,counter,prof)
            row=dict(file=p.name,arm=int(p.stem[-1]),text_sha=hashlib.sha256(d['content'].encode()).hexdigest(),token_sha=hashlib.sha256(json.dumps(d['tokens']).encode()).hexdigest(),timings=d['timings'],prof=prof)
            row['round_ms']=sum(prof[k]['ms'] for k in ['draft_call','dec_syn_tg'])
            rows.append(row)
        assert len(rows)==4,(line,depth,len(rows))
        assert [r['arm'] for r in rows]==[0,1,1,0], (line,depth,'expected ABBA order')
        assert all(sum(r['arm']==a for r in rows)==2 for a in [0,1])
        assert len({r['token_sha'] for r in rows})==1, 'token mismatch'
        assert len({r['text_sha'] for r in rows})==1, 'text mismatch'
        assert len({(r['timings']['draft_n'],r['timings']['draft_n_accepted']) for r in rows})==1,'acceptance mismatch'
        aggregate={}
        for key in ['predicted_ms','draft_call_ms','round_ms']:
            def value(r):
                if key=='predicted_ms': return r['timings'][key]
                if key=='draft_call_ms': return r['prof']['draft_call']['ms']
                return r[key]
            means=[statistics.mean(value(r) for r in rows if r['arm']==a) for a in [0,1]]
            aggregate[key]=dict(base=means[0],candidate=means[1],change_percent=100*(means[1]/means[0]-1))
        results[f'{line}-w{depth+1}']=dict(runs=rows,aggregate=aggregate)
print(json.dumps(results,indent=2))
