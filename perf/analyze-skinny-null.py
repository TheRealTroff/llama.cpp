#!/usr/bin/env python3
"""Score identical-control runs against their saved, prespecified limits."""
from pathlib import Path
import hashlib
import json
import math
import statistics as st
import sys

root=Path(sys.argv[1])
protocol=json.loads((root/'protocol.json').read_text())
allrows=[]
pairs=[]
for process in range(protocol['processes']):
    path=root/f'p{process}.jsonl'
    complete=json.loads((root/f'p{process}-complete.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==complete['results_sha256']
    rows=[x for x in map(json.loads,path.read_text().splitlines()) if x['kind']=='measurement']
    allrows+=rows
    for window,pad in protocol['cells']:
        for pair in range(protocol['pairs_per_cell_per_process']):
            a,b=[next(x for x in rows if (x['window'],x['pad'],x['pair'],x['label'])==(window,pad,pair,label)) for label in 'AB']
            ignore={'id','label','timestamp','gpu_ns','inter_command_gaps_ns'}
            assert {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}
            pairs.append(dict(process=process,window=window,pad=pad,pair=pair,
                              ratio=st.median(b['gpu_ns'])/st.median(a['gpu_ns']),
                              mean_ratio=st.mean(b['gpu_ns'])/st.mean(a['gpu_ns']),
                              order='AB' if rows.index(a)<rows.index(b) else 'BA'))

def geo(xs): return math.exp(st.mean(math.log(x) for x in xs))
def percentile95(xs): return sorted(xs)[math.ceil(.95*len(xs))-1]

processes=[geo([p['ratio'] for p in pairs if p['process']==i]) for i in range(protocol['processes'])]
cells=[]
for window,pad in protocol['cells']:
    selected=[x for x in pairs if (x['window'],x['pad'])==(window,pad)]
    absolute=[st.median(st.median(x['gpu_ns']) for x in allrows if (x['window'],x['pad'],x['process'])==(window,pad,i)) for i in range(protocol['processes'])]
    cells.append(dict(window=window,pad=pad,median_pair_ratio=st.median(x['ratio'] for x in selected),
                      process_median_us=[x/1000 for x in absolute],absolute_spread=max(absolute)/min(absolute)-1,
                      p95_abs_pair_effect=percentile95([abs(x['ratio']-1) for x in selected])))
effects=[abs(p['ratio']-1) for p in pairs]
raw_spikes=sum(abs(v/st.median(x['gpu_ns'])-1)>.05 for x in allrows for v in x['gpu_ns'])
limits=protocol['criteria']
checks=dict(process_effect_within_limit=all(abs(v-1)<=limits['max_abs_process_geomean_effect'] for v in processes),
            cell_effect_within_limit=all(abs(v['median_pair_ratio']-1)<=limits['max_abs_cell_median_effect'] for v in cells),
            p95_pair_effect_within_limit=percentile95(effects)<=limits['p95_abs_pair_effect'],
            max_pair_effect_within_limit=max(effects)<=limits['max_abs_pair_effect'],
            absolute_control_spread_within_limit=all(c['absolute_spread']<=limits['max_absolute_control_spread_across_processes'] for c in cells))
result=dict(process_geomean_ratios=processes,
            mean_based_process_geomean_ratios=[geo([p['mean_ratio'] for p in pairs if p['process']==i]) for i in range(protocol['processes'])],
            second_over_first_geomean=geo([p['ratio'] if p['order']=='AB' else 1/p['ratio'] for p in pairs]),
            cells=cells,p95_absolute_pair_effect=percentile95(effects),max_absolute_pair_effect=max(effects),
            dispatches_over_5pct_from_case_median=raw_spikes,total_dispatches=sum(len(r['gpu_ns']) for r in allrows),
            checks=checks,passed=all(checks.values()),pairs=pairs)
with (root/'analysis.json').open('x') as f: json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='pairs'},indent=2))
