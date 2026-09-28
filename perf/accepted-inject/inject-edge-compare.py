import os
import pathlib,json,re
r=pathlib.Path(os.environ.get('OUT', '/Users/troff/play/kvquant-experiments/results/work-elimination-20260928'))
rows=[]
for line in ['q4','ud']:
 for depth in [3,7]:
  tag=f'inject-edge-{line}-d{depth}'
  a=json.load(open(r/(tag+'-0.json')));b=json.load(open(r/(tag+'-1.json')))
  assert len(a)==len(b)==4
  for i,(aa,bb) in enumerate(zip(a,b)):
   assert 'error' not in aa and 'error' not in bb
   for k in ['content','tokens']: assert aa.get(k)==bb.get(k),(tag,i,k)
   for k in ['prompt_n','predicted_n','draft_n','draft_n_accepted','cache_n']: assert aa['timings'][k]==bb['timings'][k],(tag,i,k)
  assert a[0]['timings']['prompt_n']==907 and a[0]['timings']['predicted_n']==300
  assert a[1]['timings']['prompt_n']>1088 and a[2]['timings']['cache_n']>1088 and a[3]['timings']['cache_n']>1088
  logs=[(r/(tag+f'-{arm}.server.log')).read_text() for arm in [0,1]]
  ring=[re.findall(r'inject-ring: (.*)',l) for l in logs];assert ring[0] and ring[0]==ring[1],(tag,'ring',ring)
  traces=[re.findall(r'dflash-trace (.*)',l) for l in logs];assert traces[0] and traces[0]==traces[1],(tag,'features/lattice')
  counts=[re.search(r'inject-summary: total=(\d+) injected=(\d+) avoided=(\d+) small_total=(\d+) small_injected=(\d+)',l) for l in logs]
  assert all(counts)
  counts=[list(map(int,m.groups())) for m in counts]
  assert counts[0][0]==counts[1][0] and counts[0][2]==0 and counts[1][2]>0
  row=dict(line=line,depth=depth,ring=ring[0],trace_events=len(traces[0]),counts=counts,requests=[dict(sha256=d['content_sha256'],timings=d['timings']) for d in a]);rows.append(row)
  print(f'{tag}: 4/4 requests exact, {len(ring[0])} ring rebuilds and {len(traces[0])} feature/lattice events identical, avoided={counts[1][2]} rows')
assert len(rows)==4
print('16/16 edge requests passed')
json.dump(rows,open(r/'inject-edge-summary.json','w'),indent=2)
