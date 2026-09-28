import os
import pathlib,json,re,statistics
r=pathlib.Path(os.environ.get('OUT', '/Users/troff/play/kvquant-experiments/results/work-elimination-20260928'));out=[]
for line in ['q4','ud']:
 for depth in [3,7]:
  runs=[]
  for rep,arm in enumerate([0,1,1,0],1):
   tag=f'inject-time-{line}-d{depth}-r{rep}-{arm}'
   d=json.load(open(r/(tag+'.json')))[0];assert 'error' not in d and d['timings']['predicted_n']==300
   log=(r/(tag+'.server.log')).read_text()
   assert 'inject-prefix:' not in log and 'dflash-trace' not in log and 'LLAMA_TRACE_DUMP active' not in log
   m=re.search(r'inject-summary: total=(\d+) injected=(\d+) avoided=(\d+) small_total=(\d+) small_injected=(\d+)',log);assert m
   counts=list(map(int,m.groups()))
   assert (counts[2]>0)==bool(arm)
   runs.append(dict(arm=arm,rep=rep,wall_ms=1000*d['wall_seconds'],counts=counts,timings=d['timings'],sha256=d['content_sha256'],tokens=d.get('tokens')))
  for x in runs[1:]:
   assert x['sha256']==runs[0]['sha256'] and x['tokens']==runs[0]['tokens']
   for k in ['prompt_n','predicted_n','draft_n','draft_n_accepted']:assert x['timings'][k]==runs[0]['timings'][k]
  av={}
  for arm in [0,1]:
   rr=[x for x in runs if x['arm']==arm]
   assert rr[0]['counts']==rr[1]['counts']
   av[arm]=dict(wall_ms=statistics.mean(x['wall_ms'] for x in rr),gen_ms=statistics.mean(x['timings']['predicted_ms'] for x in rr),prompt_ms=statistics.mean(x['timings']['prompt_ms'] for x in rr),counts=rr[0]['counts'])
  delta={k:100*(av[1][k]/av[0][k]-1) for k in ['wall_ms','gen_ms','prompt_ms']}
  row=dict(line=line,depth=depth,means=av,delta_percent=delta,runs=runs);out.append(row)
  print(f'{line} d{depth}: wall {av[0]["wall_ms"]:.2f}->{av[1]["wall_ms"]:.2f}ms ({delta["wall_ms"]:+.3f}%), generation {av[0]["gen_ms"]:.2f}->{av[1]["gen_ms"]:.2f}ms ({delta["gen_ms"]:+.3f}%), rows {av[1]["counts"]}')
assert len(out)==4
print('16/16 fresh-process output/count gates passed; ABBA x1 per line/depth')
json.dump(out,open(r/'inject-timing-summary.json','w'),indent=2)
