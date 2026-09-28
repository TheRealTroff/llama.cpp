import os
import csv,pathlib,json,struct,math,re
root=pathlib.Path(os.environ.get('OUT', '/Users/troff/play/kvquant-experiments/results/work-elimination-20260928'))
names=['fc_out','enc_norm_out']+[f'{kv}cur_injected-{i}' for kv in ['K','V'] for i in range(5)]
def read_graphs(path):
 out=[]
 for m in csv.DictReader(open(path/'graphs.tsv'),delimiter='\t'):
  g=int(m['graph']);rows={r['name']:r for r in csv.DictReader(open(path/f'g{g}.idx'),delimiter='\t') if r['name'] in names}
  if not rows: continue
  assert len(rows)==12,(g,rows.keys())
  data=(path/f'g{g}.bin').read_bytes(); tensors={}
  for name,r in rows.items():
   ne=[int(r['ne'+str(i)]) for i in range(4)];nb=[int(r['nb'+str(i)]) for i in range(4)]
   assert r['type']=='f32' and nb[0]==4 and all(nb[i]==nb[i-1]*ne[i-1] for i in range(1,4))
   assert ne==([5120,int(m['n_tokens']),1,1] if name in names[:2] else [128,8,int(m['n_tokens']),1])
   off=int(r['off']);size=int(r['nbytes']);assert off>=0
   b=data[off:off+size];assert len(b)==size
   assert all(math.isfinite(x) for (x,) in struct.iter_unpack('<f',b))
   tensors[name]=b
  out.append((m,tensors))
 assert out
 return out
results=[]
for line in ['q4','ud']:
 for depth in [3,7]:
  label=f'inject-gate-{line}-d{depth}'
  a=read_graphs(root/(label+'-0.trace'));b=read_graphs(root/(label+'-1.trace'))
  assert len(a)==len(b),(label,len(a),len(b))
  saved=0;compacted=0;ntensors=0
  for (am,at),(bm,bt) in zip(a,b):
   assert am['pos0']==bm['pos0'] and am['seq_ids']==bm['seq_ids']
   na=int(am['n_tokens']);nb=int(bm['n_tokens']);assert nb<=na
   if nb<na: assert (na,nb) in [(4,3),(8,6),(8,7)];compacted+=1;saved+=na-nb
   for name in names:
    assert at[name][:len(bt[name])]==bt[name],(label,am['pos0'],na,nb,name)
    ntensors+=1
  da=json.load(open(root/(label+'-0.json')))[0];db=json.load(open(root/(label+'-1.json')))[0]
  for key in ['content','tokens']: assert da.get(key)==db.get(key),(label,key)
  for key in ['prompt_n','predicted_n','draft_n','draft_n_accepted']: assert da['timings'][key]==db['timings'][key],(label,key)
  assert compacted>0
  row=dict(line=line,depth=depth,graphs=len(a),tensors=ntensors,compacted=compacted,avoided=saved,sha256=da['content_sha256'],timings=da['timings']);results.append(row)
  print(f'{label}: {ntensors}/{ntensors} retained tensors exact, {compacted} compacted calls, {saved} avoided rows, output/acceptance identical')
assert len(results)==4
print('4/4 request cases passed')
json.dump(results,open(root/'inject-gate-summary.json','w'),indent=2)
