import os
import csv,pathlib,json,sys,struct,math
out=[]
for rootname in sys.argv[1:]:
 root=pathlib.Path(rootname)
 graphs={int(r['graph']):r for r in csv.DictReader(open(root/'graphs.tsv'),delimiter='\t')}
 inject=[]
 for g,meta in graphs.items():
  idx=root/f'g{g}.idx'
  rows={r['name']:r for r in csv.DictReader(open(idx),delimiter='\t') if r['name'] in ['fc_out','enc_norm_out']+[f'{kv}cur_injected-{i}' for kv in ['K','V'] for i in range(5)]}
  if len(rows)==12: inject.append((g,meta,rows))
 for i,(g,m,rows) in enumerate(inject):
  width=int(m['n_tokens'])
  if width not in (4,8) or i+width>=len(inject): continue
  seq=inject[i+1:i+width+1]
  if [int(q[1]['n_tokens']) for q in seq] != list(range(1,width))+[width] or any(q[1]['pos0']!=m['pos0'] for q in seq): continue
  full=(root/f'g{g}.bin').read_bytes()
  for pg,pm,prows in seq:
   n=int(pm['n_tokens']); partial=(root/f'g{pg}.bin').read_bytes(); results={}
   for name,r in rows.items():
    pr=prows[name]
    for record,w in [(r,width),(pr,n)]:
     assert record['type']=='f32'
     ne=[int(record['ne'+str(i)]) for i in range(4)]
     nb=[int(record['nb'+str(i)]) for i in range(4)]
     assert nb[0]==4 and all(nb[j]==nb[j-1]*ne[j-1] for j in range(1,4)),(name,ne,nb)
     assert ne==([5120,w,1,1] if name in ['fc_out','enc_norm_out'] else [128,8,w,1]),(name,ne)
    sz=int(pr['nbytes']); a=full[int(r['off']):int(r['off'])+sz]; b=partial[int(pr['off']):int(pr['off'])+sz]
    assert int(r['off'])>=0 and int(pr['off'])>=0 and len(a)==len(b)==sz
    aa=struct.unpack('<'+'f'*(sz//4),a); bb=struct.unpack('<'+'f'*(sz//4),b)
    assert all(math.isfinite(x) for x in aa+bb)
    results[name]={'same':a==b,'different_values':sum(x!=y for x,y in zip(aa,bb)),'max_abs':max(abs(x-y) for x,y in zip(aa,bb)), 'f16_same': all(struct.pack('<e',x)==struct.pack('<e',y) for x,y in zip(aa,bb))}
   row=dict(trace=root.name,full=width,prefix=n,pos=int(m['pos0']),passed=sum(v['same'] for v in results.values()),total=len(results),tensors=results);out.append(row)
   print(f'{root.name} {width}->{n}: {row["passed"]}/{row["total"]} tensors byte-identical; fc mismatches {results["fc_out"]["different_values"]}, K/V f16 exact {sum(v["f16_same"] for k,v in results.items() if "injected" in k)}/10')
for line in ['q4','ud']:
 rows=[r for r in out if '-'+line+'-' in r['trace']]
 assert {(r['full'],r['prefix']) for r in rows} >= {(4,i) for i in range(1,5)} | {(8,i) for i in range(1,9)}
 for pair in [(4,3),(8,6),(8,7)]:
  selected=[r for r in rows if (r['full'],r['prefix'])==pair]
  assert selected and all(r['passed']==12 for r in selected)
json.dump(out,open(pathlib.Path(os.environ.get('OUT', '/Users/troff/play/kvquant-experiments/results/work-elimination-20260928'))/'inject-probe-comparison.json','w'),indent=2)
