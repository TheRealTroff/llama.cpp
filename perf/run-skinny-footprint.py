#!/usr/bin/env python3
"""Sealed footprint/allocation experiments on the production skinny kernel body."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys

TREE=Path(__file__).resolve().parents[1]
BUILD=TREE/'build-footprint'
FULL='kernel_mul_mm_skinny_q4_0_soa_f32'


def check(ok,message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False); f.write('\n')


def provenance():
    paths=[Path(__file__),TREE/'perf/skinny-footprint.mm',TREE/'perf/build-skinny-footprint.py',
           TREE/'ggml/src/ggml-metal/ggml-metal.metal',BUILD/'experiment.metallib',BUILD/'skinny-footprint']
    return {str(p):sha(p) for p in paths}


def cell(name,w=0,pad=0,**extra):
    return dict(id=name,m=17408,k=5120,window=w,pad=pad,warm='alu',warm_ms=250,prime=8,samples=10,**extra)


def prepare(root,phase):
    check(provenance()==read(root/'provenance.json')['files'],'Source or build changed; start a new study.')
    cases=[]
    if phase in ['cal','holdout']:
        if phase=='holdout': check((root/'predictions.json').exists(),'Freeze predictions before any held-out measurement.')
        ws=[2,8,32,0] if phase=='cal' else [16,64]
        for rep in range(4):
            for w in (ws if rep%2==0 else list(reversed(ws))):
                pads=[0,8192,16384,0] if rep%2==0 else [0,16384,8192,0]
                for index,pad in enumerate(pads): cases.append(cell(f'{phase}-{rep}-{w}-{pad}-{index}',w,pad,rep=rep))
            cases.append(cell(f'{phase}-{rep}-anchor',rep=rep,role='anchor'))
    elif phase=='bridge':
        for rep in range(4):
            arms=[('prod',FULL,0,0),('window-full','skinny_window',0,0),('cached',FULL,2,2),('window-small','skinny_window',0,2),('prod-end',FULL,0,0)]
            if rep%2: arms.reverse()
            for label,kernel,probe,w in arms: cases.append(cell(f'bridge-{rep}-{label}',w,rep=rep,kernel=kernel,probe=probe,arm=label))
    elif phase=='state':
        for rep in range(4):
            modes=['none','same','other','alu']
            if rep%2:modes.reverse()
            for warm in modes:
                item=cell(f'state-{rep}-{warm}',rep=rep,idle_ms=250,role='state')
                item.update(warm=warm,prime=0,samples=10)
                cases.append(item)
    else: raise ValueError('Unknown phase')
    predictions_sha=sha(root/'predictions.json') if phase=='holdout' else None
    write(root/(phase+'-plan.json'),dict(created=now(),cases=cases,predictions_sha256=predictions_sha))
    write(root/(phase+'-seal.json'),dict(plan_sha256=sha(root/(phase+'-plan.json')),files=provenance()))
    print(phase,len(cases),'cases; holdout prediction hash',predictions_sha)


def rows(root,phase):
    return [r for r in map(json.loads,(root/(phase+'.jsonl')).read_text().splitlines()) if r['kind']=='measurement']


def run(root,phase):
    plan=root/(phase+'-plan.json'); seal=read(root/(phase+'-seal.json'))
    check(sha(plan)==seal['plan_sha256'] and provenance()==seal['files'],'Sealed inputs changed.')
    gate=read(root/'code-validation.json')
    check(gate['passed'] and gate['metallib_sha256']==sha(BUILD/'experiment.metallib'),'Code validation missing or stale.')
    data=read(plan)
    if data['predictions_sha256']: check(sha(root/'predictions.json')==data['predictions_sha256'],'Predictions changed.')
    with open('/tmp/llama-latency-experiments.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=[ln for ln in subprocess.check_output(['ps','-axo','pid=,comm='],text=True).splitlines()
              if Path(ln.split(maxsplit=1)[1]).name in ['llama-server','llama-bench','test-backend-ops','gpudebug','skinny-footprint','dependent-loads']]
        check(not busy,'Another GPU experiment is running: '+str(busy))
        env={k:v for k,v in os.environ.items() if not k.startswith(('MTL_','GGML_','LLAMA_','DYLD_'))}
        awake=subprocess.Popen(['caffeinate','-dimsu','-w',str(os.getpid())])
        try:
            with (root/(phase+'.jsonl')).open('x') as out,(root/(phase+'.stderr')).open('x') as err:
                subprocess.run([str(BUILD/'skinny-footprint'),str(BUILD/'experiment.metallib'),str(plan)],stdout=out,stderr=err,env=env,check=True,timeout=300)
        finally: awake.terminate(); awake.wait()
    result=rows(root,phase)
    check(len(result)==len(data['cases']) and all(not r['captured'] for r in result),'Incomplete or captured results.')
    check([r['id'] for r in result]==[r['id'] for r in data['cases']],'Wrong case sequence.')
    write(root/(phase+'-complete.json'),dict(finished=now(),rows=len(result),results_sha256=sha(root/(phase+'.jsonl'))))
    print(phase,':',len(result),'cases; all outputs exact.')


def ratios(root,phase):
    rs=rows(root,phase); result={}; drift=[]
    for w in sorted({r['window'] for r in rs if r.get('role')!='anchor'}):
        for rep in range(4):
            group=[r for r in rs if r['window']==w and r['rep']==rep and r.get('role')!='anchor']
            controls=[st.median(r['gpu_ns']) for r in group if r['pad']==0]
            check(len(controls)==2,'Missing control brackets.')
            drift.append(max(controls)/min(controls)-1)
            for pad in [8192,16384]:
                matched=[r for r in group if r['pad']==pad]; check(len(matched)==1,'Missing padding arm.')
                result.setdefault((w,pad),[]).append(st.median(matched[0]['gpu_ns'])/st.mean(controls))
    return result,drift


def require_validated_procedure(root,phase):
    gate=read(root/'measurement-validation.json')
    check(gate['passed'],'Identical-control experiment failed; no performance verdict.')
    check(gate['host_sha256']==sha(BUILD/'skinny-footprint') and
          gate['metallib_sha256']==sha(BUILD/'experiment.metallib'),'Measurement validation is for another build.')
    check(sha(gate['null_analysis_path'])==gate['null_analysis_sha256'],'Null-control evidence changed.')
    check(read(gate['null_analysis_path'])['passed'],'Null-control evidence did not pass.')
    for case in read(root/(phase+'-plan.json'))['cases']:
        method={key:case.get(key,False if key=='queued' else None)
                for key in ['samples','warm','warm_ms','prime','queued']}
        check(method==gate['method'],'Timing method differs from its null validation.')


def freeze(root):
    require_validated_procedure(root,'cal')
    check(not (root/'holdout.jsonl').exists(),'Holdout already opened.')
    check(sha(root/'cal.jsonl')==read(root/'cal-complete.json')['results_sha256'],'Calibration changed.')
    rates,drift=ratios(root,'cal'); check(max(drift)<=.05,'Control drift above 5%; preserve failed study.')
    check(all(max(v)/min(v)<=1.05 for v in rates.values()),'Calibration arm ratios vary by more than 5%; preserve failed study.')
    anchors=[st.median(r['gpu_ns']) for r in rows(root,'cal') if r.get('role')=='anchor']
    check(max(anchors)/min(anchors)<=1.05,'Calibration anchors unstable.')
    models=[]
    for w,low,high in [(16,8,32),(64,32,0)]:
        weight=math.log(w/low)/math.log((high or 160)/low)
        for pad in [8192,16384]:
            for model in ['footprint_independent','log_footprint_interpolation']:
                if model=='footprint_independent': predictions=rates[(0,pad)]
                else: predictions=[(1-weight)*a+weight*b for a,b in zip(rates[(low,pad)],rates[(high,pad)])]
                center=st.median(predictions)
                models.append(dict(model=model,window=w,pad=pad,center=center,band=[min(predictions)-.05,max(predictions)+.05]))
    write(root/'predictions.json',dict(frozen=now(),calibration_sha256=sha(root/'cal.jsonl'),models=models,
          max_control_drift=max(drift),anchor_median_ns=st.median(anchors),
          interpretation='Padding time / bracketed unpadded time. Bands are calibration envelope plus 0.05 ratio units, not confidence intervals.'))
    print(json.dumps(models,indent=2))


def report(root):
    require_validated_procedure(root,'holdout')
    check(sha(root/'holdout.jsonl')==read(root/'holdout-complete.json')['results_sha256'],'Holdout changed.')
    predictions=read(root/'predictions.json'); rates,drift=ratios(root,'holdout')
    anchors=[st.median(r['gpu_ns']) for r in rows(root,'holdout') if r.get('role')=='anchor']
    shift=st.median(anchors)/predictions['anchor_median_ns']-1
    valid=max(drift)<=.05 and max(anchors)/min(anchors)<=1.05 and abs(shift)<=.05
    result=[]
    for m in predictions['models']:
        values=rates[(m['window'],m['pad'])]; lo,hi=min(values),max(values); a,b=m['band']
        verdict='invalid_controls' if not valid else 'compatible' if lo>=a and hi<=b else 'rejected' if hi<a or lo>b else 'inconclusive'
        result.append(dict(m,observed=[lo,hi],median=st.median(values),verdict=verdict))
    write(root/'report.json',dict(results=result,max_control_drift=max(drift),anchor_shift=shift,controls_valid=valid))
    print(json.dumps(result,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['init','prepare','run','freeze','report']);ap.add_argument('root',type=Path);ap.add_argument('phase',nargs='?');args=ap.parse_args();root=args.root.resolve()
    if args.action=='init':
        root.mkdir(parents=True,exist_ok=False)
        write(root/'provenance.json',dict(created=now(),files=provenance(),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=TREE,text=True).strip(),
              protocol='Version 2 after first calibration failed anchor stability, before either held-out window was run. One GPU-timestamped dispatch per sample; 10 samples summarized per case, four mirrored blocks within each phase process. 250 ms arithmetic GPU work then eight target primes. Exact CPU oracle on every output after every dispatch. Training windows 2/8/32/full, held-out 16/64 blocks; padding 0/8192/16384. Bracket drift, calibration arm ratio spread, anchor spread and phase shift must each be within 5%.'))
        print(root)
    elif args.action=='prepare':prepare(root,args.phase)
    elif args.action=='run':run(root,args.phase)
    elif args.action=='freeze':freeze(root)
    else:report(root)


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,subprocess.SubprocessError) as e:sys.exit(str(e))
