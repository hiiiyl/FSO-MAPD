import sys, json, gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from policy import evaluate,s,d,pl,planner,ServiceAllocator,patch
from ceiling import service_ceiling
from bound_check import independent_ceiling
import numpy as np

def variant(t,seed,a):
    if a in ('base','memory','opt'):return evaluate(t,seed,a)
    def plan(*args,**kw):
        kw['depth']=5 if a=='deep' else 2
        return planner.plan(*args,**kw,mu=0 if a=='noPenalty' else .16,search=True)
    allocator=d.JointAllocator if a=='oldCost' else ServiceAllocator
    with patch.object(d,'JointAllocator',allocator),patch.object(pl,'plan',plan):
        r=s.simulate(t,seed,'fleet')
        r['checks'],_=s.audit_row(r,t)
    return r

def task(arg):
    folder,n,h,c,j,seed,arm=arg
    tape=s.MissionTape(s.design_case(n,h,c,j),seed)
    r=variant(tape,seed,arm)
    assert r['checks']==n*(n-1)//2*h and not r['charged'] and not r['collision']
    row={k:r[k] for k in ['completed','throughput','tape','charged','collision','checks','mission_return','fallbacks','released']}
    row.update(arm=arm,n=n,h=h,c=c,j=j,seed=seed)
    with gzip.open(f'{folder}/{seed}-{arm}.gz','wt') as f:json.dump(r,f)
    return row

def run(folder,tasks,jobs):
    Path(folder).mkdir()
    with ProcessPoolExecutor(jobs) as p,open(folder+'.jsonl','x') as f:
        for r in p.map(task,tasks):print(json.dumps(r),file=f,flush=True)
if __name__=='__main__':
    f=sys.argv[1]
    if f=='scale':
        tasks=[(f,n,120,c,j,51100000+1000*n+100*c+j,a) for j in range(4) for c in range(4) for n in (48,64,96) for a in ('base','opt','memory')]
    elif f=='abl':
        tasks=[(f,n,h,c,j,51200000+1000*n+100*c+j,a) for j in range(16) for c in range(4) for n,h in [(24,120),(32,180)] for a in ('opt','oldCost','noPenalty','deep','memory')]
    run(f,tasks,int(sys.argv[2]))
