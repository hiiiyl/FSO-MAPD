from pathlib import Path
import sys,json,gzip
import experiments as X
from experiments import s,d,pl,planner,ServiceAllocator,patch,ProcessPoolExecutor

def variant(t,seed,arm):
    assert arm in ('proposal', 'ranking')
    def plan(*args,**kw):
        kw['depth']=2
        return planner.plan(*args,**kw,mu=.16,search=True,penalty_stage=arm)
    with patch.object(d,'JointAllocator',ServiceAllocator),patch.object(pl,'plan',plan):
        r=s.simulate(t,seed,'fleet')
        r['checks'],_=s.audit_row(r,t)
    return r

def work(arg):
    X.variant=variant
    return X.task(arg)
if __name__=='__main__':
    folder='split'
    tasks=[(folder,r['n'],r['h'],r['c'],r['j'],r['seed'],a) for r in map(json.loads,open('abl.jsonl')) if r['arm']=='opt' for a in ['proposal','ranking']]
    assert len(tasks)==256
    Path(folder).mkdir()
    with ProcessPoolExecutor(10) as pool,open(folder+'.jsonl','x') as f:
        for r in pool.map(work,tasks): print(json.dumps(r),file=f,flush=True)
