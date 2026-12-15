from experiments import *
from alns import ALNS
from importlib import import_module

def dispatch_class(a):
    assert a in ('flow','mca')
    return import_module(a).Demand

def test(t,seed,a):
    if a=='opt':return evaluate(t,seed,'opt')
    if a=='alns':
        import policy
        with patch.object(policy,'ServiceAllocator',ALNS):
            return evaluate(t,seed,'opt')
    def plan(*args,**kw):
        kw['depth']=2
        return planner.plan(*args,**kw,mu=.16,search=True)
    with patch.object(s,'demand_for',lambda _:dispatch_class(a)),patch.object(pl,'plan',plan):
        row=s.simulate(t,seed,'fleet')
        row['checks'],_=s.audit_row(row,t)
    return row

def work(args):
    import experiments
    experiments.variant=test
    return experiments.task(args)

if __name__=='__main__':
    folder='bench'
    Path(folder).mkdir()
    tasks=[(folder,n,h,c,j,51300000+1000*n+100*c+j,a) for j in range(8) for c in range(4) for n,h in [(24,120),(32,180)] for a in ['opt','alns','mca','flow']]
    with ProcessPoolExecutor(6) as pool,open(folder+'.jsonl','x') as f:
        for r in pool.map(work,tasks):print(json.dumps(r),file=f,flush=True)
