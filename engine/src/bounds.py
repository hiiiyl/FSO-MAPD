from experiments import *
from ceiling import deadline_count
from collections import defaultdict

def cap(t):
    n,h=t.d.n,t.d.steps
    # End of forced stale-report interval after an attempted move at tick r.
    next_free=h
    suffix=np.zeros((h+1,n),dtype=int)
    for r in reversed(range(h)):
        if t.link[r] is not None:next_free=min(next_free,t.link[r])
        assert next_free>r
        suffix[r]=np.maximum(suffix[r+1],np.asarray(t.flags[r])+suffix[next_free])
    work=defaultdict(list)
    dist={}
    for r,batch in enumerate(t.arrivals):
        for p,q,_ in batch:
            if (p,q) not in dist:
                field=t.net.distances_to(q)
                x,y=p
                dist[p,q]=int(min(field[b,a] for a,b in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
                    if 0<=a<field.shape[1] and 0<=b<field.shape[0] and not t.net.mask[b,a]))
            m=dist[p,q]
            if m<=max(suffix[r+1]):work[r].append(m)
    # Release r consumes >=1 pickup tick, then m successful loaded moves.
    return min(deadline_count([(a*n*(h-r)+b*int(suffix[r+1].sum()),[a*(m+1)+b*m for m in work[r]]) for r in sorted(work,reverse=True)]) for a,b in [(0,1),(1,0),(1,1),(2,1),(1,2)])

def bound(spec):
    folder,n,h,c,j,seed,y,digest=spec
    t=s.MissionTape(s.design_case(n,h,c,j),seed)
    assert t.digest==digest
    old=service_ceiling(t)
    assert old==independent_ceiling(t)
    u=cap(t)
    assert y<=u<=old['upper']
    return dict(folder=folder,n=n,c=c,j=j,seed=seed,completed=y,upper=u,previous=old['upper'],delay=t.d.delay)

if __name__=='__main__':
    tasks=[]
    for row in map(json.loads,open('confirm.jsonl')):
        if row['policy']=='opt':
            tasks.append(('confirm',24 if row['c']<4 else 32,row['h'],row['c']%4,row['j']%16,row['seed'],row['completed'],row['tape']))
    for row in map(json.loads,open('scale.jsonl')):
        if row['arm']=='opt':tasks.append(('scale',*(row[k] for k in ['n','h','c','j','seed','completed','tape'])))
    assert len(tasks)==304
    with ProcessPoolExecutor(4) as pool,open('bounds.jsonl','x') as f:
        for row in pool.map(bound,tasks):print(json.dumps(row),file=f,flush=True)
