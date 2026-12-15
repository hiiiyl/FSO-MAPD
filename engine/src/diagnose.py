from split import *
import numpy as np
from stagnation import Observations
def measure(r):
    seed=r['seed']
    t=s.MissionTape(s.design_case(r['n'],r['h'],r['c'],r['j']),seed)
    a=json.load(gzip.open('abl/%d-%s.gz'%(seed,r['arm'])))
    assert a['tape']==t.digest
    with patch.object(d,'JointAllocator',ServiceAllocator):
        demand=d.FleetDemand(t)
    width=t.net.mask.shape[1]
    starts=obs=t.starts
    last=stamp=stale=0
    arrivals={}
    memory=Observations(r['n'])
    ids={p:i for i,p in enumerate(t.waves.sites)}
    dist=pl.recourse.district_fields(t.net.mask.shape,t.net.key,t.waves.sites)[2]
    stats=np.zeros((2,6),int)
    for tick,commands in enumerate(a['commands']):
        if tick in arrivals:stamp,obs=arrivals[tick]
        demand.announce(tick)
        view=demand.dispatch(obs,tick)
        if stamp>=last:
            assert obs==starts
            pos=np.array([y*width+x for x,y in obs])
            goals=np.array([ids[j.point] if j else -1 for j in view.current])
            memory.update(tick,[j.key if j else None for j in view.current],pos,goals,dist)
            for i,j in enumerate(view.current):
                if not j:continue
                age=tick-memory.last_progress[i]
                q=commands[i]
                hover=q<0
                repeat=any(v==q for _,v in memory.history[i])
                stats[int(j.drop is None)]+=np.array([1,age>=2,age>=4,age>=8,age>=4 and hover,age>=4 and repeat],int)
        else:
            stale+=1
            assert max(commands)<0
        if max(commands)>=0:last=tick+1
        ends=tuple((int(q%width),int(q//width)) if q>=0 and f else p for q,p,f in zip(commands,starts,t.flags[tick]))
        demand.advance(starts,ends,tick+1)
        starts=ends
        if t.link[tick]!=None:arrivals[t.link[tick]]=(tick+1,ends)
    assert stale==a['stale_holds'] and list(map(list,demand.finished))==a['finishes']
    return dict(seed=seed,arm=r['arm'],stats=stats.tolist())
if __name__=='__main__':
    rows=[r for r in map(json.loads,open('abl.jsonl')) if r['arm'] in ('opt','noPenalty')]
    with ProcessPoolExecutor(5) as pool,open('diagnostic.jsonl','x') as f:
        for r in pool.map(measure,rows):print(json.dumps(r),file=f,flush=True)
