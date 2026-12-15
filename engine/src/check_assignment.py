from itertools import product,combinations
import policy as run
import numpy as np
from assignment import solve

def test_small():
    rng=np.random.default_rng(619)
    tape=run.s.MissionTape(run.s.design_case(24,120,0,0),49400000)
    net=tape.net
    adj,codes,*_=run.pl.recourse.district_fields(net.mask.shape,net.key,tape.waves.sites)
    w=net.mask.shape[1]
    valid=np.flatnonzero(adj[:,0]>=0)
    branched=0
    for _ in range(250):
        p=rng.choice(valid)
        pool=valid[(abs(valid%w-p%w)<=2)&(abs(valid//w-p//w)<=2)]
        if len(pool)<3: pool=valid
        pos=rng.choice(pool,3,replace=False)
        costs=rng.normal(size=(3,9))
        pairs=[]
        for i,j in combinations(range(3),2):
            x,y=pos[i]%w-pos[j]%w,pos[i]//w-pos[j]//w
            if max(abs(x),abs(y))<=2: pairs.append((i,j,codes[2+x,2+y]))
        choices=[np.flatnonzero(adj[q]>=0) for q in pos]
        exact=min(sum(costs[i,k] for i,k in enumerate(a)) for a in product(*choices)
                  if all(not c[a[i],a[j]] for i,j,c in pairs))
        moves,count=solve(pos,adj,codes,w,costs,10000)
        assert all(not c[moves[i],moves[j]] for i,j,c in pairs)
        assert abs(costs[np.arange(3),moves].sum()-exact)<1e-9
        if count>1:
            branched+=1
            assert solve(pos,adj,codes,w,costs,1)[0] is None
    assert branched>0
    print('250 exhaustive cases passed, branched:',branched)
if __name__=='__main__': test_small()
