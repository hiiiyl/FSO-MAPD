"""Exact finite-horizon stochastic control on two-carrier corridors."""
from experiments import *
from dataclasses import replace
from itertools import product,permutations
from functools import lru_cache
import hashlib, random
H=12
sites=((0,0),(0,1),(6,0),(6,1))
def make(k,seed):
    t=object.__new__(s.MissionTape)
    t.d=replace(s.design_case(2,H,0,k),delay=0,loss=0.)
    t.case=t.d.case(seed)
    t.map_id=t.d.map_id
    t.offset=(0,0)
    from reference import Network
    from orders import SpatialWaves
    t.net=Network(np.zeros((2,7),bool))
    t.starts=(((1,0),(5,1)),((3,0),(3,1)),((2,0),(1,1)),((4,0),(6,1)))[k%4]
    t.waves=SpatialWaves(sites,tuple(sites[2:] if i<2 else sites[:2] for i in range(4)),6,1,(tuple(range(4)),),'distributed')
    jobs=((sites[0],sites[3],1),(sites[2 if k%2==0 else 1],sites[1 if k%2==0 else 2],3),(sites[0 if k<4 else 3],sites[3 if k<4 else 0],2))
    t.arrivals=tuple(jobs[:2] if i==0 else jobs[2:] if i==6 else () for i in range(H))
    rng=random.Random(seed)
    t.flags=tuple(t.case.truth.draw(2,rng) for i in range(H))
    t.link=tuple(range(1,H+1))
    t.digest=hashlib.sha256(repr((k,seed,t.flags,t.arrivals,t.starts)).encode()).hexdigest()
    return t

def optimal(t):
    adj,codes=pl.recourse.graph_arrays(t.net.mask.shape,t.net.key)
    law=t.case.truth
    flags=list(product((0,1),repeat=2))
    prob=[law.mass(f) for f in flags]
    assert min(prob)>0 and abs(sum(prob)-1)<1e-12
    jobs=t.arrivals[0]+t.arrivals[6]
    @lru_cache(None)
    def moves(p,q):
        x,y=p%7-q%7,p//7-q//7
        return [tuple((int(u) if a else p,int(v) if b else q) for a,b in flags)
          for i,u in enumerate(adj[p]) if u>=0 for j,v in enumerate(adj[q]) if v>=0
          if abs(x)>2 or codes[x+2,y+2,i,j]==0]
    @lru_cache(None)
    def stop(p,j):
        if j<0:return -1,0
        x,y=jobs[j//2][j%2]
        if (p%7-x)**2+(p//7-y)**2>1:return j,0
        return (-1,1) if j%2 else (j+1,0)
    @lru_cache(None)
    def value(h,p,q,i,j,waiting):
        if h==H:return 0.
        if h==0:return max(after(h,p,q,0,2,False),after(h,p,q,2,0,False))
        if h==6:waiting=True
        if waiting and min(i,j)<0:
            options=[]
            if i<0:options.append(after(h,p,q,4,j,False))
            if j<0:options.append(after(h,p,q,i,4,False))
            return max(options)
        return after(h,p,q,i,j,waiting)
    @lru_cache(None)
    def future(h,u,v,i,j,w):
        ii,a=stop(u,i)
        jj,b=stop(v,j)
        return a+b+value(h+1,u,v,ii,jj,w)
    def after(h,p,q,i,j,w):
        return max(sum(m*future(h,u,v,i,j,w) for m,(u,v) in zip(prob,ends)) for ends in moves(p,q))
    v=value(0,*(x+7*y for x,y in t.starts),-1,-1,False)
    return v,value.cache_info().currsize

def study(k):
    t=make(k,52000000+1000*k)
    v,count=optimal(t)
    results=[]
    for i in range(128):
        seed=52000000+1000*k+i
        t=make(k,seed)
        r=evaluate(t,seed,'opt')
        assert not r['fallbacks'] and not r['charged'] and not r['collision']
        results.append(r['completed'])
    return dict(k=k,opt=v,states=count,policy=results)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        Path('small.json').write_text(json.dumps(list(pool.map(study,range(8)))))
