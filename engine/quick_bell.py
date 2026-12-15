"""Same four Bellman backups, ignoring terms unchanged in the preceding sweep."""
import numpy as np
from numba import njit
import recourse
_slow=recourse.congestion_fields
@njit(cache=True)
def sparse(adj,dist,pos,jobs,goals):
    size=len(adj)
    occupied=np.zeros(size)
    pressure=np.zeros(size)
    for i,p in enumerate(pos):
        occupied[p]=1.
        j=jobs[i]
        if j<0:continue
        g=goals[j]
        better=[q for q in adj[p] if q>=0 and dist[g,q]<dist[g,p]]
        for q in better:pressure[q]+=1./len(better)
    cost=dist.astype(np.float64)
    pending=np.zeros(size,np.int32)
    first=np.empty(size,np.int32)
    second=np.empty_like(first)
    updated=np.empty(size)
    initial=np.empty_like(first)
    total=0
    for p in range(size):
        if occupied[p] or pressure[p]>0:
            for q in adj[p,1:]:
                if q>=0 and not pending[q]:
                    initial[total]=q
                    total+=1
                    pending[q]=1
    for g in range(len(cost)):
        num=total
        for z in range(num):first[z]=initial[z]
        # Unreachable but traversable cells start at the finite saturation value.
        for p in range(size):
            if dist[g,p]>=10000 and adj[p,0]>=0 and not pending[p]:
                first[num]=p
                num+=1
        for sweep in range(4):
            if num==0:break
            out=0
            for z in range(num):
                p=first[z]
                if dist[g,p]==0:continue
                best=1.e5
                for q in adj[p,1:]:
                    if q>=0:best=min(best,cost[g,q]+1.+1.35*occupied[q]+.42*pressure[q])
                if cost[g,p]!=best:
                    first[out]=p
                    updated[out]=best
                    out+=1
            num=0
            ticket=2+4*g+sweep
            for z in range(out):
                p=first[z]
                cost[g,p]=updated[z]
                if sweep==3:continue
                for q in adj[p,1:]:
                    if q>=0 and pending[q]!=ticket:
                        second[num]=q
                        pending[q]=ticket
                        num+=1
            first,second=second,first
        # Restore initial mask, including isolated cells close to traffic.
        pending.fill(0)
        for z in range(total):pending[initial[z]]=1
    return cost,pressure
def install():
    recourse.congestion_fields=sparse
def check():
    import city,confirm_run as cr
    import time
    rng=np.random.default_rng(112233)
    stats=np.zeros(2)
    for j in range(4):
        with city.region(6,32):t=cr.p.s.MissionTape(cr.p.s.design_case(32,180,2,j),85000600+j)
        adj,_,dist,_,_=recourse.district_fields(t.net.mask.shape,t.net.key,t.waves.sites)
        for z in range(20):
            start=rng.choice(np.flatnonzero(adj[:,0]>=0),32,replace=False).astype(np.int32)
            jobs=np.arange(len(start),dtype=np.int32)
            jobs[rng.random(len(start))<.2]=-1
            goals=rng.integers(0,len(dist),len(start),dtype=np.int32)
            args=adj,dist,start,jobs,goals
            a=time.perf_counter()
            ref=_slow(*args)
            b=time.perf_counter()
            alt=sparse(*args)
            c=time.perf_counter()
            if z:stats+=[b-a,c-b]
            assert np.array_equal(ref[1],alt[1])
            if not np.array_equal(ref[0],alt[0]):
                u,v=np.nonzero(ref[0]!=alt[0])
                print(len(u),u[:10],v[:10],ref[0][u,v][:10],alt[0][u,v][:10],dist[u,v][:10])
                raise AssertionError((j,z))
    print("80 complete array pairs identical",stats)
if __name__=='__main__':check()
