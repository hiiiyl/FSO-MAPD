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
