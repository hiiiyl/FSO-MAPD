"""Adaptive large neighborhood search for one dispatch epoch."""
import numpy as np
from unittest.mock import patch
from policy import ServiceAllocator
import dispatch as d
from prefixes_cost import conflict
from numba import njit

@njit(cache=True)
def score(A,J,C,P,B,W):
    val=0.
    for i,u in enumerate(J):
        val+=C[A[i],u]
        for j in range(i):val+=conflict(P[A[i],u],P[A[j],J[j]],B,W)
    return val

@njit(cache=True)
def improve(A,J,C,P,B,W,long,quota,seed):
    # Local PRNG, independent of simulator and planner.
    rng=seed
    best=J.copy()
    value=score(A,J,C,P,B,W)
    m=len(A)
    weights=np.ones(4)
    for step in range(64 if m>1 else 1):
        rng=(rng*48271)%2147483647
        op=np.searchsorted(np.cumsum(weights),weights.sum()*(rng/2147483647))
        trial=best.copy()
        used=np.zeros(C.shape[1],np.bool_)
        for u in trial:used[u]=True
        how=min(m,2+step%5)
        for k in range(how):
            index=-1
            maximum=-1.e50
            for i,u in enumerate(trial):
                if u<0:continue
                rng=(rng*48271)%2147483647
                v=rng/2147483647
                if op>=2:
                    v+=C[A[i],u]
                    for l,w in enumerate(trial):
                        if l!=i and w>=0:v+=conflict(P[A[i],u],P[A[l],w],B,W)
                if v>maximum:maximum,index=v,i
            used[trial[index]]=False
            trial[index]=-1
        need=quota
        for u in trial:
            if u>=0:need-=int(long[u])
        for left in range(how,0,-1):
            priority=-1.e50
            ii=jj=-1
            for i,a in enumerate(A):
                if trial[i]>=0:continue
                one=two=1.e30
                pick=-1
                for u in range(len(used)):
                    if used[u] or (left<=need and not long[u]):continue
                    delta=C[a,u]
                    if delta>=two:continue
                    for l,w in enumerate(trial):
                        if w>=0:delta+=conflict(P[a,u],P[A[l],w],B,W)
                    if delta<one:two,one,pick=one,delta,u
                    elif delta<two:two=delta
                v=two-one if op%2 else -one
                if v>priority:priority,ii,jj=v,i,pick
            assert jj>=0
            trial[ii]=jj
            used[jj]=True
            need-=int(long[jj])
        assert need<=0
        test=score(A,trial,C,P,B,W)
        win=test<value-1e-7
        if win:best,value=trial,test
        weights[op]=.8*weights[op]+.2*(5. if win else 1.)
    return best

class ALNS(ServiceAllocator):
    def match(self,cost,p,drops,keys):
        keyset=np.array([k in self.eligible for k in keys])
        def refine(a,j,service,paths,codes,width):
            warm=d_exchange(a,j,service,paths,codes,width)
            return improve(a,warm,service,paths,codes,width,keyset,self.required,self.clock+179)
        d_exchange=d.exchange
        with patch.object(d,'exchange',refine):
            return super().match(cost,p,drops,keys)
