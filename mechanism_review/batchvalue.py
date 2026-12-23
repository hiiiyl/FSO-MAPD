"""Unit matching and exact correction on a finite, sorted pool of feasible changes."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from prefixes_cost import conflict
from time import perf_counter_ns

def V(x):
    if not x.size:return 0.
    return float(x[linear_sum_assignment(x,maximize=True)].sum())

def opportunity(bid,w,removed,base=None):
    left=np.ones(bid.shape[1],bool)
    left[list(removed)]=False
    old=bid[:,left]
    rem=V(old)
    return (V(bid) if base is None else base)-rem,V(np.vstack((old,w[:,left])))-rem

def joint(bid,w,removed,a=2.2,b=.8):
    assert len(set(removed))==len(removed)==len(w)
    assert a>=0 and b>=0 and min(w.min(initial=0),bid.min(initial=0))>=0
    if len(w)<2:return 0.,0.,0.
    base=V(bid)
    loss,gain=opportunity(bid,w,removed,base)
    for k,j in enumerate(removed):
        l,g=opportunity(bid,w[k:k+1],[j],base)
        loss-=l;gain-=g
    assert loss>=-1.e-8 and gain<=1.e-8,(loss,gain)
    return max(0.,a*loss-b*gain),max(0.,loss),max(0.,-gain)

def score(c,agents,jobs):
    s=c['service'][agents,jobs].sum()
    paths=c['paths'][agents,jobs]
    for i in range(len(agents)):
        for k in range(i):s+=conflict(paths[i],paths[k],c['codes'],c['w'])
    return float(s)

def pool(c,agents,jobs,required):
    """One idle-for-idle, two-vehicle exchange, or a replacement from the unselected set."""
    mask=c['mask']
    def record(a,j):
        code=tuple(sorted(zip(map(int,a),map(int,j))))
        if code in seen or mask[j].sum()<required:return
        seen.add(code)
        candidates.append((score(c,a,j),code,a.copy(),j.copy()))
    seen=set()
    candidates=[]
    record(agents,jobs)
    free=sorted(set(range(len(mask)))-set(jobs))
    spare=sorted(set(range(len(c['starts'])))-set(agents))
    for k in range(len(jobs)):
        for i in spare:
            a=agents.copy();a[k]=i
            record(a,jobs)
        for u in free:
            j=jobs.copy();j[k]=u
            record(agents,j)
        for l in range(k):
            j=jobs.copy();j[l],j[k]=j[k],j[l]
            record(agents,j)
    return sorted(candidates,key=lambda t:(t[0],t[1]))

def bidrows(c,a,j):
    return c['value'][c['d'][j]]*c['attenuation'][a,j,None]

def original_correction(self,c,a,j):
    return joint(c['bid'],bidrows(c,a,j),j,self.market,self.continuation)

def ranked(self,c,a,j,verify=False):
    if c['full'] or len(j)<2:return (a,j),(a,j),{}
    choices=pool(c,a,j,self.required)
    initial=choices[0]
    def solve(bound):
        best=np.inf
        t=perf_counter_ns()
        for k,(v,code,x,y) in enumerate(choices):
            if bound and v>best:break
            cost,loss,gap=original_correction(self,c,x,y)
            if k==0:first=(cost,loss,gap)
            if v+cost<best:
                best=v+cost
                winner=(x,y)
                identity=code
        else:k=len(choices)
        return best,identity,winner,k,first,(perf_counter_ns()-t)/1000
    opt,identity,res,used,first,micros=solve(True)
    stats=dict(candidates=len(choices),evaluated=used,flipped=identity!=initial[1],
               correction=first[0],extra_loss=first[1],overcount=first[2],pruned_us=micros)
    if verify:
        value,code,_,n,_,elapsed=solve(False)
        assert code==identity and value==opt and n==len(choices)
        stats['exhaustive_us']=elapsed
    return initial[2:],res,stats
