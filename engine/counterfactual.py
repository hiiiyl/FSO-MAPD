"""One deletion followed by one row insertion in a unit-capacity assignment market.

The second return value is the marginal GAIN of adding a row conditional on
having deleted its indexed column. Subtract price1 for the joint net change.
"""
from time import perf_counter
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment


@njit(cache=True)
def _loss(v, chosen):
    """Longest alternating chains to spare columns for a row-saturating matching."""
    n, m = v.shape
    price = np.zeros(m)
    used = np.zeros(m, np.bool_)
    for q in chosen:
        used[q] = True
    alt = np.zeros(n)
    gain = np.empty((n,n))
    for i in range(n):
        for q in range(m):
            if not used[q] and v[i,q]>alt[i]:
                alt[i] = v[i,q]
        for k in range(n):
            q = chosen[k]
            gain[i,k] = v[i,q] - v[k,q]
    other = np.empty(n)
    for _ in range(n-1):
        improved = False
        for i in range(n):
            best = alt[i]
            for k in range(n):
                step = gain[i,k]+alt[k]
                if step > best:
                    best = step
            if best > alt[i]:
                improved = True
            other[i] = best
        alt,other = other,alt
        if not improved:
            break
    for i in range(n):
        q = chosen[i]
        price[q] = max(0.,v[i,q]-alt[i])
    return price


@njit(cache=True)
def _core(v, chosen, m):
    """Mark original matched columns (2), first spares (1), second spares (-1)."""
    mark = np.zeros(m,np.int8)
    for q in chosen:
        if q<m:
            mark[q] = 2
    for i in range(len(chosen)):
        a = b = -1
        x = y = 0.
        for k in range(m):
            if mark[k]==2:
                continue
            if v[i,k] > x:
                y,b = x,a
                x,a = v[i,k],k
            elif v[i,k] > y:
                y,b = v[i,k],k
        if a>=0:
            mark[a] = 1
        if b>=0 and mark[b]==0:
            mark[b] = -1
    return mark


@njit(cache=True)
def _unconditional(value, d, price, mark):
    """Optimistic prices for all j. Remember exactly where correction may be needed."""
    sites,m = value.shape
    idx = np.full(sites,-1,np.int64)
    runner = np.full(sites,-1,np.int64)
    for s in range(sites):
        a,b = 0.,0.
        for k in range(m):
            val = value[s,k]-price[k]
            if val>a:
                b,runner[s] = a,idx[s]
                a,idx[s] = val,k
            elif val>b:
                b,runner[s] = val,k
    out = np.zeros(m)
    correct = np.zeros(m,np.bool_)
    for j in range(m):
        s=d[j]
        k=runner[s] if idx[s]==j else idx[s]
        if k>=0:
            out[j]=value[s,k]-price[k]
            # The only potentially changed prices are between critical columns.
            if mark[j]>0 and mark[k]>0:
                correct[j]=True
    return out,correct


@njit(cache=True)
def _conditional(row, j, core, losses):
    best=0.
    t=0
    for k in range(len(row)):
        adj=0.
        if t<len(core) and core[t]==k:
            adj=losses[t]
            t+=1
        if k!=j:
            best=max(best,row[k]-adj)
    return best


def exact(bid, value, d):
    """Exact one-step changes for nonnegative finite valuations. Arguments are read-only."""
    bid=np.asarray(bid,dtype=np.float64)
    value=np.ascontiguousarray(value,dtype=np.float64)
    raw=np.asarray(d)
    d=np.ascontiguousarray(raw,dtype=np.int64)
    if bid.ndim!=2 or value.ndim!=2 or bid.shape[1]!=value.shape[1] or d.shape!=(bid.shape[1],):
        raise ValueError("Expected bid[r,m], value[sites,m], and d[m]")
    if d.size and (np.min(d)<0 or np.max(d)>=len(value) or not np.all(d==raw)):
        raise ValueError("Invalid delivery site")
    if not (np.isfinite(bid).all() and np.isfinite(value).all()) or (bid<0).any() or (value<0).any():
        raise ValueError("Valuations must be nonnegative and finite")
    m=len(d)
    if not m:
        return np.empty(0),np.empty(0)
    # Zero rows have a private unmatched option of equal value. Remove them.
    bid=bid[bid.max(axis=1)>0]
    n=len(bid)
    if n==0:
        price=np.zeros(m)
        return price,_unconditional(value,d,price,np.zeros(m,np.int8))[0]
    v=np.zeros((n,m+n))
    v[:,:m]=bid
    _,chosen=linear_sum_assignment(v,maximize=True)
    price=_loss(v,chosen)[:m].copy()
    mark=_core(v,chosen,m)
    nxt,correct=_unconditional(value,d,price,mark)
    if correct.any():
        core=np.flatnonzero(mark)
        reduced=np.zeros((n,len(core)+n))
        reduced[:,:len(core)]=bid[:,core]
        for j in np.flatnonzero(correct):
            # Zeroing the target column is equivalent to removing it here:
            # all rows have a separate zero option. Never offer it to the new row.
            slot=core.searchsorted(j)
            reduced[:,slot]=0.
            _,assignment=linear_sum_assignment(reduced,maximize=True)
            losses=_loss(reduced,assignment)
            reduced[:,slot]=bid[:,j]
            nxt[j]=_conditional(value[d[j]],j,core,losses)
    return price,nxt


def _test():
    from itertools import product
    def matching(v):
        return v[linear_sum_assignment(v,maximize=True)].sum()
    tested=columns=0
    worst=0.
    def check(v,u,d):
        nonlocal tested,columns,worst
        tested+=1
        columns+=len(d)
        p,nxt=exact(v,u,d)
        base=matching(v)
        assert p.shape==nxt.shape==(v.shape[1],)
        for j,s in enumerate(d):
            small=np.delete(v,j,axis=1)
            now=matching(small)
            plus=np.vstack((small,np.delete(u[s],j)))
            err=max(abs(p[j]-(base-now)),abs(nxt[j]-(matching(plus)-now)))
            assert err<1.e-9,(err,v,u,d,j)
            worst=max(worst,err)
    check(np.array([[5.,4.]]),np.array([[0.,3.]]),[0,0])
    for n,m in [(0,0),(0,4),(4,0),(1,1),(1,4),(2,3),(3,2)]:
        for x in product(range(3),repeat=n*m):
            v=np.array(x,float).reshape(n,m)
            check(v,np.array([np.arange(m),np.arange(m)[::-1]],float),np.arange(m)%2)
    rng=np.random.default_rng(873)
    for k in range(2400):
        n,m,s=rng.integers([0,0,1],[14,28,10])
        vals=rng.integers(0,9,size=(n+s,m)).astype(float)
        if k%2==0:
            vals*=rng.random(vals.shape)
        if k%3==0:
            vals[rng.random(vals.shape)<.85]=0.
        if k%5==0:
            vals[:n//2]=0.
        check(vals[:n],vals[n:],rng.integers(s,size=m,dtype=np.int32))
    print('matrices',tested,'columns',columns,'max absolute error',worst)
    for n,m,s in [(0,250,48),(24,250,48),(32,700,64)]:
        v=rng.random((n,m))
        u=rng.random((s,m))
        d=rng.integers(s,size=m)
        start=perf_counter()
        for _ in range(200):
            exact(v,u,d)
        print('dense',n,m,s,'mean ms',round(5*(perf_counter()-start),4))


if __name__=='__main__':
    _test()
