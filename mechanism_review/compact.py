"""Exact reduction for a simultaneous dispatch with no later rows. Separate from the frozen evaluators."""
from .common import *
from . import capacity,cohort,extension,external
from .flowpolicy import quota_exact
from contextlib import contextmanager
from unittest.mock import patch
from scipy.optimize import linear_sum_assignment
from math import comb
ordinary=capacity.seats

def layouts(long,high,n,r,h):
    category=2*long.astype(int)+high.astype(int)
    counts=np.bincount(category,minlength=4)
    cases=[]
    # Witnesses need at most max(r,h) overlaps even if the solution has more.
    for v in range(max(0,r+h-n),min(counts[3],max(r,h))+1):
        floor=np.array([0,max(0,h-v),max(0,r-v),v],int)
        slack=counts-floor
        if min(slack)<0 or floor.sum()>n:continue
        slots=np.repeat(np.arange(4),slack)
        m=long.size
        matrix=np.full((n+len(slots),n+len(slots)),np.inf)
        # Real rows are aircraft followed by capacity slots. Real columns
        # are orders. A slot serves an unselected job of its class or a filler.
        matrix[n:,:m]=np.where(slots[:,None]==category[None,:],0.,np.inf)
        matrix[n:,m:]=0.
        cases.append(matrix)
    assert cases
    return cases

def optimum(cost,cases):
    n,m=cost.shape
    val=np.inf
    win=None
    for x in cases:
        x[:n,:m]=cost
        try:i,j=linear_sum_assignment(x)
        except ValueError:continue
        j=j[:n]
        assert j.max()<m
        g=cost[np.arange(n),j].sum()
        if g<val:
            val=g
            win=j
    return val,win

def fast(cost,n,long,r,urgent,h,total):
    # Full joint cases always retain the archived exact witness solver.
    if n<len(cost):return ordinary(cost,n,long,r,urgent,h,total)
    both=int((long&urgent).sum())
    h=min(int(urgent.sum()),n,int(h),n-r+both)
    k=max(int(r),min(int(total),int(long.sum()),n-max(h-both,0)))
    # Preserve the original early exit and ordering. The integrated long floor
    # is equivalent to the current floor k in this subproblem.
    i,j=quota_exact(cost,long,k)
    if urgent[j].sum()>=h:return i,j,h,k,1
    cases=layouts(long,urgent,n,k,h)
    best,winner=optimum(cost,cases)
    assert np.isfinite(best)
    tests=1+len(cases)
    # Recover the first optimal pair of row witnesses in lexicographic order.
    # The sum of n floats can differ on mathematical ties.
    tol=64*np.finfo(float).eps*max(1.,np.max(abs(cost))*n)
    z=cost.copy()
    for flag,count in ((long,int(r)),(urgent,h)):
        for u in range(n):
            if not count:break
            if flag[winner[u]]:
                z[u,~flag]=np.inf
                count-=1
                continue
            old=z[u].copy()
            z[u,~flag]=np.inf
            v,candidate=optimum(z,cases)
            tests+=len(cases)
            if abs(v-best)<=tol:
                winner=candidate
                count-=1
            else:z[u]=old
        assert count==0
    i,j=quota_exact(z,long,k)
    assert abs(cost[i,j].sum()-best)<=tol and long[j].sum()>=k and urgent[j].sum()>=h
    return i,j,h,k,tests+1

@contextmanager
def context(r):
    with extension.context(r),patch.object(capacity,'seats',fast),patch.object(cohort,'seats',fast):yield

def setup(key):
    assert key=='K01'
    p=extension.setup('X02')
    p.update(ns='STRESS-R2-K01',custom='compact',focus='Dispatch@Gate',maps=external.MNEW,reps=8,
           arms=['Dispatch@Gate','Budget64@Gate','SlotWide@Chain','Budget64@Chain'],
           secondary=[['SlotWide@Chain','Budget64@Chain']],levels=['small','large'],
           objective='Engineering validation of a polynomial simultaneous-release solver. Same two controllers, formulas, information, input law and safety filter. No new primary contrast, and no pooling with earlier timing or outcome studies.')
    p['other']+=['extension']
    p['attachments']+=['protocols/engineering.md']
    return p
def tapes(p):yield from external.tapes(p)
