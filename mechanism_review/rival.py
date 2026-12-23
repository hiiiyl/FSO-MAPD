"""Follow-up test of column rivalry alone at a one-aircraft decision."""
from . import panels,extension,capacity,cohort,finalpolicy
from .common import *
from unittest.mock import patch
from scipy.optimize import linear_sum_assignment
separate=cohort.separate

def one_step(now,later,mask,urgent,r,h,k,details=None):
    """Same admissible first order. If that order still minimizes the joint cost, keep it."""
    x,y=separate(now,later,mask,urgent,r,h,k)
    if len(x)>1 or len(later)<2:return x,y
    assert len(now)==1
    present=max(r,k-len(later))
    feasible=(mask if present else np.ones_like(mask))&(urgent if h else np.ones_like(mask))
    assert feasible[y[0]] and feasible.any()
    costs=np.vstack([now,later])
    costs[0,~feasible]=np.inf
    a,b=linear_sum_assignment(costs)
    assert a[0]==0 and feasible[b[0]]
    if y[0]==b[0]:return x,y
    original=later.copy()
    original[:,y[0]]=np.inf
    u,v=linear_sum_assignment(original)
    extra=now[0,y[0]]+original[u,v].sum()-costs[a,b].sum()
    assert extra>=-1.e-8
    if details is not None:details.update(rival_diff=float(extra),rival_tie=int(extra<=1.e-8))
    if extra>1.e-8:return a[:1],b[:1]
    return x,y

class Rival(finalpolicy.Duplicate):
    def match(self,*args):
        with patch.object(cohort,'separate',lambda *z:one_step(*z,details=self.extra)):
            return super().match(*args)

class WithFloor(finalpolicy.Dispatch):
    def match(self,*args):
        self.service='joint' if len(self.available)==1 else 'independent'
        return super().match(*args)

class TravelRival(finalpolicy.SlotOwn):
    def finish(self,c,a,j):
        with patch.object(finalpolicy,'separate',lambda *z:one_step(*z,details=self.extra)):
            return super().finish(c,a,j)

class TravelFloor(finalpolicy.SlotOwn):
    def finish(self,c,a,j):
        if len(a)==1:return capacity.SlotWide.finish(self,c,a,j)
        return super().finish(c,a,j)

def tapes(p):yield from panels.tapes(p)
