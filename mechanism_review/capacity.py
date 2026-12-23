"""DEV v4. A receding-horizon quota treats forthcoming service slots as an integrated dispatch problem."""
from .common import *
from . import switch as sw
from .temporal import protect,positive_slack,return_state
from .flowpolicy import quota_exact
from scipy.optimize import linear_sum_assignment
from math import floor

def seats(cost,n,long,r,urgent,h,total):
    """Exact quota over n current rows and a nested count on the first two cohorts."""
    k,m=cost.shape
    assert n<=k<=m and long.sum()>=r and r<=n
    overlap=int((long&urgent).sum())
    h=min(int(urgent.sum()),n,h,n-r+overlap)
    total=max(r,min(total,int(long.sum()),k-max(h-overlap,0)))
    i,j=quota_exact(cost,long,total)
    now=j[:n]
    if long[now].sum()>=r and urgent[now].sum()>=h:
        return i,j,h,total,1
    # Cheap one-carrier branch. No enumeration over jobs or over future aircraft.
    best=np.inf
    tests=1
    for a in combinations(range(n),r):
        v=cost.copy()
        v[np.ix_(a,np.flatnonzero(~long))]=np.inf
        for u in combinations(range(n),h):
            z=v.copy()
            z[np.ix_(u,np.flatnonzero(~urgent))]=np.inf
            tests+=1
            try:i,j=quota_exact(z,long,total)
            except ValueError:continue
            obj=z[i,j].sum()
            if obj<best:
                best=obj
                aa=i;bb=j
    assert np.isfinite(best) and long[bb[:n]].sum()>=r and urgent[bb[:n]].sum()>=h and long[bb].sum()>=total
    return aa,bb,h,total,tests

class Seats(sw.Off):
    """Anticipate the long service debt. No forecasted match is physically committed."""
    rent=0.
    guard=True
    urgency=.12
    premium=.6
    clock_cap=30
    prepay=False
    discount=True
    protect_quota=True
    weight=1.
    drift=False
    def finish(self,c,a,j):
        urgent,need=protect(self,c,len(j))
        if not self.guard:need=0
        eta=c['eta']
        high=self.urgency*positive_slack(min(90,c['h'])+1.-eta,np.sqrt(1.+.45*eta))*urgent
        if c['full']:
            base=c['service']-high
            x,y=linear_sum_assignment(base)
        else:
            long=c['mask']
            n=len(a)
            # Unit of account: service time plus an explicit premium for unproductive access.
            access=eta-c['ride'][None,:]/c['speeds'][:,None]
            cost=c['duration']+self.premium*access-high
            if 'prob' in c:cost+=self.end*min(30.,c['threshold'])*(1.-c['prob'])
            end,tau,v=return_state(self,c)
            u=np.argsort(tau,kind='stable')
            near=u[tau[u]<=min(self.clock_cap,c['h']-1)][:len(long)-n]
            b=len(near)
            next_t=tau[near,None]
            speed=v[near,None]
            travel=c['walk'][end[near,None],c['p']]+.85
            next_service=(travel+c['ride'])/speed
            prior=next_service+(.32+self.premium)*travel/speed
            if self.drift:
                # Retain the Q75-crossing hedge based on the public wave law.
                hedge=((1.-self.mix)*c['credit']*long+self.mix*c['correction'])*np.clip(c['eff']/(c['typical']*self.ttl),.15,1.)
                cost-=hedge
                prior-=c['bonus']
            elif self.prepay:
                adjusted=min(c['price'],float(c['threshold']))
                cost-=adjusted*long
                prior-=adjusted*long
            if self.discount:
                # Equal weight for a window selected uniformly from 1 through clock_cap, including the first possible tick.
                factor=(self.clock_cap+1.-next_t)/(self.clock_cap+1.)
                prior*=np.clip(factor,0.,1.)
            prior*=self.weight
            due=floor((sum(self.assigned.values())+n+b)*c['share']+.5)-sum(v for q,v in self.assigned.items() if q>=c['threshold'])
            joint=max(self.required,due) if self.protect_quota else self.required
            x,y,h,r,trials=seats(np.vstack([cost,prior]),n,long,self.required,urgent,need,joint)
            self.extra.update(near=b,planned_quota=r,planned_long=int(long[y].sum()),future_long=int(long[y[n:]].sum()),
                      forecast_need=due,need3=need,attainable=h,high=int(urgent[y[:n]].sum()),trials=trials,
                      future_rows=[int(c['active'][k][0]) for k in near],future_jobs=[int(c['keys'][k]) for k in y[n:]])
            x,y=x[:n],y[:n]
            base=cost
        if len(x)>1:y=sw.exchange(x,y,base,c['paths'],c['codes'],c['w'])
        return x,y

class EqualSeats(Seats):discount=False
class PaidSeats(Seats):prepay=True
class DeferredSeats(Seats):protect_quota=False
class FarSeats(Seats):clock_cap=60;prepay=True
class QuickSeats(Seats):clock_cap=15;prepay=True
class SlotHedge(Seats):drift=True
class SlotHedgeOff(SlotHedge):clock_cap=0
class SlotEqual(SlotHedge):discount=False
class SlotWide(SlotHedge):clock_cap=60
class SlotStrong(SlotHedge):weight=2.
class SlotLocal(Seats):clock_cap=0
class SlotFree(SlotHedge):urgency=0.;guard=False
