"""DEV v6. Intertemporal service quotas with a discrete marginal cost of the next long admission.

All matching data are fixed within a decision. Only the present rows produce assignments.
"""
from .common import *
from .flowpolicy import quota_exact
from .capacity import seats
from .temporal import positive_slack
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
from service_cost import service_fields
from recourse import district_fields
from prefixes_cost import prefixes,committed_cost,exchange
from traffic_choice import _static
from math import floor
import city_policy,local

def value(cost,long,k):
    i,j=quota_exact(cost,long,k)
    return float(cost[i,j].sum())

def interval(cost,long,k):
    """Subgradients at integral requirements. The left slope at zero is set to zero."""
    end=min(int(long.sum()),len(cost))
    assert 0<=k<=end
    v=value(cost,long,k)
    low=v-value(cost,long,k-1) if k else 0.
    high=value(cost,long,k+1)-v if k<end else low
    assert high>=low-1.e-7 and low>=-1.e-7
    return max(0.,low),max(0.,high)

def requirements(mask,urgent,n,b,r,h,due):
    both=int((urgent&mask).sum())
    u=min(n,int(urgent.sum()),h,n-r+both)
    k=max(r,min(due,int(mask.sum()),n+b-max(u-both,0)))
    return u,k

def support(c,v,mask,urgent,r,h,k,slope):
    """The slope computed on the total-quota relaxation must be fixed across all current actions."""
    g=np.vstack([c,v])
    low,high=interval(g,mask,k)
    price=low+slope*(high-low)
    return price,low,high

def separate(now,next_cost,mask,urgent,r,h,total):
    """Independent first-order losses, with repeated future orders permitted across rows.

    The lower bound on present long assignments is necessary for extendibility.
    """
    m=now.shape[1]
    floor_now=max(r,total-len(next_cost))
    charge=np.zeros(m)
    if len(next_cost):
        i=np.argmin(next_cost,axis=1)
        diff=np.partition(next_cost,1,axis=1)[:,1]-next_cost[np.arange(len(i)),i]
        charge=np.bincount(i,weights=diff,minlength=m)
    return seats(now+charge,len(now),mask,floor_now,urgent,h,floor_now)[:2]

class Cohort(city_policy.Fleet):
    window=60
    weight_urgent=.12
    fixed=None
    slope=.5
    strength=1.
    urgency=True
    shadow='marginal'
    service='joint'
    future_urgency=True
    time_weight='linear'
    use_total=True
    def match(self,cost,p,d,keys):
        if len(keys)<=len(self.available):
            # Unchanged launch and compulsory-service assignment from the common original method.
            return super().match(cost,p,d,keys)
        tape=self.owner.inputs
        net=tape.net
        args=net.mask.shape,net.key,self.sites
        adj,codes,dist,_,_=district_fields(*args)
        _,entry,_=service_fields(*args)
        tight,_=_static(*args)
        w=net.mask.shape[1]
        pos=(self.positions[:,1]*w+self.positions[:,0]).astype(np.int32)
        starts=pos[self.available]
        h=tape.d.steps-self.clock
        active=list(self.owner.assignments.items())
        jobs=[self.owner.descriptions[k] for i,k in active]
        goals=np.array([self.index[o.point] for o in jobs],np.int32)
        drops=np.array([self.index[o.drop] if o.drop is not None else -1 for o in jobs],np.int32)
        depth=min(h,tape.waves.period)
        here=pos[[i for i,k in active]]
        busy=prefixes(here,goals,drops,dist,dist,adj,depth,paired=True)
        approach,route=local.route_cost(adj,dist,entry,w,starts,tight,busy,self.history,self.history_weight,self.flow)
        if not hasattr(self,'walk'):self.walk=dist[:,entry].min(2).T.astype(float)
        walk=self.walk
        n,m=len(starts),len(p)
        vel=np.asarray([1.-tape.case.truth.threshold(i)/100. for i in range(len(pos))])
        speed=vel[self.available,None]
        paths=prefixes(starts,p,d,dist,route,adj,depth)
        acc=entry[p]
        app=np.maximum(1.,approach[:,acc])
        leg=.60*route[d[:,None],acc]+.40*dist[d[:,None],acc]
        eta=(app+leg).min(2)/speed
        base=(self.pickup*app+leg).min(2)/speed
        if active:
            crossing=committed_cost(paths,busy,codes,w)
            eta+=.52*crossing
            base+=self.conflict*crossing
        pop=sum(self.released.values())
        rank=(3*pop+3)//4
        for threshold,num in sorted(self.released.items()):
            rank-=num
            if rank<=0:break
        share=sum(a for l,a in self.released.items() if l>=threshold)/pop
        admitted=sum(a for l,a in self.assigned.items() if l>=threshold)
        long=np.array([k in self.eligible for k in keys])
        urgent=np.array([self.owner.descriptions[k].priority==3 for k in keys])
        if not hasattr(self,'high_seen'):self.high_seen=self.high_count=0
        for k in range(self.high_seen,pop):self.high_count+=self.owner.descriptions[2*k].priority==3
        self.high_seen=pop
        high_assigned=self.high_count-int(urgent.sum())
        need=max(0,self.high_count*(pop-m+n)//pop-high_assigned) if self.urgency else 0
        # Visible commitments only. The remaining pickup leg is zero after pickup.
        active_speed=vel[[i for i,k in active]]
        due=(dist[goals,here]+np.where(drops>=0,walk[goals,drops],0.))/active_speed
        endpoint=np.where(drops>=0,drops,goals)
        priority=np.argsort(due,kind='stable')
        ix=priority[due[priority]<=min(self.window,h-1)][:m-n]
        tau=due[ix,None]
        b=len(ix)
        r=int(self.required)
        demand=floor((pop-m+n+b)*share+.5)-admitted
        u,k=requirements(long,urgent,n,b,r,need,demand)
        if not self.use_total:k=r
        kappa=min(np.log1p((m-n)/len(pos)),2.) if self.fixed is None else self.fixed
        kappa*=self.strength
        ride=walk[p,d]
        unproductive=np.maximum(0.,eta-ride/speed)
        base+=kappa*unproductive
        def quality(t):
            return self.weight_urgent*urgent*positive_slack(min(h,90)+1.-t,np.sqrt(1.+.45*t))
        base-=quality(eta)
        # Drop a common constant per carrier in this cohort. A continuation cannot be committed.
        access=walk[endpoint[ix,None],p]+.85
        v=active_speed[ix,None]
        forecast=((self.pickup+kappa)*access+ride)/v
        if self.future_urgency:forecast-=quality(tau+(access+ride)/v)
        price,low,high=support(base,forecast,long,urgent,r,u,k,self.slope)
        if self.shadow=='none':price=0.
        elif self.shadow=='rank':price=float(threshold)
        now=base-price*long
        if self.time_weight=='linear':q=(self.window+1.-tau)/(self.window+1.)
        elif self.time_weight=='equal':q=np.ones_like(tau)
        elif self.time_weight=='sqrt':q=np.sqrt((self.window+1.-tau)/(self.window+1.))
        later=q*(forecast-price*long)
        required=max(r,k-b)
        proposed=0
        if self.service=='independent':
            x,y=separate(now,later,long,urgent,r,u,k)
        elif self.service=='local':
            x,y,*_=seats(now,n,long,required,urgent,u,required)
        else:
            x,y,uh,kt,tested=seats(np.vstack([now,later]),n,long,r,urgent,u,k)
            assert uh==u and kt==k
            proposed=int(long[y[n:]].sum())
            x,y=x[:n],y[:n]
        assert long[y].sum()>=required and urgent[y].sum()>=u
        self.extra.update(rows=b,high=int(urgent[y].sum()),wanted3=need,reachable3=u,
            target=k,forward=proposed,delta_lo=low,delta_hi=high,dual=price,empty_price=kappa,
            cost_before=float(now[x,y].sum()),return_time=tau.mean() if b else 0.)
        if len(x)>1:y=exchange(x,y,now,paths,codes,w)
        self.extra['cost_after']=float(now[x,y].sum())
        return x,y

class LeftPrice(Cohort):slope=0.
class RightPrice(Cohort):slope=1.
class RankPrice(Cohort):shadow='rank'
class NoPrice(Cohort):shadow='none'
class NoAccessCost(Cohort):fixed=0.
class Work(Cohort):fixed=.6
class Intensive(Cohort):strength=1.8
class NoLater(Cohort):service='local'
class OwnOffer(Cohort):service='independent'
class NoAheadFloor(Cohort):use_total=False
class CurrentQuality(Cohort):future_urgency=False
class EqualTime(Cohort):time_weight='equal'
class RootTime(Cohort):time_weight='sqrt'
class NoUrgent(Cohort):urgency=False;weight_urgent=0.
class FastCare(Cohort):weight_urgent=.24
