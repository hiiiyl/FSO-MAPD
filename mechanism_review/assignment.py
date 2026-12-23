"""A common rectangular assignment for admissions now and contingent service at forecast return times."""
from .common import *
from . import switch as sw,survive
from .temporal import due_features,positive_slack,protect,traffic
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
from .batchvalue import V

def combined(cost,bid,long,r,urgent,h):
    """Hard long quota, then maximum attainable urgent target, then minimum common cost.

    Only idle rows have admission restrictions. In-transit rows receive private zero outside options.
    Branch on required current rows if the relaxation is infeasible. No assignment is rounded.
    """
    n,m=cost.shape
    assert n<=m and long.sum()>=r and r<=n
    k=len(bid)
    v=np.zeros((n+k,bid.shape[1]+k))
    v[n:,:bid.shape[1]]=-bid
    v[:n]=np.inf
    v[:n,:m]=cost
    h=min(n,int(urgent.sum()),n-r+int((long&urgent).sum()),h)
    rows,cols=linear_sum_assignment(v)
    sol=cols[:n]
    if long[sol].sum()>=r and urgent[sol].sum()>=h:
        return rows[:n],sol,h,v[rows,cols].sum(),1
    tested=1
    best=np.inf
    for a in combinations(range(n),r):
        l=v.copy()
        l[np.ix_(a,np.flatnonzero(~long))]=np.inf
        for b in combinations(range(n),h):
            z=l.copy()
            z[np.ix_(b,np.flatnonzero(~urgent))]=np.inf
            tested+=1
            try:i,j=linear_sum_assignment(z)
            except ValueError:continue
            val=z[i,j].sum()
            if val<best:
                best=val
                x=i[:n]
                y=j[:n]
    assert np.isfinite(best) and long[y].sum()>=r and urgent[y].sum()>=h
    return x,y,h,best,tested

def reference_wave(self,c,steps):
    # Repeated deterministic draws from the public site law, independent of the test streams.
    size=self.owner.inputs.waves.batch
    period=self.owner.inputs.waves.period
    waits=period-self.clock%period+np.arange(steps)*period
    waits=np.repeat(waits[waits<c['h']],size)
    rng=np.random.default_rng([713059,self.clock,len(self.sites),size])
    p=rng.integers(0,len(self.sites),len(waits))
    if not hasattr(self,'dest'):
        self.dest=[[self.index[q] for q in a] for a in self.owner.inputs.waves.destinations]
    d=np.array([self.dest[t][int(u*len(self.dest[t]))] for t,u in zip(p,rng.random(len(p)))],int)
    return p,c['walk'][p,d],waits

def offers(self,c):
    z,end,lag,v=due_features(self,c)
    p=c['p']
    ride=c['ride']
    price=c['bonus']
    wait=np.zeros(len(p))
    if self.waves:
        pnew,trip,delta=reference_wave(self,c,self.waves)
        p=np.r_[p,pnew]
        ride=np.r_[ride,trip]
        price=np.r_[price,(trip>=c['threshold'])*min(.98*c['s0'],c['price'])]
        wait=np.r_[wait,delta]
    if not len(end):return np.empty((0,len(p)))
    t=lag[:,None]
    speed=v[:,None]
    trip=c['walk'][end[:,None],p]+.85
    work=(self.pickup*trip+ride)/speed
    span=min(c['h'],self.window)
    baseline=(max(.95*c['threshold'],6.5)+1.5)/speed
    # One service and the next renewal under a common reference cycle.
    cycle=len(c['pos'])*c['tape'].waves.period/c['tape'].waves.batch
    def area(x):
        duration=t+x
        sigma=np.sqrt(1.+.45*duration)
        slack=span+1-duration
        return positive_slack(slack,sigma)+positive_slack(slack-cycle,np.sqrt(sigma**2+.45*cycle)),ndtr(slack/sigma)
    value,prob=area(work)
    alt,_=area(baseline)
    # Quota credit is earned once, independently of any renewal.
    raw=np.maximum(0.,value-alt+price*prob/speed)
    if self.survival:
        s=survive.survival(z,lag,survive.coef())
        raw[:,:len(z)]*=s
    # Project only actions available when the carrier is released. Waiting is not an option.
    overlap=np.exp(-t/(cycle*.5))
    return (raw*overlap)*(wait<=t)

class Calendar(sw.Off):
    """The future matching cannot promise the same service to two carriers."""
    rent=0.
    priority_weight=.13
    guard=True
    waves=4
    survival=False
    window=120
    market_kind='joint'
    work_share=0.
    def finish(self,c,a,j):
        high,need=protect(self,c,len(j))
        if not self.guard:need=0
        eta=c['eta']
        h=min(c['h'],90)
        bonus=self.priority_weight*positive_slack(h+1.-eta,np.sqrt(1.+.45*eta))*high
        cost=c['service']-bonus
        if c['full']:
            x,y=linear_sum_assignment(cost)
        else:
            # Remove a common fraction of productive loaded work when queuing is sustained.
            # This favours fewer empty movements without changing the count-based obligation.
            cost+=self.work_share*(eta-c['ride'][None,:]/c['speeds'][:,None])
            bid=offers(self,c)
            m=len(c['keys'])
            price=sw.deletion(bid)[:m]
            if self.market_kind=='off':
                bid=bid[:0]
            elif self.market_kind=='sum':
                bid=bid[:0]
                cost=cost+price
            elif self.market_kind=='unshared':
                if len(bid):
                    i=bid.argmax(1)
                    gain=bid.max(1)-np.partition(bid,-2,axis=1)[:,-2]
                    cost=cost+np.bincount(i,weights=gain,minlength=m)[:m]
                bid=bid[:0]
            elif self.market_kind=='old':
                bid=bid[:0]
                cost=cost+c['P']
            x,y,hstar,obj,tests=combined(cost,bid,c['mask'],self.required,high,need)
            joint=V(bid)-V(np.delete(bid,y,axis=1)) if len(bid) else 0.
            assert abs(obj-cost[x,y].sum()+V(bid)-joint)<1.e-6
            self.extra.update(need3=need,attainable=hstar,high=high[y].sum(),joint=joint,
                single=price[y].sum(),trials=tests,admission_slack=c['mask'][y].sum()-self.required,
                access=(eta[x,y]-c['ride'][y]/c['speeds'][x]).sum())
        if len(x)>1:y=sw.exchange(x,y,cost,c['paths'],c['codes'],c['w'])
        return x,y
class Known(Calendar):waves=0
class Risk(Calendar):survival=True
class Balance(Calendar):work_share=.65
class Cycle(Calendar):work_share=.35;waves=0
class NoPlan(Calendar):market_kind='off'
class Independent(Calendar):market_kind='unshared'
class Additive(Calendar):market_kind='sum'
class LegacyLoss(Calendar):market_kind='old'
class OpenClass(Calendar):priority_weight=0.;guard=False
class Expedite(Calendar):priority_weight=.25
