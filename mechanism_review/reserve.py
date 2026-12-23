"""DEV v2. Joint withdrawal protection for imminent returns, without a speculative second gain."""
from .common import *
from . import switch as sw,survive
from .temporal import due_features,positive_slack,protect,make_pool,traffic
from .batchvalue import V
from scipy.special import ndtr,expit
from scipy.optimize import linear_sum_assignment

def supply_bids(c,mu,end,tau,v,mode='risk'):
    """Difference in expected completed service area relative to a public reference duration.
    Row forecasts remain immutable for every candidate. Only current pending jobs can be sold.
    """
    if not len(end):return np.empty((0,len(c['p'])))
    dis=c['walk'][end[:,None],c['p']]
    d=tau[:,None]
    speed=v[:,None]
    task=(np.maximum(1.,dis)+c['ride']+.75)/speed
    span=min(120,c['h'])+1.
    # Expected pickup access burden for a future request from the empirical supply.
    if mode=='access':
        standard=(c['ride']+.75+np.mean(np.sort(c['walk'],axis=0)[:max(2,len(c['walk'])//4)],0)[c['p']])/speed
    else:standard=c['threshold']/speed
    def area(total):
        sigma=np.sqrt(1.+.45*total)
        return positive_slack(span-total,sigma),ndtr((span-total)/sigma)
    gain,prob=area(d+task)
    outside,_=area(d+standard)
    # Reprice the admission credit only if the order can finish by the lookahead horizon.
    credit=(0. if mode=='access' else c['bonus'])*prob
    raw=np.maximum(0.,gain-outside+credit)
    if mode=='undiscounted':return raw
    beta=survive.coef()
    # A focal carrier is excluded from the competition covariates for its own option.
    # This is an explicit sensitivity model, not a causal survival probability.
    close=np.exp(-dis/8.)
    early=close*np.exp(-d/15.)
    risk=mu[None,:]+beta[1]*np.log(np.maximum(.25,d)/30.)
    if mode!='all':
        for weights,b in [(close,beta[8]),(early,beta[9])]:
            tot=weights.sum(0)
            risk+=b*(np.log1p(np.maximum(0.,tot-weights))-np.log1p(tot))
    return raw*expit(risk)

class Reserve(sw.Off):
    rent=0.
    guard=True
    priority_weight=.105
    model='risk'
    variant='batch'
    access_price=1.
    def finish(self,c,a,j):
        high,need=protect(self,c,len(j))
        if not self.guard:need=0
        t=c['eta']
        sig=np.sqrt(1.+.45*t)
        # Incremental area credit only through the observable service horizon.
        credit=positive_slack(min(90,c['h'])+1.-t,sig)*self.priority_weight*high
        base=c['service']-credit
        if c['full']:
            x,y=linear_sum_assignment(base)
            if len(x)>1:y=sw.exchange(x,y,base,c['paths'],c['codes'],c['w'])
            return x,y
        mu,end,tau,v=due_features(self,c)
        bid=supply_bids(c,mu,end,tau,v,self.model)
        price=sw.deletion(bid)
        near=np.exp(-tau/max(1.,c['typical']*.55))
        original=near[:,None]*c['value'][end]
        conventional=sw.deletion(original)
        candidates,attain=make_pool(c,[base,base+price,base+2.2*conventional],self.required,high,need,6)
        old=V(bid)
        best=np.inf
        for x,y in candidates:
            if self.variant=='batch':
                loss=old-V(np.delete(bid,y,axis=1)) if len(y)>1 else float(price[y].sum())
            elif self.variant=='separate':loss=price[y].sum()
            elif self.variant=='plain':loss=0.
            elif self.variant=='independent':
                # Independent carriers may claim the same remaining task. No joint price competition.
                if len(bid):
                    loss=(bid.max(1)-np.delete(bid,y,axis=1).max(1)).sum()
                else:loss=0.
            elif self.variant=='original':loss=2.2*conventional[y].sum()
            else:raise ValueError(self.variant)
            val=base[x,y].sum()+traffic(c,x,y)+self.access_price*loss
            if val<best:
                best=val
                result=x,y
                reported=dict(hold=loss,need3=need,feasible3=attain,priority_count=high[y].sum(),credit3=credit[x,y].sum(),
                   offers=len(candidates),surplus=old,return_mean=tau.mean() if len(tau) else 0.)
        self.extra.update(reported)
        return result
class NoReserve(Reserve):variant='plain'
class Separate(Reserve):variant='separate'
class Unshared(Reserve):variant='independent'
class Inherited(Reserve):variant='original'
class Access(Reserve):model='access'
class NoTime(Reserve):model='undiscounted'
class RiskAll(Reserve):model='all'
class FreeService(Reserve):guard=False;priority_weight=0.
class StrongService(Reserve):priority_weight=.24
