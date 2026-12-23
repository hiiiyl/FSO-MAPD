"""DEV v1. Time-varying availability-weighted recourse and two simultaneous service constraints."""
from .common import *
from . import switch as sw
from . import survive
from .batchvalue import V,opportunity,ranked
from .flowpolicy import quota_exact
from prefixes_cost import conflict
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

class PoolBase(sw.On):
    def finish(self,c,i,j):
        original,joint,meta=ranked(self,c,i,j)
        self.extra.update(meta)
        return original
class PoolJoint(sw.On):
    def finish(self,c,i,j):
        original,joint,meta=ranked(self,c,i,j)
        self.extra.update(meta)
        return joint

def constrained(cost,mask,required,high,wanted):
    """Exact rectangular assignment by enumerating required vehicle sets. Only used when m>n."""
    n,m=cost.shape
    a,j=quota_exact(cost,mask,required)
    if high[j].sum()>=wanted:return a,j,wanted
    assert n<m
    upper=min(wanted,int(high.sum()),n,max(0,n-required)+int((mask&high).sum()))
    for target in range(upper,-1,-1):
        best=np.inf
        for idx in combinations(range(n),target):
            z=cost.copy()
            z[np.ix_(idx,~high)]=np.inf
            if not np.isfinite(z).any(1).all():continue
            try:x,y=quota_exact(z,mask,required)
            except ValueError:continue
            if cost[x,y].sum()<best:
                best=cost[x,y].sum()
                a,j=x,y
        if np.isfinite(best):return a,j,target
    raise ArithmeticError('long quota infeasible')

def traffic(c,a,j):
    if len(a)==1:return 0.
    path=c['paths'][a,j]
    return sum(conflict(path[u],path[v],c['codes'],c['w']) for u in range(len(a)) for v in range(u))

def return_state(self,c):
    if not c['active']:return np.empty(0,int),np.empty(0),np.empty(0)
    vel=np.array([1-c['tape'].case.truth.threshold(i)/100 for i,k in c['active']])
    return c['endpos'],c['close']/vel,vel

def due_features(self,c):
    end,tau,v=return_state(self,c)
    age=np.array([self.clock-self.owner.descriptions[k].release for k in c['keys']])
    feat=survive.features(c['p'],c['ride'],c['pr'],age,c['threshold'],c['walk'],end,tau,len(c['pos']))
    return feat@survive.coef(),end,tau,v

def positive_slack(b,s):
    return b*ndtr(b/s)+s*np.exp(-.5*(b/s)**2)/np.sqrt(2*np.pi)

def market(c,profile,end,tau,v,life,discount=True):
    # Relative to a public-duration outside option on the same returning vehicle.
    # Time, survival, and competition features remain fixed across every subset.
    if len(tau)==0:return np.zeros((0,len(c['keys'])))
    access=c['walk'][end[:,None],c['p']]
    travel=(np.maximum(1.,access)+c['ride']+.75)/v[:,None]
    total=travel+tau[:,None]
    residual=min(c['h'],life)+1-total
    dev=np.sqrt(.45*total+1.)
    area=positive_slack(residual,dev)
    base=float(c['threshold'])+tau[:,None]
    outside=positive_slack(min(c['h'],life)+1-base,np.sqrt(.45*base+1.))
    credit=c['bonus']*ndtr(residual/dev)
    available=survive.survival(profile,tau,survive.coef()) if discount else 1.
    return np.maximum(0.,area-outside+credit)*available

def protect(self,c,slots):
    high=c['pr']==3
    pending=len(c['keys'])
    pop=sum(self.released.values())
    if not hasattr(self,'high_seen'):self.high_seen=self.high_count=0
    for k in range(self.high_seen,pop):self.high_count+=self.owner.descriptions[2*k].priority==3
    self.high_seen=pop
    assigned=self.high_count-int(high.sum())
    need=(self.high_count*(pop-pending+slots))//pop-assigned
    return high,max(0,need)

def make_pool(c,values,quota,high,need,k=10):
    """Union of action neighborhoods generated once for every counterfactual arm."""
    cand={}
    for score in values:
        a,j,achieve=constrained(score,c['mask'],quota,high,need)
        def push(x,y):
            ident=tuple(sorted(zip(x.tolist(),y.tolist())))
            if ident not in cand:cand[ident]=(x.copy(),y.copy())
        push(a,j)
        if len(a)>1:push(a,sw.exchange(a,j,score,c['paths'],c['codes'],c['w']))
        left=np.ones(len(high),bool);left[j]=False
        choices=[]
        for t,q in enumerate(j):
            ok=left & (int(c['mask'][j].sum())-int(c['mask'][q])+c['mask']>=quota) & (int(high[j].sum())-int(high[q])+high>=achieve)
            v=np.flatnonzero(ok)
            for u in v[np.argsort(score[a[t],v],kind='stable')[:k]]:
                choices.append((score[a[t],u]-score[a[t],q],t,u))
        for _,t,v in sorted(choices)[:k-1]:
            y=j.copy();y[t]=v;push(a,y)
    return list(cand.values()),achieve

class Area(sw.Off):
    life=90
    mode='joint'
    guard=True
    discount=True
    urgency=.075
    rent=0.
    def finish(self,c,i,j):
        high,need=protect(self,c,len(j))
        if not self.guard:need=0
        base=c['service']-self.urgency*high*np.maximum(0.,min(90,c['h'])+1.-c['eta'])
        if c['full']:
            a,b=linear_sum_assignment(base)
            return a,sw.exchange(a,b,base,c['paths'],c['codes'],c['w']) if len(a)>1 else b
        profile,end,tau,v=due_features(self,c)
        bid=market(c,profile,end,tau,v,self.life,self.discount)
        price=sw.deletion(bid)
        pool,target=make_pool(c,[base,base+price,base+c['P']],self.required,high,need)
        valid=sorted(set((int(u),int(q)) for a,b in pool for u,q in zip(a,b)))
        ai,bj=np.asarray(valid).T
        w=market(c,profile,c['d'][bj],c['eta'][ai,bj],c['speeds'][ai],self.life,self.discount)
        wt=dict(zip(valid,w))
        old=V(bid);records={}
        best=np.inf
        for a,b in pool:
            row=np.stack([wt[u,q] for u,q in zip(a,b)])
            l,g=opportunity(bid,row,b,old)
            if self.mode=='alone':
                l,g=0.,sum(np.max(np.delete(u,q),initial=0.) for u,q in zip(row,b))
            if self.mode=='none':l=g=0.
            if self.mode=='loss':g=0.
            if self.mode=='separate' and len(b)>1:
                l,g=np.sum([opportunity(bid,r[None,:],[q],old) for r,q in zip(row,b)],axis=0)
            cost=base[a,b].sum()+traffic(c,a,b)+l-g
            if cost<best:
                best=cost
                answer=(a,b)
                records=dict(loss=l,gain=g,eta=c['eta'][a,b].mean(),high_served=high[b].sum(),urgency=need,
                             attainable=target,choices=len(pool),changed=set(zip(i,j))!=set(zip(a,b)))
        self.extra.update(records)
        return answer

class Area30(Area):life=30
class AreaLoss(Area):mode='loss'
class AreaIndep(Area):mode='alone'
class AreaOff(Area):mode='none'
class AreaFree(Area):guard=False;urgency=0.
class AreaSoft(Area):guard=False
class AreaStatic(Area):discount=False
class AreaSingle(Area):mode='separate'
