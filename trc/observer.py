"""Post-decision diagnostics. Captured data are never fed into the online search."""
import copy, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from .scenarios import zone, LOOK
from recourse import district_fields
import frontier, counterfactual
from unittest.mock import patch

def verify_market(bid,value,d):
    def full(v):
        return v[linear_sum_assignment(v,maximize=True)].sum()
    t=time.perf_counter()
    price,gain=counterfactual.exact(bid,value,d)
    reduced=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    base=full(bid)
    error=0.
    for j,s in enumerate(d):
        rem=np.delete(bid,j,1)
        w=full(rem)
        aug=full(np.vstack([rem,np.delete(value[s],j)]))
        error=max(error,abs(price[j]-base+w),abs(gain[j]-aug+w))
    direct=(time.perf_counter()-t)*1000
    valid=bid[bid.max(axis=1)>0]
    padded=np.pad(valid,((0,0),(0,len(valid))))
    mark=counterfactual._core(padded,linear_sum_assignment(padded,maximize=True)[1],len(d))
    assert error<1.e-8
    return dict(rows=len(bid),cols=len(d),core=int(np.count_nonzero(mark)),error=error,reduced_ms=reduced,full_ms=direct)

def instrument(cls, state, spatial):
    class Observed(cls):
        def match(self,cost,p,d,keys):
            meta=state['decision']
            capture={}
            full=len(p)<=len(self.available)
            flags=dict(full=full,quota=int(self.required),eligible=len(self.eligible),size=len(p),
                       slots=len(self.available),long_range=getattr(self,'long_range',None))
            meta.update(flags)
            if hasattr(self,'long_range'):
                rank=(3*sum(self.released.values())+3)//4
                total=0
                for threshold,count in sorted(self.released.items()):
                    total+=count
                    if total>=rank: break
                scale=1+self.owner.inputs.d.delay+self.owner.inputs.d.loss
                renew=full and self.long_range and self.renewal
                launch=self.clock==0 and full and not self.long_range and self.launch and len(self.available)>=2
                meta.update(end=bool(self.end and (self.owner.inputs.d.steps-self.clock)/scale<3.5*threshold),
                    launch=launch,renewal=renew,startup=bool(full and self.startup and not renew),
                    market=not full and bool(self.competition),rent=not full and bool(self.rent) and bool(self.owner.assignments),
                    proactive=not full and self.proactive,conditional=bool(not full and self.condition and self.long_range))
            if not spatial or full:
                return super().match(cost,p,d,keys)
            # Fork before prices and scenarios are updated. The owner is read-only during match().
            shadow=copy.copy(self)
            shadow.competition=False
            def log_exact(bid,values,ends):
                capture.update(bid=bid,value=values,d=ends)
                return counterfactual.exact(bid,values,ends)
            deletion=frontier.deletion
            def log_deletion(bid):
                capture.update(bid=bid)
                return deletion(bid)
            with patch.object(frontier,'deletion',log_deletion),patch.object(frontier,'exact',log_exact):
                a,j=super().match(cost,p,d,keys)
            t=time.perf_counter()
            b,k=super(Observed,shadow).match(cost,p,d,keys)
            bid=capture['bid']
            active=bid[bid.max(axis=1)>0]
            best=active.argmax(1) if len(active) else []
            meta.update(competitors=len(bid),valid=len(active),distinct=len(set(best)),
                        changed=sorted(zip(a,j))!=sorted(zip(b,k)),dup=1-len(set(best))/len(best) if len(best) else None)
            if self.clock%20==0 or not state['markets']:
                if 'value' not in capture:
                    # Reconstruct the fixed site valuation when short-range uses deletion only.
                    ride=self.walk[p,d]
                    price=self.price*self.credit if hasattr(self,'price') else max(1.,threshold-5.)*self.credit
                    bonus=min(.98*(threshold-5.),price)*np.array([x in self.eligible for x in keys])
                    capture.update(value=np.maximum(0.,(max(.95*threshold,6.5)+1.5)*self.market_scale-
                                  ((self.walk[:,p]+.85)*self.pickup+ride-bonus)),d=d)
                test=verify_market(**capture)
                state['markets'].append(dict(t=self.clock,**test))
                state['bids'].append(dict(t=self.clock,keys=keys,bid=bid,p=p,d=d,value=capture['value']))
            state['offline']+=time.perf_counter()-t
            return a,j
    return Observed

def spatial_row(r,dm,t,positions,history):
    median=r['median']
    z=lambda p:zone(p,median)
    stage=np.zeros((4,7),int) # pending, idle, soon, committed, actual, empty steps, pickup count
    wait=np.zeros(4,int)
    for k,rec in dm.pool.active.items():
        if rec.assigned_uav is None: stage[z(rec.position),0]+=1
    _,_,disk,grid,loc=district_fields(dm.inputs.net.mask.shape,dm.inputs.net.key,dm.inputs.waves.sites)
    ix=dm.allocator.index
    for i,pt in enumerate(positions):
        if i not in dm.assignments:
            stage[z(pt),1]+=1
        else:
            job=dm.descriptions[dm.assignments[i]]
            dest=job.drop or job.point
            eta=int(disk[ix[job.point],pt[0]+60*pt[1]])
            if job.drop: eta+=int(disk[ix[job.drop],loc[ix[job.point]]])
            stage[z(dest),3]+=1
            if eta/(1-dm.inputs.case.truth.threshold(i)/100)<=LOOK: stage[z(dest),2]+=1
    for h in history[-5:]:
        for pt in h['released_at']:stage[z(pt),4]+=1
        for pt in h['empty_at']:stage[z(pt),5]+=1
        for pt,delay in h['pickup_wait']:
            stage[z(pt),6]+=1
            wait[z(pt)]+=delay
    def tv(p,s):
        return .5*abs(p/p.sum()-s/s.sum()).sum() if p.sum() and s.sum() else None
    supply=stage[:,1]+stage[:,2]
    upcoming=np.zeros(4,int)
    for row in r['requests']:
        if t<=row[1]<t+LOOK: upcoming[z(r['sites'][row[2]])]+=1
    return dict(t=t,zones=stage,wait=wait,D=tv(stage[:,0],supply),no_supply=not supply.any(),
                no_demand=not stage[:,0].any(),upcoming=upcoming,offline_D=tv(upcoming,supply) if t+LOOK<=r['steps'] else None)
