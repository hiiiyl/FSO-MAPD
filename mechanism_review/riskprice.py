"""DEV v7. Conditional service price across future empirical long-job thresholds."""
from .cohort import *
from traffic_choice import _static
from scipy.special import bdtrc

def tail(n,j,p):
    # P[Bin(n,p) >= j]. Handle constant events, including n=0.
    j=np.asarray(j)
    return np.where(j<=0,1.,np.where(j>n,0.,bdtrc(np.maximum(j-1,0).astype(int),n,np.clip(p,0,1))))

def transitions(counts,law,wave):
    """Return the law of the next Q75 threshold and the conditional expected eligible share."""
    old=np.cumsum(counts)
    pop=int(old[-1])
    current=(3*pop+3)//4
    if wave==0:
        q=int(old.searchsorted(current))
        return [(q,1.,counts[q:].sum()/pop)]
    rank=(3*(pop+wave)+3)//4
    miss=rank-old
    cdf=np.clip(np.cumsum(law),0.,1.)
    cdf[-1]=1.
    p=tail(wave,miss,cdf)
    mass=np.maximum(0.,np.diff(np.r_[0.,p]))
    # Condition on one tagged draw. Split the event that it is at least q into
    # equality and strict inequality. For the other wave-1 draws use binomial tails.
    below=tail(wave-1,miss,cdf)
    strict=below-np.r_[0.,below[:-1]]
    equal=tail(wave-1,miss-1,cdf)-np.r_[0.,below[:-1]]
    weighted=wave*(law*equal+(1.-cdf)*strict)
    assert abs(mass.sum()-1.)<1.e-8
    out=[]
    for q in np.flatnonzero(mass>1.e-11):
        expected=weighted[q]/mass[q]
        assert -1.e-3<=expected<=wave+1.e-3,(q,expected,wave)
        share=(pop-old[q]+counts[q]+np.clip(expected,0.,wave))/(pop+wave)
        out.append((int(q),mass[q],share))
    return out

def insurance(self,now,later,lengths,wave):
    # Conditional means affect only the price proxy. The present quota is never forecast.
    if not hasattr(self,'histogram'):
        prob=np.zeros(int(self.walk.max())+1)
        for i,dests in enumerate(self.owner.inputs.waves.destinations):
            lengths_i=self.walk[i,[self.index[q] for q in dests]].astype(int)
            prob+=np.bincount(lengths_i,minlength=len(prob))/len(dests)
        self.histogram=prob/len(self.sites)
    counts=np.zeros(len(self.histogram),int)
    for length,freq in self.released.items():counts[length]=freq
    all_cost=np.vstack([now,later])
    states=transitions(counts,self.histogram,wave)
    mu=np.zeros(len(lengths))
    records=[]
    for q,p,share in states:
        qualifies=lengths>=q
        done=sum(amount for length,amount in self.assigned.items() if length>=q)
        raw=floor((sum(self.assigned.values())+len(all_cost))*share+.5)-done
        target=min(len(all_cost),int(qualifies.sum()),max(0,raw))
        low,high=interval(all_cost,qualifies,target)
        lam=low+self.slope*(high-low)
        if self.shadow=='rank':lam=float(q)
        if self.shadow=='none':lam=0.
        mu+=p*lam*qualifies
        records.append([q,p,share,target,low,high])
    return mu,records

class Forecast(Cohort):
    waves=2
    slope=1.
    fixed=.6
    future_urgency=False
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
        if h<3.5*threshold:
            # Late service: lost probability of completing this delivery.
            base+=min(30.,threshold)*ndtr((eta-h-.5)/np.maximum(1.3,np.sqrt(.45*eta)+.075*eta))
        # Drop a common constant per carrier in this cohort. A continuation cannot be committed.
        access=walk[endpoint[ix,None],p]+.85
        v=active_speed[ix,None]
        forecast=((self.pickup+kappa)*access+ride)/v
        if self.future_urgency:forecast-=quality(tau+(access+ride)/v)
        horizon=min(self.waves,max(0,(h-1+self.clock%tape.waves.period)//tape.waves.period))
        wave=int(tape.waves.batch*horizon)
        benefit,records=insurance(self,base,forecast,ride,wave)
        now=base-benefit
        if self.time_weight=='linear':q=(self.window+1.-tau)/(self.window+1.)
        elif self.time_weight=='equal':q=np.ones_like(tau)
        elif self.time_weight=='sqrt':q=np.sqrt((self.window+1.-tau)/(self.window+1.))
        later=q*(forecast-benefit)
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
            target=k,forward=proposed,states=len(records),price_paths=records,benefit=benefit[y].sum(),empty_price=kappa,
            cost_before=float(now[x,y].sum()),return_time=tau.mean() if b else 0.)
        if len(x)>1:y=exchange(x,y,now,paths,codes,w)
        self.extra['cost_after']=float(now[x,y].sum())
        return x,y


class Stable(Forecast):waves=0
class Half(Forecast):slope=.5
class FirstWave(Forecast):waves=1
class FourWaves(Forecast):waves=4
class Floating(Forecast):fixed=None
class FutureRank(Forecast):shadow='rank'
class FixedRank(FutureRank):waves=0
class NoHedge(Forecast):shadow='none'
class NoCohort(Forecast):service='local'
class OwnCohort(Forecast):service='independent'
class Even(Forecast):time_weight='equal'
class NoTarget(Forecast):use_total=False
class Relaxed(Forecast):weight_urgent=0.;urgency=False
class Protected(Forecast):weight_urgent=.22

class PriceCare(RightPrice):weight_urgent=.20
class PriceGoal(RightPrice):weight_urgent=.20;future_urgency=False
class RankCare(RankPrice):weight_urgent=.20
class HedgeCare(FutureRank):weight_urgent=.20
class PriceStep(RightPrice):fixed=.60
class PriorityStep(PriceStep):weight_urgent=.20
