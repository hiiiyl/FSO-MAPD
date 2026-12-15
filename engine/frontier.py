"""Causal service valuation for hard, cumulative admission constraints."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from recourse import district_fields
from service_cost import service_fields,select_orders
from quotas import quota_matching
from prefixes_cost import prefixes,committed_cost,exchange
from traffic_choice import _static
import local

from counterfactual import exact
from scipy.special import ndtr

def deletion(v):
    """Exact value losses for deleting any one column of a nonnegative matching."""
    n,m=v.shape
    out=np.zeros(m)
    if not n or not m:return out
    v=np.column_stack((v,np.zeros((n,n))))
    rows,j=linear_sum_assignment(v,maximize=True)
    value=v[rows,j]
    spare=np.ones(v.shape[1],bool)
    spare[j]=False
    alt=v[:,spare].max(1)
    reduced=v[:,j]-value
    for _ in range(n-1):
        new=np.maximum(alt,(reduced+alt).max(1))
        if (new<=alt+1e-10).all():break
        alt=new
    idx=j<m
    out[j[idx]]=np.maximum(0.,value[idx]-alt[idx])
    return out


from scipy.special import comb

def threshold_law(waves,walk,lengths,depth):
    # Each order independently chooses a pickup from the public mixture and
    # a destination uniformly among the site's admissible endpoints.
    n=len(walk)
    idx={p:i for i,p in enumerate(waves.sites)}
    bins=1+int(walk.max())
    hist=np.zeros((n,bins))
    for a,options in enumerate(waves.destinations):
        target=[idx[t] for t in options]
        hist[a]=np.bincount(walk[a,target].astype(int),minlength=bins)/len(options)
    pop=hist.mean(axis=0)
    period=len(waves.hubs)
    if waves.pattern=='rotating':
        law=.25*pop+.75*hist[np.asarray(waves.hubs)].mean(axis=1)
    else:
        law=np.broadcast_to(pop,(period,bins))
    cdf=np.clip(law.cumsum(axis=1),0.,1.)
    cdf[:,-1]=1.
    k=np.arange(waves.batch+1)
    pmf=comb(waves.batch,k)*cdf[:,:,None]**k*(1-cdf[:,:,None])**(waves.batch-k)
    # The future empirical rank is a cumulative count test at every integer
    # cutoff. Precompute exact sums of binomials, one phase at a time.
    out=[]
    previous=np.ones((period,bins,1))
    share=np.zeros_like(cdf)
    for shift in range(1,depth+1):
        inc=np.roll(pmf,-shift,0)
        nxt=np.empty((period,bins,shift*waves.batch+1))
        for phase in range(period):
            for q in range(bins):
                nxt[phase,q]=np.convolve(previous[phase,q],inc[phase,q])
        share=share+waves.batch*(1.-np.roll(cdf,-shift,0))
        previous=nxt
        out.append((nxt[:,:,::-1].cumsum(axis=2)[:,:,::-1],share.copy()))
    return out


class Fleet(local.LHistory):
    """One current assignment per aircraft. Estimates never reserve an uncommitted order."""
    credit=1.43;stock=5.;priority=.56;pickup=1.32;loaded=1.
    market=2.5;continuation=.8;startup=1.2;end=1.7;conflict=.64
    history_weight=1.8;flow=1.;lifetime=.58;rent=.9;market_scale=1.;ttl=.95;radius=.65;multiple=1.
    fee=0.
    renewal=True;competition=True;condition=True;proactive=True;more_search=False
    def __init__(self,owner):
        super().__init__(owner)
        xy=np.asarray(self.sites)
        span=np.median(np.abs(xy[:,None,:]-xy[None,:,:]).max(axis=2))
        self.long_range=bool(span>3*owner.inputs.waves.period)
        if self.long_range:
            self.market=2.2
            self.lifetime=.55
            self.fee=1.
            self.stock=6.

    mix=.68
    horizon=4
    factor=1.07
    lead=.60
    def admission(self,walk,ride,price,threshold,slots,close):
        waves=self.owner.inputs.waves
        if not hasattr(self,'table'):
            self.table=threshold_law(waves,walk,self.released,self.horizon)
        bins=self.table[0][1].shape[1]
        cut=np.arange(bins)
        assigned=np.zeros(bins)
        for q,k in self.assigned.items():assigned[q]=k
        seated=assigned.sum()
        long=assigned[::-1].cumsum()[::-1]
        period=waves.period
        step=self.clock//period
        if getattr(self,'phase_key',None)!=step:
            counts=np.zeros(bins)
            for q,k in self.released.items():counts[q]=k
            cumulative=counts.cumsum()
            self.scenarios=[]
            for s,(tails,expected_above) in enumerate(self.table,1):
                total=int(cumulative[-1])+waves.batch*s
                target=(3*total+3)//4
                missing=target-cumulative.astype(int)
                phase=step%len(tails)
                # P(threshold <= q) = P(current and arriving count <= q reaches target)
                mass=tails[phase,cut,missing.clip(0,waves.batch*s)]
                mass[missing>waves.batch*s]=0.
                mass[missing<=0]=1.
                weight=np.diff(np.r_[0.,mass]).clip(min=0.)
                chance=(cumulative[-1]-cumulative+expected_above[phase])/total
                self.scenarios.append((weight,np.r_[1.,chance[:-1]]))
            self.phase_key=step
        # Blend the bid across admission dates with enough remaining time.
        scale=1+self.owner.inputs.d.delay+self.owner.inputs.d.loss
        effective=(self.owner.inputs.d.steps-self.clock)/scale
        steps0=period-self.clock%period
        clock=min(4*period,max(6.,threshold)*scale)
        total=np.zeros(bins)
        den=0.
        for s,(mass,frac) in enumerate(self.scenarios):
            u=steps0+period*s
            if u>=effective*scale:break
            # Forecast only seats that can be freed by existing commitments.
            returning=ndtr((u/scale+.5-close)/np.maximum(1.,.19*close+.75)).sum()
            head=long-frac*seated
            need=(returning+slots)*frac-head
            claim=np.clip((need+self.lead)/(1+self.lead),0.,1.)
            rel=np.clip((cut-4.)/max(1.,threshold-4.),.5,1.8)
            w=np.exp(-u/clock)
            total+=w*mass*claim*rel
            den+=w
        if not den:
            return np.zeros(len(ride))
        return price*self.factor*total.cumsum()[ride.astype(int)]/den

    def match(self,cost,p,d,keys):
        tape=self.owner.inputs
        net=tape.net;w=net.mask.shape[1]
        args=net.mask.shape,net.key,self.sites
        adj,codes,dist,_,_=district_fields(*args)
        tight,_=_static(*args)
        _,entry,_=service_fields(*args)
        pos=(self.positions[:,1]*w+self.positions[:,0]).astype(np.int32)
        starts=pos[self.available]
        h=tape.d.steps-self.clock
        depth=min(h,tape.waves.period)
        active=list(self.owner.assignments.items())
        jobs=[self.owner.descriptions[k] for i,k in active]
        goals=np.array([self.index[o.point] for o in jobs],np.int32)
        drops=np.array([self.index[o.drop] if o.drop is not None else -1 for o in jobs],np.int32)
        busy=prefixes(pos[[i for i,k in active]],goals,drops,dist,dist,adj,depth,paired=True)
        approach,route=local.route_cost(adj,dist,entry,w,starts,tight,busy,self.history,self.history_weight,self.flow)
        speeds=np.array([1-tape.case.truth.threshold(i)/100 for i in self.available])
        acc=entry[p]
        app=np.maximum(1.,approach[:,acc])
        leg=.60*route[d[:,None],acc]+.40*dist[d[:,None],acc]
        duration=(self.pickup*app+self.loaded*leg).min(2)/speeds[:,None]
        paths=prefixes(starts,p,d,dist,route,adj,depth)
        if active:
            crossing=committed_cost(paths,busy,codes,w)
            duration+=self.conflict*crossing
        pr=np.array([self.owner.descriptions[k].priority for k in keys])
        service=duration-self.priority*(pr-2)
        mask=np.array([k in self.eligible for k in keys])
        pop=sum(self.released.values())
        rank=(3*pop+3)//4
        cum=0
        for threshold,num in sorted(self.released.items()):
            cum+=num
            if cum>=rank:break
        share=sum(n for l,n in self.released.items() if l>=threshold)/pop
        surplus=sum(n for l,n in self.assigned.items() if l>=threshold)-share*sum(self.assigned.values())
        # Unit shadow value of a forced assignment. Demand is observed, not forecast from a tape.
        if mask.any() and (~mask).any():
            gap=np.min(duration[:,mask],1)-np.min(duration[:,~mask],1)
            if not hasattr(self,'price'):self.price=max(1.,threshold-5.)
            observed=np.minimum(gap,np.maximum(4.,threshold*1.5))
            self.price=max(0.,self.price+.075*threshold*(share-np.mean(observed<=self.price)))
        price=getattr(self,'price',max(1.,threshold-5.))*self.credit
        stock=np.clip(1.-max(0,surplus-.5)/(self.stock+.01),0.,1.)
        eff=h/(1+tape.d.delay+tape.d.loss)
        eta=(np.maximum(1.,approach[:,acc]) + leg).min(2)/speeds[:,None]
        if active:eta+=.52*crossing
        full=len(keys)<=len(starts)
        if not hasattr(self,'walk'):
            self.walk=dist[:,entry].min(2).T.astype(float)
        walk=self.walk
        typical=max(6.,float(np.median(walk)))
        ride=walk[p,d]
        s0=threshold-5.
        credit=price*stock
        if not full:
            # A virtual post-service market for orders available now.
            # One bidder per committed vehicle, zero surplus for no trade.
            margin=(max(.95*threshold,6.5)+1.5)*self.market_scale
            bonus=(min(.98*s0,price) if self.proactive else 0.)*mask
            service_next=(walk[:,p]+.85)*self.pickup+ride-bonus
            value=np.maximum(0.,margin-service_next)
            bid=np.zeros((0,len(p)))
            if active:
                here=pos[[i for i,k in active]]
                close=dist[goals,here]+np.where(drops>=0,walk[goals,drops],0.)
                endpos=np.where(drops>=0,drops,goals)
                slack=np.clip((eff-close)/max(6.,.8*typical),0,1.)
                bid=np.exp(-close[:,None]/(self.lifetime*typical))*value[endpos]*slack[:,None]
            if not self.competition:
                bid=np.empty((0,len(p)))
            if self.long_range and self.condition:
                price1,nxt=exact(bid,value,d)
            else:
                # Fast optimistic bound using pre-withdrawal opportunity prices.
                price1=deletion(bid)
                adjusted=value-price1
                largest=adjusted.argmax(1)
                first=adjusted.max(1)
                adjusted[np.arange(len(walk)),largest]=-np.inf
                second=np.maximum(0,adjusted.max(1))
                nxt=np.where(largest[d]==np.arange(len(p)),second[d],first[d])
            service+=self.market*price1
            if self.continuation or self.rent:
                attenuation=np.clip((eff-eta)/max(6.,.8*typical),0,1.)
                service-=self.continuation*attenuation*nxt
                if (self.rent or self.fee) and active:
                    # Compare supply already committed to this site with present and
                    # expected pickup opportunities. A common distance kernel is
                    # evaluated at each actual pending drop disk, not map centers.
                    reach=np.exp(-walk/(self.radius*typical))
                    occupied=reach[:,endpos] @ np.exp(-close/(1.4*typical))
                    available=reach[:,p] @ np.exp(-np.maximum(0,ride-bonus-6)/(.45*typical))
                    waves=tape.waves
                    if waves.pattern=='rotating':
                        rot=np.array([waves.hubs[(self.clock//waves.period+u)%len(waves.hubs)] for u in (1,2,3,4)])
                        expected=reach[:,rot].mean(2).mean(1)*.75+reach.mean(1)*.25
                    else:expected=reach.mean(1)
                    prior=expected*len(pos)
                    rent=np.log((1.+occupied)/(1.+available+prior))
                    if self.fee:
                        # Estimate the total service already offered at the next entry.
                        gate=entry[d]
                        heat=self.history[gate].mean(1)
                        free=1.-np.minimum(.90,heat)
                        service-=self.fee*np.log(free)[None,:]
                    service+=self.rent*typical*(rent[d]-rent.mean())*attenuation
            if self.proactive:
                correction=self.admission(walk,ride,price,threshold,len(starts),close if active else np.empty(0)) if self.mix else 0.
                blend=self.mix
                service-=((1.-blend)*credit*mask+blend*correction)*np.clip(eff/(typical*self.ttl),.15,1.)
        # Give extra value to a delivery that changes the chance of meeting the horizon.
        if self.end and eff<3.5*threshold:
            prob=ndtr((eff+.5-eta)/np.maximum(1.3,np.sqrt(.45*eta)+.075*eta))
            service+=self.end*min(30.,threshold)*(1.-prob)
        if full and self.startup and not (self.long_range and self.renewal):
            # Favor chains where the first delivery can be followed by an additional one.
            length=typical*self.multiple*.66/speeds[:,None]+1.5
            gain=ndtr((eff-eta-length)/(.17*length+1.3))
            service-=self.startup*typical*gain
        if full and self.long_range and self.renewal:
            # A renewal estimate for an idle vehicle. Successive short/long service times
            # are estimated from the public sites; no future realization is looked up.
            dev=np.maximum(1.,np.sqrt(.45*eta)+.065*eta)
            short=(4.+.34*typical)/speeds[:,None]
            long=(2.+1.12*threshold+.12*typical)/speeds[:,None]
            rate=np.clip(share,.2,.45)
            available=eff-eta
            total=ndtr((available+.5)/dev)
            from math import comb
            for step in range(1,5):
                for k in range(step+1):
                    span=(step-k)*short+k*long
                    variance=dev**2+(step-k)*(.30*short)**2+k*(.16*long)**2
                    ww=comb(step,k)*rate**k*(1-rate)**(step-k)
                    total+=ww*ndtr((available-span)/np.sqrt(variance))
            mac=.65*typical
            # Estimate useful capacity after the first delivery. Endpoint mass
            # and the integrated positive remaining time have different units.
            value=(speeds[:,None]/speeds.mean())**1.
            idle=np.maximum(0.,eff-eta)
            prob=ndtr((eff+.5-eta)/dev)
            smooth=idle*prob+dev*np.exp(-.5*((eff-eta)/dev)**2)/np.sqrt(2.*np.pi)
            excess=duration-eta
            service=.45*value*(excess+eff-smooth)-mac*(total+1.15*prob)
        a,j=quota_matching(service,mask,self.required,select_orders(service,p,d,self.overlap))
        if len(a)>1:
            j=exchange(a,j,service,paths,codes,w)
            if self.more_search:
                from alns import improve
                j=improve(a,j,service,paths,codes,w,mask,self.required,self.clock+179)
        return a,j
