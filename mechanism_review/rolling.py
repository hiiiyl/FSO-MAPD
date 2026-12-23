"""Independent two-stage lookahead. No Fleet coefficients, demand tape, FSO bids, or motion changes."""
from .common import *
from .flowpolicy import quota_exact
from opportunity import OpportunityAllocator
from recourse import district_fields
from service_cost import service_fields
from scipy.optimize import linear_sum_assignment

class Rolling(OpportunityAllocator):
    """Quota-constrained dispatch, followed by three sampled one-wave reassignment problems."""
    draws=3
    horizon=60
    actions=8
    def __init__(self,owner):
        super().__init__(owner)
        tape=owner.inputs
        net=tape.net
        self.wave=tape.waves
        self.vel=np.array([1.-tape.case.truth.threshold(i)/100. for i in range(tape.d.n)])
        args=(net.mask.shape,net.key,self.sites)
        _,_,self.disk,_,_=district_fields(*args)
        _,self.entries,_=service_fields(*args)
        self.gap=self.disk[:,self.entries].min(2).T
        self.dst=[[self.index[x] for x in q] for q in self.wave.destinations]
    def forecast(self):
        # Public law, counter independent of episode-specific arrival and execution streams.
        # waves.batch is the announced rounded count. Uniform destinations conditional on origin.
        rng=np.random.default_rng([946017,self.clock,len(self.sites),self.wave.batch])
        origins=rng.integers(0,len(self.sites),size=(self.draws,self.wave.batch))
        for ps in origins:
            ds=np.array([self.dst[p][int(rng.random()*len(self.dst[p]))] for p in ps])
            yield ps,ds
    def allocate(self,buildings,positions,idle,pending):
        self.extra={}
        if not idle or not pending:return []
        self.eligible,self.required=self.quota(idle,pending)
        keys=sorted(pending)
        mask=np.array([k in self.eligible for k in keys])
        jobs=[self.owner.descriptions[k] for k in keys]
        p=np.array([self.index[o.point] for o in jobs])
        d=np.array([self.index[o.drop] for o in jobs])
        pr=np.array([o.priority for o in jobs])
        cells=np.array([x+buildings.shape[1]*y for x,y in positions])
        reach=self.disk[p][:,cells[idle]].T
        duration=(np.maximum(1.,reach)+self.gap[p,d]+.75)/self.vel[idle,None]
        # Effective duration includes a small common premium for priority. Only the initial shortlist uses this.
        base=duration/(1+.04*(pr-1))
        a,j=quota_exact(base,mask,self.required)
        q=int(mask[j].sum())
        code=lambda a,j:tuple(sorted((int(u),int(v)) for u,v in zip(a,j)))
        candidates=[(0.,code(a,j))]
        spare=np.ones(len(keys),bool);spare[j]=False
        for i,old in enumerate(j):
            possible=np.flatnonzero(spare & (q-int(mask[old])+mask>=self.required))
            for v in possible[base[a[i],possible].argsort()[:self.actions]]:
                new=j.copy();new[i]=v
                candidates.append((base[a[i],v]-base[a[i],old],code(a,new)))
            for k in range(i):
                new=j.copy()
                new[i],new[k]=j[k],old
                candidates.append((base[a,new].sum()-base[a,j].sum(),code(a,new)))
        options=sorted(candidates)[:self.actions]
        active=list(self.owner.assignments.items())
        due=[];place=[];speeds=[]
        for u,k in active:
            o=self.owner.descriptions[k]
            s=self.index[o.point]
            drop=self.index[o.drop] if o.drop is not None else s
            due.append((max(1,self.disk[s,cells[u]])+self.gap[s,drop])/self.vel[u])
            place.append(drop)
            speeds.append(self.vel[u])
        h=min(self.horizon,self.owner.inputs.d.steps-self.clock)
        dt=self.wave.period-self.clock%self.wave.period
        scenarios=list(self.forecast()) if dt<h else [(np.empty(0,int),np.empty(0,int))]
        best=-np.inf
        samples=[]
        for _,pairs in options:
            aa,jj=np.array(pairs).T
            ready=np.r_[due,duration[aa,jj]]
            end=np.asarray(place+d[jj].tolist(),int)
            speed=np.r_[speeds,self.vel[np.asarray(idle)[aa]]]
            keep=np.ones(len(keys),bool);keep[jj]=False
            immediate=np.maximum(0.,h+1-duration[aa,jj]).sum()
            value=0.
            for px,dx in scenarios:
                origins=np.r_[p[keep],px]
                loaded=self.gap[origins,np.r_[d[keep],dx]]
                begin=np.broadcast_to(ready[:,None],(len(end),len(origins))).copy()
                if len(px):begin[:,-len(px):]=np.maximum(dt,ready[:,None])
                span=(np.maximum(1.,self.gap[end[:,None],origins])+loaded+.75)/speed[:,None]
                reward=np.maximum(0.,h+1-begin-span)
                value+=reward[linear_sum_assignment(reward,maximize=True)].sum()
            merit=immediate+value/len(scenarios)
            samples.append(merit)
            if merit>best+1.e-10:
                best=merit
                ans=pairs
        self.extra=dict(rolling_value=best,rolling_actions=len(options),rolling_change=int(ans!=code(a,j)),
                        rolling_delta=best-samples[0])
        self.assigned.update(self.length(keys[v]) for i,v in ans)
        return [(idle[i],keys[v]) for i,v in ans]
