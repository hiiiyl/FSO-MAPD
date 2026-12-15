"""Service-chain cost on a directed graph with online congestion estimates."""
from traffic_choice import _static
from numba import njit
from heapq import heappush,heappop
import numpy as np
from policy import ServiceAllocator
from service_cost import service_fields,select_orders
from quotas import quota_matching
from recourse import district_fields
from prefixes_cost import prefixes,committed_cost,exchange

@njit(cache=True)
def route_cost(adj,dist,entry,width,starts,tight,busy,history,relief,scale):
    count=np.zeros(len(adj))
    fx=np.zeros(len(adj));fy=np.zeros(len(adj))
    for k in range(len(busy)):
        for t in range(busy.shape[2]):
            p,m=busy[k,0,t]
            q=adj[p,m]
            if p==q and t>0:continue
            mass=1./(1.+.4*t)
            count[p]+=mass
            fx[p]+=mass*(q%width-p%width);fy[p]+=mass*(q//width-p//width)
    costs=np.empty((2,len(adj),9))
    for p in range(len(adj)):
        for m in range(1,9):
            q=adj[p,m]
            if q<0:continue
            for b in range(2):
                u,v=(p,q) if b==0 else (q,p)
                dx=v%width-u%width;dy=v//width-u//width
                drift=(dx*fx[v]+dy*fy[v])/(dx*dx+dy*dy)
                load=.48*count[v]+.90*max(0.,-drift)-.12*max(0.,drift)
                costs[b,p,m]=1.+.21*(tight[u]+tight[v])+scale*(1.+tight[v])*(load+relief*history[v])
    out=np.full((len(starts)+len(entry),len(adj)),1.e7)
    for k in range(len(out)):
        heap=[(0.,0)]
        heap.pop()
        b=int(k>=len(starts))
        if b==0:
            out[k,starts[k]]=0.
            heappush(heap,(0.,np.int64(starts[k])))
        else:
            for p in entry[k-len(starts)]:
                if out[k,p]!=0:
                    out[k,p]=0.
                    heappush(heap,(0.,np.int64(p)))
        while heap:
            val,p=heappop(heap)
            if val!=out[k,p]:continue
            for m in range(1,9):
                q=adj[p,m]
                if q<0:continue
                v=val+costs[b,p,m]
                if v<out[k,q]:
                    out[k,q]=v
                    heappush(heap,(v,np.int64(q)))
    return out[:len(starts)],out[len(starts):]

class LRoute(ServiceAllocator):
    relief=0.;scale=1.;prefix=1.;future=0.;base=.46;pickup_weight=1.7;drop_weight=1.35
    def allocate(self,buildings,positions,idle,pending):
        net=self.owner.inputs.net
        if not hasattr(self,'history'):self.history=np.zeros(net.mask.size)
        self.history*=.84
        for i,k in self.owner.assignments.items():
            x,y=positions[i];self.history[y*net.mask.shape[1]+x]+=.16
        return super().allocate(buildings,positions,idle,pending)
    def match(self,cost,p,d,keys):
        net=self.owner.inputs.net;w=net.mask.shape[1]
        args=net.mask.shape,net.key,self.sites
        adj,codes,dist,_,_=district_fields(*args)
        tight,_=_static(*args)
        _,entry,_=service_fields(*args)
        pos=(self.positions[:,1]*w+self.positions[:,0]).astype(np.int32)
        starts=pos[self.available]
        depth=min(self.owner.inputs.d.steps-self.clock,self.owner.inputs.waves.period)
        active=list(self.owner.assignments.items())
        goals=np.array([self.index[self.owner.descriptions[k].point] for i,k in active],np.int32)
        drops=np.array([self.index[o.drop] if o.drop is not None else -1 for o in [self.owner.descriptions[k] for i,k in active]],np.int32)
        busy=prefixes(pos[[i for i,k in active]],goals,drops,dist,dist,adj,depth,paired=True)
        approach,route=route_cost(adj,dist,entry,w,starts,tight,busy,self.history,self.relief,self.scale)
        speed=np.array([1-self.owner.inputs.case.truth.threshold(i)/100 for i in self.available])
        acc=entry[p]
        app=np.maximum(1.,approach[:,acc])
        leg=.65*route[d[:,None],acc]+.35*dist[d[:,None],acc]
        time=(self.pickup_weight*app+self.drop_weight*leg).min(2)
        service=self.base*cost+time/speed[:,None]
        if self.future:
            # Estimate distance from each drop disk to its next best remaining service.
            n=len(entry)
            direct=np.min(route[d[:,None],acc],axis=1)
            best=np.full(n,1e5)
            np.minimum.at(best,p,direct)
            slack=route[:,entry].min(2)+best[:,None]
            future=slack.min(0)
            service+=self.future*np.minimum(12.,future[d]-np.min(future))[None,:]
        paths=prefixes(starts,p,d,dist,route,adj,depth)
        if active:service+=self.prefix*committed_cost(paths,busy,codes,w)
        initial=select_orders(service,p,d,self.overlap)
        mask=np.array([k in self.eligible for k in keys])
        a,j=quota_matching(service,mask,self.required,initial)
        if len(a)>1:j=exchange(a,j,service,paths,codes,w)
        return a,j
class LHistory(LRoute):
    relief=1.8
class LChain(LRoute):
    future=.75
class LPush(LRoute):
    scale=2.5; relief=.8
class LNear(LRoute):
    pickup_weight=3.;drop_weight=1.0;relief=.65;prefix=1.5
class LFlat(LRoute):
    scale=0.
class LSurge(LRoute):
    scale=3.;relief=1.7;future=.7
class LForecast(LRoute):
    scale=1.8;relief=1.25;future=.8
class LHistoryOnly(LRoute):
    scale=1.;relief=4.;base=.8
