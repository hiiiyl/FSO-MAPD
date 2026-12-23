"""Additional development from D07 only. Chain potential on the physical pickup and delivery disks."""
from .common import *
from . import lanes
from trc import engine
from contextlib import contextmanager
from unittest.mock import patch
from numba import njit
from scipy.optimize import linear_sum_assignment
from service_cost import service_fields

@njit(cache=True)
def bfs(adj,entries):
    # Exact unit-time distances with the same obstacle and diagonal rules as the simulator.
    queue=np.empty(len(adj),np.int32)
    a=np.full((len(entries),entries.shape[1],len(adj)),10000,np.int16)
    for k in range(len(entries)):
        for j in range(entries.shape[1]):
            r=entries[k,j]
            start=0
            count=1
            queue[0]=r
            a[k,j,r]=0
            while start<count:
                u=queue[start]
                start+=1
                for v in adj[u,1:]:
                    if v>=0 and a[k,j,v]==10000:
                        a[k,j,v]=a[k,j,u]+1
                        queue[count]=v
                        count+=1
    return a

@njit(cache=True)
def change(x,adj,disk,entry,roads,origin,target,transfer,values,after,alpha,beta,aligned):
    # Hold, all legal moves and the next reachable neighbourhood, on one common distance field.
    h=len(disk)
    fields=np.empty((len(x),len(adj)),np.int16)
    for i,p in enumerate(x):
        take=origin[i]>=0
        g=origin[i] if take else target[i]
        e=target[i] if take else transfer[i]
        if e<0 or g<0 or (take and not alpha) or (not take and not beta):continue
        # One delivery-leg endpoint for each possible point of first contact.
        for m,q in enumerate(adj[p]):
            if q<0:continue
            for u in adj[q]:
                if u<0:continue
                best=30000
                for j,y in enumerate(entry[g]):
                    best=min(best,int(roads[g,j,u])+int(disk[e,y]))
                fields[i,u]=best
        for m,q in enumerate(adj[p]):
            if q<0:continue
            # Replace the short pickup tie-break with end-to-end progress, preserving
            # current-leg completion, continuation, pressure and gate impulses.
            correction=fields[i,p]-fields[i,q]-(disk[g,p]-disk[g,q])
            if take:
                prior=.47*(disk[e,p]-disk[e,q]) if disk[g,p]<=2 else 0.
                values[i,m]+=alpha*(correction-prior)
            else:
                values[i,m]+=beta*1.16*correction
            if aligned and disk[g,q]>0:
                after[i,m]=h+i
    return fields

def transfers(pos,disk,goal,origin,sites,legs,view,independent):
    nxt=np.full(len(pos),-1,np.int32)
    queue=view.pending
    if not queue:return nxt
    active=np.flatnonzero((goal>=0)&(origin<0)&(disk[goal,pos]<=6))
    if not len(active):return nxt
    p=np.array([sites[o.point] for o in queue])
    d=np.array([sites[o.drop] for o in queue])
    # The first stage is compulsory. Earlier estimated releases receive priority when the
    # queue is small. Only currently uncommitted orders can supply a continuation.
    active=active[np.argsort(disk[goal[active],pos[active]],kind='stable')[:len(p)]]
    value=1.32*legs[goal[active,None],p]+legs[p,d]
    if independent:a,b=np.arange(len(active)),value.argmin(1)
    else:a,b=linear_sum_assignment(value)
    nxt[active[a]]=p[b]
    return nxt

MODES={
  'Chain':(1.,0.,False,False),'Align':(1.,0.,True,False),'HalfChain':(.5,0.,False,False),
  'Both':(1.,1.,True,False),'Exit':(0.,1.,True,False),'Split':(1.,1.,True,True),
  'Link':(1.,.45,False,False),'Exact':(1.,1.,False,False),'Far':(.75,.45,False,False)}
@contextmanager
def context(r):
    original=engine.run
    def run(tape,name,motion,*args,**kwargs):
        if motion not in MODES:
            with patch.object(engine,'run',original),lanes.context(tape):
                return engine.run(tape,name,motion,*args,**kwargs)
        alpha,beta,aligned,split=MODES[motion]
        state={}
        prior_plan=engine.trial.plan
        choose=engine.CHOOSE
        improve=engine.option_improve
        def plan(net,start,view,*a,**k):
            state.update(net=net,view=view)
            return prior_plan(net,start,view,*a,**k)
        def prepare(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick):
            if 'roads' not in state:
                net=state['net']
                sites=state['view'].waves.sites
                entry=service_fields(net.mask.shape,net.key,sites)[1]
                roads=bfs(adj,entry)
                assert np.array_equal(roads.min(1),dist)
                state.update(roads=roads,entry=entry,sites={p:i for i,p in enumerate(sites)},legs=dist[:,entry].min(2).T)
            via=transfers(pos,dist,target,pickup,state['sites'],state['legs'],state['view'],split) if beta else np.full(len(pos),-1,np.int32)
            state.update(origin=pickup,target=target,via=via)
            return choose(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick)
        def adjust(act,pos,adj,codes,width,dist,flags,prob,immediate,after,*extra):
            v=immediate.copy()
            g=after.copy()
            fields=change(pos,adj,dist,state['entry'],state['roads'],state['origin'],state['target'],state['via'],v,g,alpha,beta,aligned)
            return improve(act,pos,adj,codes,width,np.concatenate((dist,fields)) if aligned else dist,flags,prob,v,g,*extra)
        with patch.object(engine,'run',original),patch.object(engine,'CHOOSE',prepare),patch.object(engine,'option_improve',adjust),patch.object(engine.trial,'plan',plan),lanes.context(tape):
            return engine.run(tape,name,'Gate',*args,**kwargs)
    with patch.object(engine,'run',run):yield
