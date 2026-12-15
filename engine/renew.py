"""One-coordinate scenario search over joint movement and next opportunity."""
import numpy as np
from numba import njit
from recovery import recover
from assignment import conflict

@njit(cache=True)
def values(pos,adj,dist,goals,pickup,target,speeds,age,visits,route,remaining):
    # First move's service progress, current-leg completion, and continuation.
    n=len(pos)
    immediate=np.zeros((n,9))
    after=np.full((n,9),-1,np.int32)
    cont=np.zeros((n,9))
    for i,p in enumerate(pos):
        g=goals[i]
        if g<0: continue
        load=pickup[i]<0
        w=1.+.16*load
        for m,q in enumerate(adj[p]):
            if q<0: continue
            d=dist[g,q]
            now=dist[g,p]-d
            v=w*(now+.12*(route[g,p]-route[g,q]-now))
            if not load and dist[g,p]<=2:
                v+=.47*(dist[target[i],p]-dist[target[i],q])
            if d==0:
                v+=w*(.4 if not load else .85)
                if not load:
                    after[i,m]=target[i]
                    cont[i,m]=1.16*speeds[i]
                else:
                    # A completed commitment can start a fresh task at the next decision.
                    v+=.8*speeds[i]
                if remaining<=3 and load: v+=1.8
            else:
                after[i,m]=g
                cont[i,m]=w*speeds[i]
            immediate[i,m]=v
    return immediate,after,cont

@njit(cache=True)
def objective(a,pos,adj,codes,width,dist,flags,prob,immediate,after,cont,pen,mode,discount):
    n=len(pos)
    val=0.
    for i in range(n): val-=pen[i,a[i]]
    for s in range(len(prob)):
        g=np.empty(n,np.int32); w=np.empty(n); p=pos.copy()
        v=0.
        for i in range(n):
            m=a[i] if flags[i,s,0] else 0
            p[i]=adj[pos[i],m]
            g[i]=after[i,m]
            w[i]=cont[i,m]
            v+=immediate[i,m]
        if mode:
            joint,ind=recover(p,adj,codes,width,dist,g,w)
            v+=discount*(joint if mode==1 else ind)
        val+=prob[s]*v
    return val

@njit(cache=True)
def improve(a,pos,adj,codes,width,dist,flags,prob,immediate,after,cont,pen,mode,discount,order):
    best=objective(a,pos,adj,codes,width,dist,flags,prob,immediate,after,cont,pen,mode,discount)
    start=best
    cnt=1
    for i in order:
        p=pos[i]
        take=a[i]
        for m,q in enumerate(adj[p]):
            if q<0 or m==take: continue
            feasible=True
            for j,r in enumerate(pos):
                if i==j: continue
                x,y=p%width-r%width,p//width-r//width
                if abs(x)<=2 and abs(y)<=2 and codes[x+2,y+2,m,a[j]]:
                    feasible=False
                    break
            if not feasible: continue
            a[i]=m
            v=objective(a,pos,adj,codes,width,dist,flags,prob,immediate,after,cont,pen,mode,discount)
            cnt+=1
            if v>best+1e-8:
                take=m
                best=v
        a[i]=take
    return a,start,best,cnt

def choose(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,
           target,visits,route,tick):
    if remaining<=1:return before,[0]*5
    immediate,after,cont=values(pos,adj,dist,goals,pickup,target,speeds,age,visits,route,remaining)
    pen=np.zeros_like(immediate)
    pen[:,0]=.43*(goals>=0)
    pen+=.09*np.minimum(3.,visits[np.arange(len(pos))[:,None],adj[pos]])*(goals>=0)[:,None]
    mode={'rjoint':1,'rind':2,'rfirst':0,'rsafe':1,'rnom':1,'rni':2,'rnf':0}.get(arm)
    assert mode is not None
    if arm in ('rnom','rni','rnf'):
        flags=np.ones((len(pos),1,1),np.bool_)
        prob=np.ones(1)
    order=np.argsort(-age*len(pos)+(np.arange(len(pos))+tick)%len(pos))
    a,v,best,cnt=improve(np.array(before,np.int32),pos,adj,codes,width,dist,flags,prob,immediate,after,cont,pen,mode,.90,order)
    chosen=tuple(a)
    if chosen not in scores:scores[chosen]=credit(chosen,0).sum()
    loss=scores[before]-scores[chosen]
    if arm=='rsafe' and loss>.35: chosen=before
    return chosen,[cnt,int(loss>.35),int((a!=before).sum()),loss,best-v]

