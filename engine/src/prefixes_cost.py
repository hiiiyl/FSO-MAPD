"""Approximate service-time loss from simultaneous collection and delivery reservations."""
import numpy as np
from numba import njit


@njit(cache=True)
def prefixes(vehicles,pickups,drops,dist,route,adj,depth,paired=False):
    count=1 if paired else len(pickups)
    paths=np.empty((len(vehicles),count,depth,2),np.int32)
    for i,start in enumerate(vehicles):
        for j in range(count):
            p=start
            job=i if paired else j
            g=pickups[job]
            delivery=drops[job]
            for t in range(depth):
                best=1.e20
                action=0
                if g>=0:
                    for m,q in enumerate(adj[p]):
                        if q<0:
                            continue
                        # Move onto the service disk from an accessible side.
                        # Staying in it is permitted during a pickup handoff.
                        value=route[g,q]+.075*dist[g,q]+.012*(m!=0)
                        if delivery>=0 and dist[g,p]<=2:
                            value+=.45*dist[delivery,q]
                        if value<best:
                            best=value
                            action=m
                paths[i,j,t,0]=p
                paths[i,j,t,1]=action
                p=adj[p,action]
                if g>=0 and dist[g,p]==0:
                    g,delivery=delivery,-1
    return paths


@njit(cache=True)
def conflict(a,b,codes,width):
    # Count forecast lost slots. This is a dispatch cost, never a risk debit.
    total=0.
    for t in range(a.shape[0]):
        p,m=a[t]
        q,k=b[t]
        dx=p%width-q%width
        dy=p//width-q//width
        if abs(dx)<=2 and abs(dy)<=2:
            flags=codes[dx+2,dy+2,m,k]
            if flags:
                total+=(1. if flags>=16 or flags&8 else .5)*(1-t/(2*a.shape[0]))
    return total


@njit(cache=True)
def committed_cost(paths,active,codes,width):
    out=np.zeros(paths.shape[:2])
    for i in range(len(paths)):
        for j in range(paths.shape[1]):
            for k in range(len(active)):
                out[i,j]+=conflict(paths[i,j],active[k,0],codes,width)
    return out


@njit(cache=True)
def exchange(agents,orders,cost,paths,codes,width):
    """Pair exchanges preserve selected orders, long-service quota and all active loads."""
    chosen=orders.copy()
    for sweep in range(2):
        improved=False
        for i,a in enumerate(agents):
            for k in range(i):
                b=agents[k]
                u,v=chosen[i],chosen[k]
                new=cost[a,v]+cost[b,u]-cost[a,u]-cost[b,v]
                new+=conflict(paths[a,v],paths[b,u],codes,width)-conflict(paths[a,u],paths[b,v],codes,width)
                for l,w in enumerate(agents):
                    if l!=i and l!=k:
                        other=paths[w,chosen[l]]
                        new+=conflict(paths[a,v],other,codes,width)+conflict(paths[b,u],other,codes,width)
                        new-=conflict(paths[a,u],other,codes,width)+conflict(paths[b,v],other,codes,width)
                if new < -1.e-7:
                    chosen[i],chosen[k]=v,u
                    improved=True
        if not improved:
            break
    return chosen
