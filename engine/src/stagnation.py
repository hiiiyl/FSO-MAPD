"""Time-to-clear estimates for observed occupied approaches on an eight-connected graph."""
from heapq import heappush, heappop
import numpy as np
from numba import njit


class Observations:
    """Histories belong to one episode. A new sticky stop starts a fresh progress clock."""
    def __init__(self, n):
        self.keys = [None]*n
        self.best = np.full(n, np.inf)
        self.last_progress = np.zeros(n, dtype=np.int32)
        self.history = [[] for _ in range(n)]
        self.tick = -1

    def update(self, tick, keys, pos, goals, dist):
        if tick <= self.tick:
            return
        for i,(p,g,key) in enumerate(zip(pos,goals,keys)):
            current = dist[g,p] if g >= 0 else 0
            if self.keys[i] != key:
                self.keys[i] = key
                self.best[i] = np.inf
                self.history[i] = []
            if current < self.best[i]:
                self.best[i] = current
                self.last_progress[i] = tick
            self.history[i].append((tick,int(p)))
            self.history[i] = [(t,q) for t,q in self.history[i] if tick-t <= 8]
        self.tick = tick

    def visits(self, size):
        traffic = np.zeros((len(self.keys),size))
        for i,path in enumerate(self.history):
            for t,p in path:
                traffic[i,p] += (9+t-self.tick)/9.
        return traffic


@njit(cache=True)
def disk_times(adj, dist, dwell):
    """Reverse least-time search. Crossing a queued vertex incurs its estimated clearance time."""
    times=np.full(dist.shape,1.e5)
    for g in range(len(dist)):
        queue=[(0.,0)]
        queue.pop()
        for p in range(len(adj)):
            if dist[g,p]==0:
                times[g,p]=0.
                heappush(queue,(0.,p))
        while queue:
            value,p=heappop(queue)
            if value!=times[g,p]:
                continue
            cost=value+1.+dwell[p]
            for q in adj[p,1:]:
                if q>=0 and cost<times[g,q]:
                    times[g,q]=cost
                    heappush(queue,(cost,np.int64(q)))
    return times


@njit(cache=True)
def vacancy_costs(adj,pos,goals,dist,speeds,visits,age):
    dwell=np.zeros(len(adj))
    for i,p in enumerate(pos):
        # A stationary occupied door can persist for several decisions. Prices are
        # a service-time heuristic only; no term enters the probability ledger.
        dwell[p]=(.55+.38*min(6.,visits[i,p]))/speeds[i]
    route=disk_times(adj,dist,dwell)
    load=np.zeros(len(adj))
    for i,p in enumerate(pos):
        g=goals[i]
        if g<0 or dist[g,p]==0:
            continue
        # Forecast the next two cells each active vehicle would request if one
        # neighbor cleared its approach. A waiting vehicle may ask another to yield.
        for h in range(2):
            best=1.e10
            dest=p
            for q in adj[p,1:]:
                if q>=0:
                    advance=route[g,q]+.24*dwell[q]
                    if advance<best:
                        best,dest=advance,q
            if dest==p or route[g,dest]>=route[g,p]:
                break
            load[dest]+=(1.+.08*min(8,age[i]))/(1.+h)
            p=dest
            if dist[g,p]==0:
                break
    # A second Bellman solve prices expected demand from competing routes.
    return disk_times(adj,dist,dwell+.40*load),load


@njit(cache=True)
def pair_improve(initial, pos, adj, codes, width, cost, tick):
    """Jointly reconsider two interacting prefixes against every unchanged vehicle."""
    n=len(pos)
    act=initial.copy()
    valid=np.ones((n,9),np.bool_)
    for k in range(n):
        for m,q in enumerate(adj[pos[k]]):
            if q<0:
                valid[k,m]=False
                continue
            for l,r in enumerate(pos):
                if l==k:
                    continue
                dx,dy=pos[k]%width-r%width,pos[k]//width-r//width
                if abs(dx)<=2 and abs(dy)<=2 and codes[dx+2,dy+2,m,0]:
                    valid[k,m]=False
                    break
    for ii in range(n):
        i=(tick+ii)%n
        for j in range(n):
            if j==i:
                continue
            dx,dy=pos[i]%width-pos[j]%width,pos[i]//width-pos[j]//width
            if abs(dx)>2 or abs(dy)>2:
                continue
            allowed=np.ones((2,9),np.bool_)
            for side in range(2):
                k=i if side==0 else j
                for m in range(9):
                    if not valid[k,m]:
                        allowed[side,m]=False
                        continue
                    for l,r in enumerate(pos):
                        if l==i or l==j:
                            continue
                        ex,ey=pos[k]%width-r%width,pos[k]//width-r//width
                        if abs(ex)<=2 and abs(ey)<=2 and codes[ex+2,ey+2,m,act[l]]:
                            allowed[side,m]=False
                            break
            best=cost[i,act[i]]+cost[j,act[j]]
            for a in range(9):
                if not allowed[0,a]:
                    continue
                for b in range(9):
                    if allowed[1,b] and not codes[dx+2,dy+2,a,b]:
                        score=cost[i,a]+cost[j,b]
                        if score < best-1.e-8:
                            best=score
                            act[i],act[j]=a,b
    return act


@njit(cache=True)
def move_costs(pos,pickup,target,dist,route,pressure,visits,age,adj):
    cost=np.zeros((len(pos),9))
    for i,p in enumerate(pos):
        g=pickup[i] if pickup[i]>=0 else target[i]
        for m,q in enumerate(adj[p]):
            if q<0:
                cost[i,m]=1.e8
                continue
            c=.055*(m!=0)+.25*pressure[q]
            if g>=0:
                c+=.70*route[g,q]+.30*dist[g,q]
                if pickup[i]>=0 and dist[g,p]<=2:
                    c+=.45*dist[target[i],q]
                if dist[g,q]==0:
                    c-=.8
                c+=.22*min(3.,max(0.,(age[i]-2)/3.))*visits[i,q]
            cost[i,m]=c
    return cost
