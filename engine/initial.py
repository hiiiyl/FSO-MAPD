"""First release only: price conflicting nominal trips under correlated progress."""
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

import frontier
from model import SCALE


@lru_cache(maxsize=256)
def _clock(masses, depth):
    """Discounted joint occupation of two progress indices before each action.

    This is a free-progress proxy. It uses the four public probabilities, not
    the realized flags. The common and sector components are already in masses.
    """
    hh, ha, ah, aa = np.asarray(masses, float) / SCALE
    state = np.zeros((depth+1, depth+1))
    state[0,0] = 1.
    weight = np.zeros((depth, depth))
    for t in range(depth):
        weight += state[:-1,:-1] / (1.+.10*t)
        current = state[:-1,:-1]
        nxt = hh*state
        nxt[:-1,1:] += ha*current
        nxt[1:,:-1] += ah*current
        nxt[1:,1:] += aa*current
        state = nxt
    return weight


def _handoff(waves, walk, drops, eta, clock, remaining):
    """Expected nearest approach in a fresh batch, using the public pickup law.

    Each row estimates access from a delivery site. Compare the last wave at
    the predicted finish and one subsequent wave plus the wait. Availability
    is a proxy: no later job is bound to a first-wave vehicle.
    """
    n = len(walk)
    phase = len(waves.hubs)
    probs = np.full((phase,n),1./n)
    if waves.pattern == 'rotating':
        probs *= .25
        for r,hub in enumerate(waves.hubs):
            probs[r,list(hub)] += .75/len(hub)
    # Sum of tail probabilities of a minimum of B independent integer draws.
    reachable = walk[:,:,None] <= np.arange(int(walk.max()))
    cost = np.empty((phase,n))
    for r in range(phase):
        cdf = (reachable * probs[r,None,:,None]).sum(1)
        cost[r] = np.sum(np.maximum(0.,1.-cdf)**waves.batch,axis=1)
    finish = eta*clock
    k = np.floor(finish/waves.period).astype(int)
    current = cost[k%phase,drops]
    following = cost[(k+1)%phase,drops]+((k+1)*waves.period-finish)/clock
    # Wave zero is exhausted by the first assignment.
    near = np.where(k==0,following,np.minimum(current,following))
    return near*np.clip((remaining-finish)/(2*waves.period),0.,1.)


@njit(cache=True)
def _length(paths,p,d,adj,dist):
    size = np.full(paths.shape[:2],paths.shape[2],np.int32)
    for i in range(len(paths)):
        for j in range(len(p)):
            goal = p[j]
            for t in range(paths.shape[2]):
                u,m = paths[i,j,t]
                if dist[goal,adj[u,m]]==0:
                    if goal==d[j]:
                        size[i,j]=t+1
                        break
                    goal=d[j]
    return size


@njit(cache=True)
def _interaction(a,j,b,k,bundle):
    paths,size,codes,width,tight,kernel,index,cache = bundle
    if j<0 or k<0:
        return 0.
    if cache[a,j,b,k]>=0:
        return cache[a,j,b,k]
    joint = kernel[index[a,b]]
    total = 0.
    for u in range(size[a,j]):
        x,m = paths[a,j,u]
        for v in range(size[b,k]):
            y,t = paths[b,k,v]
            dx = x%width-y%width
            if abs(dx)>2:
                continue
            dy = x//width-y//width
            if abs(dy)>2:
                continue
            code = codes[dx+2,dy+2,m,t]
            if code:
                loss = 1. if code>=16 or code&8 else .5
                total += joint[u,v]*loss*(1.+min(2.,tight[x]+tight[y]))
    cache[a,j,b,k] = total
    cache[b,k,a,j] = total
    return total


@njit(cache=True)
def _descent(seeds, unary, paths, size, codes, width, tight, kernel, index):
    """Two initial permutations, best improving swaps in the same objective."""
    n,m = unary.shape
    memo = np.full((n,m,n,m),-1.)
    best = np.inf
    result = seeds[0].copy()
    bundle = (paths,size,codes,width,tight,kernel,index,memo)
    for trial in seeds:
        chosen = trial.copy()
        value = 0.
        for a,j in enumerate(chosen):
            if j>=0:
                value += unary[a,j]
                for b in range(a):
                    value += _interaction(a,j,b,chosen[b],bundle)
        for _ in range(n):
            gain = 1.e-7
            left,right = -1,-1
            for a in range(n):
                j = chosen[a]
                for b in range(a):
                    k = chosen[b]
                    if j==k:
                        continue
                    delta = 0.
                    if j>=0:
                        delta += unary[a,j]-unary[b,j]
                    if k>=0:
                        delta += unary[b,k]-unary[a,k]
                    delta += _interaction(a,j,b,k,bundle)-_interaction(a,k,b,j,bundle)
                    for c,l in enumerate(chosen):
                        if c==a or c==b or l<0:
                            continue
                        delta += _interaction(a,j,c,l,bundle)+_interaction(b,k,c,l,bundle)
                        delta -= _interaction(a,k,c,l,bundle)+_interaction(b,j,c,l,bundle)
                    if delta>gain:
                        gain,left,right = delta,a,b
            if left<0:
                break
            value -= gain
            chosen[left],chosen[right] = chosen[right],chosen[left]
        if value < best-1.e-7:
            result = chosen.copy()
            best = value
    return result


class NFirst(frontier.Fleet):
    """Keep all original choices after tick zero and preserve the full order set."""
    def match(self,cost,p,d,keys):
        n,m = len(self.available),len(keys)
        if self.clock!=0 or m>n or n<2 or self.owner.assignments:
            return super().match(cost,p,d,keys)
        captured = {}
        original = frontier.prefixes
        def record(starts,goals,drops,dist,route,adj,depth,paired=False):
            if not paired:
                captured['args'] = starts,goals,drops,dist,route,adj
            return original(starts,goals,drops,dist,route,adj,depth,paired)
        # Preserve Fleet's admission price update and its incumbent assignment.
        with patch.object(frontier,'prefixes',record):
            a,j = super().match(cost,p,d,keys)
        starts,_,_,dist,route,adj = captured['args']
        env = self.owner.inputs
        net,waves,law = env.net,env.waves,env.case.truth
        args = net.mask.shape,net.key,self.sites
        _,codes,_,_,_ = frontier.district_fields(*args)
        _,entry,_ = frontier.service_fields(*args)
        tight,_ = frontier._static(*args)
        depth = min(env.d.steps,3*waves.period)
        paths = original(*captured['args'],depth)
        size = _length(paths,p,d,adj,dist)
        ids = self.available
        speed = np.array([1.-law.threshold(i)/100. for i in ids])[:,None]
        # Arrival from a launch cell, then the loaded leg via the same entrance.
        acc = entry[p]
        from reference import _goal_distance_map
        free = np.array([_goal_distance_map(net.mask.shape,net.key,
                        (int(x%net.mask.shape[1]),int(x//net.mask.shape[1])),0.)
                         for x in starts]).reshape(n,-1)
        approach = np.maximum(1.,free[:,acc])
        leg = dist[d[:,None],acc]
        eta = (approach+leg).min(2)/speed
        work = (1.2*approach+.72*leg+.28*route[d[:,None],acc]).min(2)/speed
        next_access = _handoff(waves,self.walk,d,eta,1.+env.d.delay+env.d.loss,env.d.steps)
        unary = (speed/speed.mean())**.75*(work+.52*next_access/speed)
        idx = np.zeros((n,n),np.int32)
        masses = {}
        for x,i in enumerate(ids):
            for y,b in enumerate(ids):
                if x!=y:
                    key = law.masses(i,b)
                    idx[x,y] = masses.setdefault(key,len(masses))
        kernel = np.stack([_clock(key,depth) for key in masses])
        seeds = np.full((2,n),-1,np.int32)
        seeds[0,a] = j
        a2,j2 = linear_sum_assignment(unary)
        seeds[1,a2] = j2
        chosen = _descent(seeds,unary,paths,size,codes,net.mask.shape[1],tight,kernel,idx)
        owners = np.flatnonzero(chosen>=0)
        assert np.array_equal(np.sort(chosen[owners]),np.arange(m))
        return owners,chosen[owners]
