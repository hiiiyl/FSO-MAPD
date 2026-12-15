"""Exhaustive checks of the first-wave scores. No mission or solver is run."""
import ast
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace

import confirm_run  # set the source and frozen-reference paths
import numpy as np
import initial
from dispatch_rollout import graph_arrays
from model import LAWS, Law, SCALE
from reference import TRACKING_MOVES


def masses(law, a, b):
    """Integrate shared rank vs two independent ranks, one integer pair at a time."""
    common = law.shared + (law.sector if a%2 == b%2 else 0)
    x,y = law.hold[a%len(law.hold)],law.hold[b%len(law.hold)]
    out = [0]*4
    for i,j in product(range(100), repeat=2):
        out[2*(i>=x)+(j>=y)] += 100-common
        out[2*(i>=x)+(i>=y)] += common
    assert sum(out) == SCALE
    return tuple(out)


def histories(p, depth):
    """Enumerate every ordered history prior to each decision without a recurrence."""
    raw = Counter()
    count = 0
    for t in range(depth):
        discount = F(10,10+t)
        for path in product(range(4), repeat=t):
            count += 1
            ix = sum(step//2 for step in path),sum(step%2 for step in path)
            raw[ix] += F(prod(p[step] for step in path), SCALE**t)*discount
    assert sum(raw.values()) == sum(F(10,10+i) for i in range(depth))
    return raw,count


def close(a,b,c,d):
    """Rational closest approach along two synchronous line segments."""
    start = (a[0]-c[0],a[1]-c[1])
    vel = tuple(b[k]-d[k]-start[k] for k in (0,1))
    norm = sum(v*v for v in vel)
    t = min(1,max(0,F(-sum(x*y for x,y in zip(start,vel)),norm))) if norm else 0
    return sum((x+t*y)**2 for x,y in zip(start,vel)) < F(9,16)


def fixtures():
    w = 12
    zero = np.zeros((w,w),bool)
    _,codes = graph_arrays(zero.shape,zero.tobytes())
    ids = {tuple(v):i for i,v in enumerate(TRACKING_MOVES)}
    tight = np.array([0.,.5,1.5,3.5]*(w*w//4))
    def line(x,y,a,b,n):
        return [(x+a*t,y+b*t) for t in range(n+1)]
    east = line(1,4,1,0,6)
    for left,right in [
        (east,line(7,4,-1,0,6)),   # opposed motion
        (east,line(2,4,1,0,6)),    # following
        (east,line(3,1,0,1,4)),    # shorter prefix
        (east,line(1,8,1,0,6)),    # no interaction
        (line(2,2,1,1,4),line(5,2,-1,1,4)),
        (east,[(5,5),(5,4),(5,4),(5,5)]),
    ]:
        size = np.array([[len(left)-1],[len(right)-1]],np.int32)
        paths = np.full((2,1,6,2),-1,np.int32)
        pos = lambda q:q[1]*w+q[0]
        for i,pts in enumerate((left,right)):
            for t,(x,y) in enumerate(zip(pts,pts[1:])):
                paths[i,0,t] = pos(x),ids[(y[0]-x[0],y[1]-x[1])]
        penalty = {}
        for u,(x,y) in enumerate(zip(left,left[1:])):
            for v,(z,h) in enumerate(zip(right,right[1:])):
                nominal = close(x,y,z,h)
                any_close = any(close(x,q,z,r) for q,r in product((x,y),(z,h)))
                loss = 1 if nominal else F(1,2) if any_close else 0
                penalty[u,v] = loss*(1+min(2,F(tight[pos(x)])+F(tight[pos(z)])))
        yield (paths,size,codes,w,tight),penalty


def clocks_and_interactions():
    data = list(fixtures())
    trajectories = entries = pairs = 0
    err = np.zeros(2)
    evaluate = getattr(initial._interaction,'py_func',initial._interaction)
    for law in (*LAWS, Law('coupled',(10,10,30),100,0)):
        for a,b in ((0,1),(0,2),(2,0)):
            p = masses(law,a,b)
            assert law.masses(a,b) == p
            for depth in (1,3,6):
                raw,n = histories(p,depth)
                trajectories += n
                reference = np.array([[float(raw[u,v]) for v in range(depth)] for u in range(depth)])
                kernel = initial._clock(p,depth)
                entries += kernel.size
                err[0] = max(err[0],np.max(np.abs(reference-kernel)))
                if depth!=6:
                    continue
                kernels = np.stack((kernel,initial._clock(law.masses(b,a),depth)))
                index = np.array([[0,0],[1,0]],np.int32)
                for base,penalty in data:
                    expected = float(sum(loss*raw[key] for key,loss in penalty.items()))
                    for i in (0,1):
                        bundle = (*base,kernels,index,np.full((2,1,2,1),-1.))
                        score = evaluate(i,0,1-i,0,bundle)
                        assert evaluate(1-i,0,i,0,bundle)==score
                        assert evaluate(i,-1,1-i,0,bundle)==0
                        err[1] = max(err[1],abs(expected-score))
                        pairs += 1
    print('ordered histories',trajectories,'clock entries',entries,'pair scores',pairs)
    return err


def handoffs():
    # A free-space integer distance table on five disjoint service disks.
    sites = ((0,0),(10,0),(0,10),(10,10),(5,5))
    walk = np.array([[max(0,max(abs(x-u),abs(y-v))-2) if x==u or y==v
                      else max(abs(x-u),abs(y-v))-1 for x,y in sites] for u,v in sites])
    hubs = ((0,1,2,3),(1,2,3,4),(2,3,4,0),(3,4,0,1))
    frames = [0,2,5,7,10,12,15,17,20,23,25,32]
    err = 0.
    count = entries = 0
    for pattern,batch in product(('rotating','distributed'),(1,2,3)):
        waves = SimpleNamespace(pattern=pattern,batch=batch,period=5,hubs=hubs)
        expect = {}
        for phase,hub in enumerate(hubs):
            probabilities = [F(1,5) if pattern=='distributed' else F(1,20)+F(3*(a in hub),16)
                             for a in range(5)]
            assert sum(probabilities)==1
            for arrival in product(range(5),repeat=batch):
                count += 1
                weight = prod(probabilities[x] for x in arrival)
                for d in range(5):
                    ix = phase,d
                    expect[ix] = expect.get(ix,0)+weight*int(min(walk[d,k] for k in arrival))
        for rate in (1,2):
            eta = np.repeat(np.array(frames,float)[:,None]/rate,5,axis=1)
            actual = initial._handoff(waves,walk,np.arange(5),eta,rate,23)
            for r,f in enumerate(frames):
                for d in range(5):
                    phase = f//5
                    value = expect[(phase+1)%4,d] + F(5*(phase+1)-f,rate)
                    if phase:
                        value = min(value,expect[phase%4,d])
                    value *= max(0,min(1,F(23-f,10)))
                    err = max(err,abs(actual[r,d]-float(value)))
                    entries += 1
    print('ordered pickup batches',count,'handoff entries',entries)
    return err


def main():
    # A direct-access sanity check on initial.py, not a proof about its imports.
    tree = ast.parse(Path(initial.__file__).read_text(encoding='utf-8'))
    fields = {node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)}
    assert not fields.intersection({'arrivals','flags','link','seed','draw','job'})
    errors = [*clocks_and_interactions(),handoffs()]
    for k,v in zip(('clock','interaction','handoff'),errors):
        print(k,'max absolute error',float(v))
        assert v < 1.e-12


if __name__=='__main__':
    main()
