"""Independent finite enumeration of the public-wave admission threshold law."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import ceil, lcm, prod
from types import SimpleNamespace
from pathlib import Path
import os
import sys

import confirm_run
import numpy as np
from frontier import threshold_law


def distance(a,b):
    return max(abs(a[0]-b[0]),abs(a[1]-b[1]))


def disk(p):
    return [(p[0]+dx,p[1]+dy) for dx,dy in ((0,0),(0,1),(0,-1),(1,0),(-1,0))]


def length(a,b):
    return min(distance(x,y) for x,y in product(disk(a),disk(b)))


def fixture(pattern,batch):
    sites=((2,2),(10,2),(2,13),(10,13),(6,3))
    destinations=tuple(tuple(b for b in sites if distance(a,b)>=6) for a in sites)
    hubs=((0,1,2,3),(0,4,2,1),(4,3,2,1),(3,0,1,4))
    waves=SimpleNamespace(sites=sites, destinations=destinations, hubs=hubs,
                          pattern=pattern, batch=batch, period=5)
    walk=np.array([[length(a,b) for b in sites] for a in sites],float)
    return waves,walk


def outcome_weights(waves,phase):
    # Enumerate each pickup and eligible drop directly using exact fractions.
    probabilities=Counter()
    hub=waves.hubs[phase%len(waves.hubs)]
    for i,(origin,choices) in enumerate(zip(waves.sites,waves.destinations)):
        origin_prob=Fraction(1,len(waves.sites))
        if waves.pattern=='rotating':
            origin_prob=origin_prob/4+Fraction(3*hub.count(i),4*len(hub))
        for target in choices:
            probabilities[length(origin,target)]+=origin_prob/len(choices)
    assert sum(probabilities.values())==1
    denom=lcm(*(p.denominator for p in probabilities.values()))
    return tuple((x,int(p*denom)) for x,p in sorted(probabilities.items()))


def exhaustive(waves,phase,ahead,bins,histories):
    # Nondiscretized rational weights. No convolution, sampling, or CDF
    # approximation. Keep each ordered sequence, including repeated lengths.
    symbols=[outcome_weights(waves,phase+k) for k in range(1,ahead+1)
             for _ in range(waves.batch)]
    denominator=prod(sum(p for _,p in s) for s in symbols)
    dist=[[0]*bins for _ in histories]
    counts=[[0]*(len(symbols)+1) for _ in range(bins)]
    cases=total=0
    for path in product(*symbols):
        values,weights=zip(*path)
        weight=prod(weights)
        total+=weight
        cases+=1
        for q in range(bins):
            counts[q][sum(x<=q for x in values)]+=weight
        for i,past in enumerate(histories):
            combined=sorted(past+values)
            rank=ceil(Fraction(3*len(combined),4))
            dist[i][combined[rank-1]]+=weight
    assert total==denominator
    pmf=np.array(counts,float)/denominator
    tails=pmf[:,::-1].cumsum(1)[:,::-1]
    expected=pmf@np.arange(len(symbols),-1,-1)
    return cases,tails,expected,np.array(dist,float)/denominator


def from_tails(tails,past):
    bins,columns=tails.shape
    new_n=columns-1
    rank=(3*(len(past)+new_n)+3)//4
    cdf=[]
    for q in range(bins):
        needed=rank-sum(x<=q for x in past)
        cdf.append(1. if needed<=0 else 0. if needed>new_n else tails[q,needed])
    return np.diff(np.r_[0.,cdf])


def main():
    histories=[(),(6,),(9,),(6,8),(6,6,9),(9,9,9,9),(6,6,8,8,9),(6,6,6,6,8,8,8,9)]
    errors=np.zeros(3)
    outputs=np.zeros(3,int)
    sequences=settings=0
    for pattern in ('distributed','rotating'):
        for batch,depth in [(1,4),(2,4),(3,2)]:
            waves,walk=fixture(pattern,batch)
            law=threshold_law(waves,walk,Counter(),depth)
            assert len(law)==depth
            bins=int(walk.max())+1
            for phase in range(len(waves.hubs)):
                for ahead,(all_tails,all_expected) in enumerate(law,1):
                    count,tails,expected,mass=exhaustive(waves,phase,ahead,bins,histories)
                    sequences+=count
                    settings+=1
                    test=np.array([from_tails(all_tails[phase],past) for past in histories])
                    np.testing.assert_allclose(test.sum(1),1.,atol=1e-12,rtol=0)
                    for i,(actual,reference) in enumerate(((all_tails[phase],tails),
                                                           (all_expected[phase],expected),(test,mass))):
                        np.testing.assert_allclose(actual,reference,atol=1e-12,rtol=0)
                        errors[i]=max(errors[i],np.max(np.abs(reference-actual)))
                        outputs[i]+=actual.size
    print('settings',settings,'ordered sequences',sequences)
    print('histories',len(histories),'threshold distributions',len(histories)*settings)
    for key,n,err in zip(['count survival','expected above','threshold mass'],outputs,errors):
        print(key,'entries',n,'maximum absolute error',float(err))


if __name__=='__main__':
    main()
