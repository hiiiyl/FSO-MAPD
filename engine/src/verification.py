"""Offline independent continuous motion, rank-mass and chronological account audit."""
import argparse
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

@lru_cache(maxsize=10000)
def geometry(dx,dy,ax,ay,bx,by):
    vel=(ax-bx,ay-by)
    speed=vel[0]**2+vel[1]**2
    clock=max(0,min(1,Fraction(-(dx*vel[0]+dy*vel[1]),speed))) if speed else 0
    square=(dx+clock*vel[0])**2+(dy+clock*vel[1])**2
    return square==0, square<Fraction(9,16)


@lru_cache(maxsize=512)
def masses(a,b,shared):
    # Enumerate common and independent ranks, using integer frequency weights.
    out=[0]*4
    for x in range(100):
        out[2*(x>=a)+(x>=b)]+=shared*100
        for y in range(100):
            out[2*(x>=a)+(y>=b)]+=100-shared
    assert sum(out)==1_000_000
    return tuple(out)


def trace(row,tape):
    pos=tape.starts
    law=tape.case.truth
    remaining=row["design"]["budget"]
    checked=positive=contacts=0
    pairs=list(combinations(range(len(pos)),2))
    if tape.digest!=row["tape"]:
        raise ValueError("different physical tape")
    for t,frame in enumerate(row["trace"]):
        if t!=frame["t"] or pos!=tuple(map(tuple,frame["starts"])):
            raise ValueError("chronology or starting cells changed")
        ends=tuple(tuple(q) if q is not None else p for q,p in zip(frame["cmd"],pos))
        if len(ends)!=len(pos) or any(q!=p and q not in tape.net.successors(p) for p,q in zip(pos,ends)):
            raise ValueError("invalid committed motion")
        flags=tape.flags[t]
        truth={}
        hit=[]
        for i,j in pairs:
            checked+=1
            a,b=pos[i],pos[j]
            dx,dy=a[0]-b[0],a[1]-b[1]
            if max(abs(dx),abs(dy))>2:
                continue
            u=ends[i][0]-a[0],ends[i][1]-a[1]
            v=ends[j][0]-b[0],ends[j][1]-b[1]
            geom=[geometry(dx,dy,fi*u[0],fi*u[1],fj*v[0],fj*v[1]) for fi,fj in product((0,1),repeat=2)]
            if geom[3][0]:
                raise ValueError("nominal hard collision")
            mass=masses(law.threshold(i),law.threshold(j),law.shared+law.sector*(i%2==j%2))
            debit=sum(k for k,(_,touch) in zip(mass,geom) if touch)
            if debit:
                truth[i,j]=debit
                positive+=1
            if geom[2*flags[i]+flags[j]][1]:
                hit.append([i,j])
        bill={(i,j):v for i,j,v in frame["debits"]}
        if bill!=truth or len(frame["debits"])!=len(bill):
            raise ValueError("independent event debit disagreement")
        remaining-=sum(truth.values())
        if remaining!=frame["balance"] or remaining<0:
            raise ValueError("ledger balance incorrect")
        if row["method"]!="fixed" and remaining<row["design"]["budget"]*2//5:
            raise ValueError("reserve was violated")
        pos=tuple(q if f else p for p,q,f in zip(pos,ends,flags))
        if pos!=tuple(map(tuple,frame["ends"])) or hit!=list(map(list,frame["conflicts"])) or (hit and t+1!=len(row["trace"])):
            raise ValueError("execution or absorption mismatch")
        contacts+=bool(hit)
    if checked!=row["audited_pairs"] or remaining!=row["remaining"] or contacts!=row["collision"]:
        raise ValueError("episode summary disagreement")
    return checked,positive,contacts
