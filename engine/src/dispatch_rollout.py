"""Finite fleet return on causal, rematching scenario branches (Numba acceleration)."""
from functools import lru_cache
import random

import numpy as np
from numba import njit

from forecast import cheb
from geometry import interaction
from model import SCALE
from reference import TRACKING_MOVES, _goal_distance_map


@lru_cache(maxsize=6)
def graph_arrays(shape,raw):
    mask=np.frombuffer(raw,dtype=bool).reshape(shape)
    h,w=shape
    yy,xx=np.indices(shape)
    neighbors=np.full((h*w,9),-1,dtype=np.int32)
    for m,(dx,dy) in enumerate(TRACKING_MOVES):
        y,x=yy+dy,xx+dx
        ok=(y>=0)&(y<h)&(x>=0)&(x<w)&~mask
        a,b=yy[ok],xx[ok]
        c,d=y[ok],x[ok]
        clear=~mask[c,d]
        if dx and dy:
            clear &= ~mask[c,b]&~mask[a,d]
        neighbors[a[clear]*w+b[clear],m]=c[clear]*w+d[clear]
    codes=np.zeros((5,5,9,9),dtype=np.int16)
    for dx in range(-2,3):
        for dy in range(-2,3):
            for m,a in enumerate(TRACKING_MOVES):
                for o,b in enumerate(TRACKING_MOVES):
                    hard,maskbits=interaction((dx,dy),(dx+a[0],dy+a[1]),(0,0),b)
                    codes[dx+2,dy+2,m,o]=maskbits+16*hard
    return neighbors,codes


@njit(cache=True)
def match(cost,n,m):
    # Exact rectangular minimum-cost assignment for the future public dispatcher.
    if not n or not m:
        return np.full(n,-1,np.int32)
    transposed=n>m
    a=cost.T if transposed else cost
    nr,nc=(m,n) if transposed else (n,m)
    u=np.zeros(nr+1)
    v=np.zeros(nc+1)
    owner=np.zeros(nc+1,np.int32)
    prev=np.zeros(nc+1,np.int32)
    for i in range(1,nr+1):
        owner[0]=i
        j=0
        slack=np.full(nc+1,1.e12)
        seen=np.zeros(nc+1,np.bool_)
        while True:
            seen[j]=True
            k=owner[j]
            delta=1.e12
            pick=0
            for h in range(1,nc+1):
                if not seen[h]:
                    value=a[k-1,h-1]-u[k]-v[h]
                    if value<slack[h]:
                        slack[h]=value
                        prev[h]=j
                    if slack[h]<delta:
                        delta=slack[h]
                        pick=h
            for h in range(nc+1):
                if seen[h]:
                    u[owner[h]]+=delta
                    v[h]-=delta
                else:
                    slack[h]-=delta
            j=pick
            if owner[j]==0:
                break
        while j:
            k=prev[j]
            owner[j]=owner[k]
            j=k
    out=np.full(n,-1,np.int32)
    for j in range(1,nc+1):
        if owner[j]:
            if transposed:
                out[j-1]=owner[j]-1
            else:
                out[owner[j]-1]=j-1
    return out
