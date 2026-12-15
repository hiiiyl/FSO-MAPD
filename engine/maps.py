import numpy as np,random
from itertools import combinations
from reference import Network
def layouts(seed):
    rng=random.Random(70500000+seed)
    masks={}
    # Allocate two blocked cells per column to the top/bottom exterior.
    # Each interior column remains a connected corridor of height eight.
    free=np.ones((12,18),bool)
    for x in range(1,17):
        start=rng.choice((1,2,2,2,3))
        free[start:start+8,x]=False
    masks['open']=free
    # Four full length-eight rack segments, with a random vertical offset.
    closed=np.ones_like(free)
    closed[1:11,1:17]=False
    cols=rng.choice([a for a in combinations(range(2,16),4) if min(np.diff(a))>=2])
    for x in cols:
        start=rng.choice((1,2,2,3))
        closed[start:start+8,x]=True
    masks['aisles']=closed
    common=tuple((int(x),int(y)) for y,x in np.argwhere(~(free|closed)))
    assert len(common)>=96
    return masks,common


