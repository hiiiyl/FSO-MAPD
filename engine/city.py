"""Complete maps for manoeuvres. Sampling affects deployment and orders only."""
from workload import map_mask
from scipy.ndimage import label
import numpy as np
from functools import lru_cache
from unittest.mock import patch
from contextlib import nullcontext

@lru_cache(4)
def candidates(mid):
    m=map_mask(mid)
    assert m.shape==(60,60)
    regions,_=label(~m)
    major=1+np.argmax(np.bincount(regions.ravel())[1:])
    cells=tuple((int(x),int(y)) for y,x in np.argwhere(regions==major))
    return cells,tuple(sorted(cells,key=lambda p:(p[0]-36)**2+(p[1]-42)**2))
