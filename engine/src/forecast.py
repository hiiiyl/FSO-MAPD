"""Causal public-queue approximation and finite joint trajectory sequences."""
from dataclasses import dataclass
from itertools import product
import math
import random

import numpy as np
from scipy.optimize import linear_sum_assignment

from workload import Stop


def cheb(a,b):
    return max(abs(a[0]-b[0]),abs(a[1]-b[1]))


def joint_samples(law,n,D,S,rng,exact=False):
    if exact:
        if n*D>12:
            raise ValueError("exact flag enumeration limited to twelve binary coordinates")
        one=list(product((0,1),repeat=n))
        mass={u:law.mass(u) for u in one}
        branches=list(product(one,repeat=D))
        flags=np.asarray(branches,dtype=bool)
        weights=np.asarray([math.prod(mass[x] for x in b) for b in branches])
        return flags.transpose(2,0,1),weights
    flags=np.asarray([[law.draw(n,rng) for _ in range(D)] for _ in range(S)],dtype=bool)
    return flags.transpose(2,0,1),np.full(S,1/S)
