from trc.io import *
from collections import defaultdict, Counter
from itertools import product,combinations,permutations
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import NormalDist
BASE=ROOT/'mechanism_review'
OUT=ROOT/'trc_runs'
MAPS=['M0','M1','M2','M3']
LOADS=['1.00','1.20']
STAR=3.6977777777777776*.125
SEED=20261222
def mean(xs):
    return float(np.mean(xs)) if len(xs) else None
def prop(a,b):
    return float(a/b) if b else None
