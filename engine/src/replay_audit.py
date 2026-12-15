from functools import lru_cache
from itertools import product
@lru_cache(maxsize=1024)
def enumerated_masses(pi, pj, common):
    # Enumerate the discrete ranks, independently of model.Law.masses.
    weights = [0,0,0,0]
    for u in range(100):
        weights[2*int(u>=pi)+int(u>=pj)] += 100*common
        for v in range(100):
            weights[2*int(u>=pi)+int(v>=pj)] += 100-common
    assert sum(weights) == 1_000_000
    return weights


@lru_cache(maxsize=16384)
def contact(dx,dy,ax,ay,bx,by):
    # A quadratic is negative at an endpoint or at an interior stationary point.
    vx,vy = ax-bx,ay-by
    speed, cross = vx*vx+vy*vy, dx*vx+dy*vy
    before = 16*(dx*dx+dy*dy)-9
    after = 16*((dx+vx)**2+(dy+vy)**2)-9
    return before<0 or after<0 or (0 < -cross < speed and before*speed < 16*cross*cross)
