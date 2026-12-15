"""Offline sample-path upper bound on the count of complete physical deliveries."""
from collections import defaultdict
import heapq

import numpy as np


def deadline_count(groups):
    """Maximum cardinality for nested cumulative capacities, with positive integer work."""
    chosen = []
    used = 0
    previous = 0
    for capacity, weights in groups:
        if capacity < previous or any(w <= 0 for w in weights):
            raise ValueError("capacities must increase and all work must be positive")
        previous = capacity
        for work in weights:
            heapq.heappush(chosen, -work)
            used += work
            if used > capacity:
                used += heapq.heappop(chosen)
    return len(chosen)


def service_ceiling(tape):
    n, horizon = tape.d.n, tape.d.steps
    flags = np.asarray(tape.flags, dtype=np.int64)
    if flags.shape != (horizon, n) or not np.isin(flags, (0, 1)).all():
        raise ValueError("invalid execution tape")
    suffix = np.zeros((horizon+1, n), dtype=np.int64)
    suffix[:-1] = np.cumsum(flags[::-1], axis=0)[::-1]
    lengths = {}
    available = defaultdict(list)
    for r, batch in enumerate(tape.arrivals):
        for pickup, drop, _ in batch:
            key = (pickup, drop)
            if key not in lengths:
                field = tape.net.distances_to(drop)
                x, y = pickup
                region = [(x,y), (x-1,y), (x+1,y), (x,y-1), (x,y+1)]
                distance = min(field[b,a] for a,b in region if
                               0<=b<field.shape[0] and 0<=a<field.shape[1] and not tape.net.mask[b,a])
                if not np.isfinite(distance) or distance < 1:
                    raise ValueError("study requires disjoint, connected service disks")
                lengths[key] = int(distance)
            moves = lengths[key]
            if moves <= int(suffix[r+1].max()):
                available[r].append(moves)
    bounds = {}
    for a,b in ((1,0),(0,1),(1,1),(2,1),(1,2)):
        groups = [(a*n*(horizon-r) + b*int(suffix[r].sum()),
                   [a*(1+m)+b*m for m in available[r]]) for r in sorted(available,reverse=True)]
        bounds[f"{a},{b}"] = deadline_count(groups)
    return dict(upper=min(bounds.values()), individual=sum(map(len,available.values())), projections=bounds)
