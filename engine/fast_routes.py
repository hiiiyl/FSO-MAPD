"""Exact unit-bucket label setting for local.route_cost, single threaded."""
import numpy as np
from numba import njit
import local

_reference = local.route_cost


@njit(cache=True)
def route_cost(adj, dist, entry, width, starts, tight, busy, history, relief, scale):
    # Same edge formula, accumulation order, dtype and sentinel as local.py.
    n = len(adj)
    count = np.zeros(n)
    fx = np.zeros(n)
    fy = np.zeros(n)
    for k in range(len(busy)):
        for t in range(busy.shape[2]):
            p, m = busy[k, 0, t]
            q = adj[p, m]
            if p == q and t > 0:
                continue
            mass = 1./(1.+.4*t)
            count[p] += mass
            fx[p] += mass*(q % width-p % width)
            fy[p] += mass*(q // width-p // width)

    # Store only traversable edges, in their original order.
    first = np.empty(n+1, np.int32)
    neighbors = np.empty(8*n, np.int32)
    costs = np.empty((2, 8*n))
    maximum = 1.
    edge = 0
    for p in range(n):
        first[p] = edge
        for m in range(1, 9):
            q = adj[p, m]
            if q < 0:
                continue
            neighbors[edge] = q
            for b in range(2):
                u, v = (p, q) if b == 0 else (q, p)
                dx, dy = v % width-u % width, v // width-u // width
                drift = (dx*fx[v]+dy*fy[v])/(dx*dx+dy*dy)
                load = .48*count[v]+.90*max(0., -drift)-.12*max(0., drift)
                w = 1.+.21*(tight[u]+tight[v])+scale*(1.+tight[v])*(load+relief*history[v])
                if not (1. <= w <= 65535.):
                    # No changed cost or approximation for unusual configurations.
                    return _reference(adj, dist, entry, width, starts, tight, busy,
                                      history, relief, scale)
                maximum = max(maximum, w)
                costs[b, edge] = w
            edge += 1
    first[n] = edge
    # A node of label in [t,t+1) cannot be improved by another label in
    # that bucket: every edge costs >= 1. FIFO/LIFO order is immaterial.
    # Only the queue index uses integers. All labels and additions are float64.
    size = 4
    while size <= maximum + 2.:
        size *= 2
    mask = size-1
    heads = np.empty(size, np.int32)
    # At most one insertion per source and one per relaxed directed edge.
    nodes = np.empty(n+edge, np.int32)
    links = np.empty(n+edge, np.int32)
    out = np.full((len(starts)+len(entry), n), 1.e7)
    for k in range(len(out)):
        b = int(k >= len(starts))
        labels = out[k]
        heads.fill(-1)
        used = 0
        for r in range(1 if b == 0 else entry.shape[1]):
            p = starts[k] if b == 0 else entry[k-len(starts), r]
            if labels[p] == 0.:
                continue
            labels[p] = 0.
            nodes[used] = p
            links[used] = heads[0]
            heads[0] = used
            used += 1
        tick = 0
        pending = used
        while pending:
            slot = tick & mask
            link = heads[slot]
            heads[slot] = -1
            while link >= 0:
                p = nodes[link]
                link = links[link]
                pending -= 1
                val = labels[p]
                if int(val) != tick:
                    continue  # stale after a decrease to an earlier bucket
                for e in range(first[p], first[p+1]):
                    q = neighbors[e]
                    candidate = val + costs[b, e]
                    previous = labels[q]
                    if candidate < previous:
                        labels[q] = candidate
                        when = int(candidate)
                        if when == int(previous):
                            continue  # existing ticket will see the new label
                        key = when & mask
                        nodes[used] = q
                        links[used] = heads[key]
                        heads[key] = used
                        used += 1
                        pending += 1
            tick += 1
    return out[:len(starts)], out[len(starts):]


def install():
    """Replace the dispatcher's route evaluator in this process."""
    local.route_cost = route_cost
