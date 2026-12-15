"""Exact sparse updates for stagnation.vacancy_costs on the unit-step graph."""
import numpy as np
from numba import njit


@njit(cache=True)
def disk_times(adj, dist, dwell):
    """Reprice unit distances after nonnegative charges on entering occupied cells.

    As in recourse.district_fields, dist is the unweighted shortest distance to
    a service disk, clipped to 10000. Edges are symmetric and all finite unit
    distances on the benchmark are below that sentinel. Obstacles and islands
    keep stagnation.disk_times' unreachable label of 100000.
    """
    n = len(adj)
    times = np.empty(dist.shape, np.float64)
    changed = np.flatnonzero(dwell > 0.)
    queue = np.empty(n + 1, np.int32)
    queued = np.zeros(n, np.bool_)
    for g in range(len(dist)):
        row = times[g]
        for p in range(n):
            row[p] = dist[g, p] if dist[g, p] < 10000 else 1.e5
        head = tail = 0
        # Only predecessors with an initially tight, newly charged outgoing
        # edge can lose a shortest path before any other label has changed.
        for q in changed:
            needed = row[q] + 1.
            for k in range(1, 9):
                p = adj[q, k]
                if p >= 0 and row[p] == needed and not queued[p]:
                    queue[tail] = p
                    tail += 1
                    queued[p] = True
        while head != tail:
            p = queue[head]
            head += 1
            if head == len(queue):
                head = 0
            queued[p] = False
            old = row[p]
            best = 1.e5
            for k in range(1, 9):
                q = adj[p, k]
                if q >= 0:
                    # Keep exactly the addition order of the original Dijkstra.
                    candidate = (row[q] + 1.) + dwell[q]
                    if candidate < best:
                        best = candidate
                        if best <= old:
                            break
            if best <= old:
                continue
            row[p] = best
            # A predecessor strictly below this edge's former cost still has
            # a cheaper alternative. If that alternative increases it will
            # enqueue the predecessor itself. Goals (zero) are never enqueued.
            former = (old + 1.) + dwell[p]
            for k in range(1, 9):
                q = adj[p, k]
                if q >= 0 and row[q] >= former and row[q] < 1.e5 and not queued[q]:
                    queue[tail] = q
                    tail += 1
                    if tail == len(queue):
                        tail = 0
                    queued[q] = True
    return times


@njit(cache=True)
def vacancy_costs(adj, pos, goals, dist, speeds, visits, age):
    """Same two solves and same load calculation as src/stagnation.py."""
    dwell = np.zeros(len(adj))
    for i, p in enumerate(pos):
        dwell[p] = (.55 + .38 * min(6., visits[i, p])) / speeds[i]
    route = disk_times(adj, dist, dwell)
    load = np.zeros(len(adj))
    for i, p in enumerate(pos):
        g = goals[i]
        if g < 0 or dist[g, p] == 0:
            continue
        for h in range(2):
            best = 1.e10
            dest = p
            for q in adj[p, 1:]:
                if q >= 0:
                    advance = route[g, q] + .24 * dwell[q]
                    if advance < best:
                        best, dest = advance, q
            if dest == p or route[g, dest] >= route[g, p]:
                break
            load[dest] += (1. + .08 * min(8, age[i])) / (1. + h)
            p = dest
            if dist[g, p] == 0:
                break
    return disk_times(adj, dist, dwell + .40 * load), load


def install():
    """Patch only the movement planner's imported reference, once per worker."""
    import trial
    trial.vacancy_costs = vacancy_costs
