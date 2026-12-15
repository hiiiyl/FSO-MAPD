"""Quota-preserving dispatch with directed congestion on shortest service paths."""
from functools import lru_cache
import numpy as np
from numba import njit
from policy import ServiceAllocator
from service_cost import service_fields, select_orders
from quotas import quota_matching
from prefixes_cost import prefixes, exchange, committed_cost
from recourse import district_fields


@lru_cache(12)
def _static(shape, key, sites):
    adj, codes, dist, _, _ = district_fields(shape, key, sites)
    degree = np.sum(adj[:, 1:] >= 0, axis=1)
    tight = np.maximum(0., 4./np.maximum(1., degree) - .5)
    return tight, np.argsort(dist, axis=1).astype(np.int32)


@njit(cache=True)
def _forecast(adj, width, dist, tight, rank, busy):
    # The active fleet's decaying edge demand has a direction and a magnitude.
    count = np.zeros(len(adj))
    fx = np.zeros(len(adj))
    fy = np.zeros(len(adj))
    for k in range(len(busy)):
        for t in range(busy.shape[2]):
            p, m = busy[k, 0, t]
            q = adj[p, m]
            mass = 1. / (1. + .4*t)
            if p == q and t > 0:
                continue
            count[p] += mass
            fx[p] += mass * (q % width - p % width)
            fy[p] += mass * (q // width - p // width)
    edge = np.zeros(adj.shape)
    for p in range(len(adj)):
        for m in range(1, 9):
            q = adj[p, m]
            if q < 0:
                continue
            dx, dy = q % width - p % width, q // width - p // width
            drift = (dx*fx[q]+dy*fy[q])/(dx*dx+dy*dy)
            # A following move needs space. Opposing demand can require retreat.
            load = .48*count[q] + .9*max(0., -drift) - .12*max(0., drift)
            edge[p, m] = 1. + .21*(tight[p]+tight[q]) + (1.+tight[q])*load
    # Dynamic programming on each destination's free-distance descent graph.
    route = np.full(dist.shape, 1.e6)
    for g in range(len(dist)):
        for p in rank[g]:
            if dist[g, p] == 0:
                route[g, p] = 0.
            elif dist[g, p] < 10000:
                for m in range(1, 9):
                    q = adj[p, m]
                    if q >= 0 and dist[g, q] < dist[g, p]:
                        route[g, p] = min(route[g, p], edge[p, m]+route[g, q])
    return route


class Traffic(ServiceAllocator):
    """Keep inherited full dispatch, eligibility calculation and admission ledger."""
    def match(self, cost, p, d, keys):
        net = self.owner.inputs.net
        width = net.mask.shape[1]
        args = net.mask.shape, net.key, self.sites
        adj, codes, dist, _, _ = district_fields(*args)
        tight, rank = _static(*args)
        _, entry, _ = service_fields(*args)
        pos = (self.positions[:, 1]*width+self.positions[:, 0]).astype(np.int32)
        starts = pos[self.available]
        depth = min(self.owner.inputs.d.steps-self.clock, self.owner.inputs.waves.period)
        busy_ids = list(self.owner.assignments)
        active = [self.owner.descriptions[self.owner.assignments[i]] for i in busy_ids]
        goals = np.array([self.index[j.point] for j in active], np.int32)
        drops = np.array([self.index[j.drop] if j.drop is not None else -1 for j in active], np.int32)
        busy = prefixes(pos[busy_ids], goals, drops, dist, dist, adj, depth, paired=True)
        route = _forecast(adj, width, dist, tight, rank, busy)
        speed = np.array([1-self.owner.inputs.case.truth.threshold(i)/100 for i in self.available])
        # All pickup-disk entries compete. Couple an entry's loaded cost with
        # how much farther it is from the idle vehicle than its closest entry.
        approach = route[p[:, None], starts].T
        access = entry[p]
        loaded = (.65*route[d[:, None], access]+.35*dist[d[:, None], access])
        dx = np.abs(starts[:, None, None] % width - access[None, :, :] % width)
        dy = np.abs(starts[:, None, None] // width - access[None, :, :] // width)
        extra = np.maximum(0., np.maximum(dx, dy)-dist[p[:, None], starts].T[:, :, None])
        leg = (loaded[None, :, :]+extra).min(axis=2)
        service = (.46*cost + (1.35*leg+1.7*np.maximum(1., approach))/speed[:, None])
        paths = prefixes(starts, p, d, dist, route, adj, depth)
        if busy_ids:
            service += .85*committed_cost(paths, busy, codes, width)
        initial = select_orders(service, p, d, self.overlap)
        long = np.array([key in self.eligible for key in keys])
        a, j = quota_matching(service, long, self.required, initial)
        if len(a) > 1:
            j = exchange(a, j, service, paths, codes, width)
        assert len(a) == min(len(starts), len(keys)) and long[j].sum() >= self.required
        return a, j
