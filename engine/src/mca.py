"""Single-commitment MCA dispatch after Chen et al. (RA-L 2021)."""
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from district import ServiceDemand
from recourse import district_fields


@lru_cache(maxsize=8)
def fields(shape, key, sites):
    adj, geometry, disks, _, _ = district_fields(shape, key, sites)
    source, move = np.nonzero(adj[:, 1:] >= 0)
    target = adj[source, move + 1]
    graph = csr_matrix((np.ones(len(source)), (source, target)), shape=(len(adj), len(adj)))
    access = np.minimum(30000, shortest_path(graph, directed=False, unweighted=True)).astype(np.int32)
    # A new order needs separate pickup and delivery intervals even on overlapping disks.
    ideal = np.empty((len(sites), len(sites)), dtype=np.int32)
    for pickup in range(len(sites)):
        ideal[pickup] = np.maximum(1, disks[:, disks[pickup] == 0].min(axis=1))
    return adj, geometry, disks, access, ideal


@njit(cache=True)
def shortest_service(adj, disks, ideal, frozen, start, pickup, drop):
    """Shortest complete service path given higher-priority reservations.

    After the final timed reservation, earlier arrival dominates later arrival at
    the same cell and service stage. No window or arbitrary search cutoff is needed.
    A pickup of -1 means this vehicle already carries its committed parcel.
    """
    until = len(frozen)
    cells = len(adj)
    initial_stage = int(pickup < 0)
    initial_node = initial_stage*cells + start
    best = np.full((until+1)*3*cells, 2**30, np.int32)
    parents = np.full(len(best), -1, np.int32)
    best[initial_node] = 0
    queue = [(0, 0, initial_node)]
    while queue:
        _, time, node = heappop(queue)
        if time != best[node]:
            continue
        cell = node % cells
        stage = node // cells % 3
        if stage == 2:
            path = np.empty(time+1, np.int32)
            for t in range(time, -1, -1):
                path[t] = node % cells
                node = parents[node]
            return path
        for move, neighbor in enumerate(adj[cell]):
            if neighbor < 0 or (time < until and frozen[time, cell, move]):
                continue
            next_stage = stage
            if stage == 0 and disks[pickup, neighbor] == 0:
                next_stage = 1
            elif stage == 1 and disks[drop, neighbor] == 0:
                next_stage = 2
            t = time+1
            child = (min(t, until)*3 + next_stage)*cells + neighbor
            if t >= best[child]:
                continue
            remaining = 0
            if next_stage == 0:
                remaining = max(1, int(disks[pickup, neighbor])) + ideal[pickup, drop]
            elif next_stage == 1:
                remaining = max(1, int(disks[drop, neighbor]))
            best[child] = t
            parents[child] = node
            heappush(queue, (t+remaining, t, child))
    return np.empty(0, np.int32)


@njit(cache=True)
def reserve(frozen, path, adj, geometry, width):
    """Mark nominal conflicting transitions through delivery, then release the route."""
    if len(path)-1 > len(frozen):
        extended = np.zeros((len(path)-1, len(adj), adj.shape[1]), np.bool_)
        extended[:len(frozen)] = frozen
        frozen = extended
    height = len(adj)//width
    for t in range(len(path)-1):
        base = path[t]
        action = np.flatnonzero(adj[base] == path[t+1])[0]
        x, y = base%width, base//width
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if not (0 <= x+dx < width and 0 <= y+dy < height):
                    continue
                cell = (y+dy)*width + x+dx
                for m in range(adj.shape[1]):
                    if adj[cell,m] >= 0 and geometry[dx+2,dy+2,m,action] & 24:
                        frozen[t,cell,m] = True
    return frozen


class Allocator:
    def __init__(self, demand):
        self.owner = demand
        sites = tuple(demand.inputs.waves.sites)
        net = demand.inputs.net
        self.width = net.mask.shape[1]
        self.index = {point: i for i,point in enumerate(sites)}
        self.adj, self.geometry, self.disks, self.access, self.ideal = fields(net.mask.shape, net.key, sites)
        # Static lower bound for a complete approach and loaded leg on the physical graph.
        self.lower = np.empty((len(sites), len(sites), len(self.adj)), np.int32)
        for i in range(len(sites)):
            entries = np.flatnonzero(self.disks[i] == 0)
            self.lower[i] = (np.maximum(1, self.access[entries])[None,:,:]
                             + np.maximum(1, self.disks[:,entries])[:,:,None]).min(axis=1)

    def allocate(self, buildings, positions, idle, pending):
        if not idle or not pending:
            return []
        starts = [y*self.width+x for x,y in positions]
        paths = np.zeros((0, len(self.adj), self.adj.shape[1]), np.bool_)
        for vehicle, key in sorted(self.owner.assignments.items()):
            job = self.owner.descriptions[key]
            pickup = self.index[job.point] if job.drop is not None else -1
            drop = self.index[job.drop if job.drop is not None else job.point]
            path = shortest_service(self.adj, self.disks, self.ideal, paths, starts[vehicle], pickup, drop)
            if len(path):
                paths = reserve(paths, path, self.adj, self.geometry, self.width)
        # Identical endpoints have the same service duration. Only the newest release
        # can minimize total travel delay for those endpoints (then lowest order ID).
        jobs = {}
        for k in pending:
            order = self.owner.descriptions[k]
            pair = self.index[order.point], self.index[order.drop]
            jobs.setdefault(pair, []).append((-order.release,k))
        for group in jobs.values():
            group.sort(reverse=True)
        available = set(idle)
        result = []
        while available and jobs:
            candidates = []
            for (pickup,drop), group in jobs.items():
                neg_release, key = group[-1]
                release = -neg_release
                for agent in available:
                    travel = int(self.lower[pickup,drop,starts[agent]])
                    # The common tick is constant across this decision.
                    lower = travel - release - int(self.ideal[pickup,drop])
                    candidates.append((lower,travel,travel,release,agent,key,pickup,drop))
            winner = None
            for bound in sorted(candidates):
                if winner is not None and bound[:6] >= winner[:6]:
                    break
                _, _, static, release, agent, key, pickup, drop = bound
                path = shortest_service(self.adj,self.disks,self.ideal,paths,starts[agent],pickup,drop)
                if len(path) == 0:
                    continue
                time = len(path)-1
                price = time-release-int(self.ideal[pickup, drop])
                rank = (price,time,static,release,agent,key,pickup,drop)
                if winner is None or rank < winner:
                    winner, winning_path = rank, path
            if winner is None:
                break
            _, _, _, _, agent, key, pickup, drop = winner
            available.remove(agent)
            group = jobs[pickup, drop]
            group.pop()
            if not group:
                del jobs[pickup,drop]
            result.append((agent,key))
            paths = reserve(paths,winning_path,self.adj,self.geometry,self.width)
        return result


class Demand(ServiceDemand):
    def __init__(self, tape):
        super().__init__(tape)
        self.allocator = Allocator(self)
