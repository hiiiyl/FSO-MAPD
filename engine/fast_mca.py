"""Drop-in MCA acceleration. Import after full/src is on sys.path, then install()."""
from functools import lru_cache
from heapq import heappop, heappush
from threading import local

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

import mca
from dispatch_rollout import graph_arrays


@lru_cache(maxsize=2)
def _access(shape, key):
    # Identical graph and SciPy options to mca.fields. This table does not
    # depend on the locations of pickup / delivery sites.
    adj, _ = graph_arrays(shape, key)
    source, move = np.nonzero(adj[:, 1:] >= 0)
    target = adj[source, move + 1]
    graph = csr_matrix((np.ones(len(source)), (source, target)), shape=(len(adj), len(adj)))
    access = np.minimum(30000, shortest_path(graph, directed=False, unweighted=True)).astype(np.int32)
    access.flags.writeable = False
    return access


@lru_cache(maxsize=8)
def _site_fields(shape, key, sites):
    adj, geometry, disks, _, _ = mca.district_fields(shape, key, sites)
    ideal = np.empty((len(sites), len(sites)), dtype=np.int32)
    for pickup in range(len(sites)):
        ideal[pickup] = np.maximum(1, disks[:, disks[pickup] == 0].min(axis=1))
    return adj, geometry, disks, ideal


def fields(shape, key, sites):
    adj, geometry, disks, ideal = _site_fields(shape, key, sites)
    return adj, geometry, disks, _access(shape, key), ideal


@njit(cache=False)
def _search(adj, disks, ideal, frozen, start, pickup, drop, best, parents, stamp, generation):
    # Maintain the original state indices and lexicographic (f, time, node)
    # priority. Only initialization changes: unstamped best values are 2**30.
    until = len(frozen)
    cells = len(adj)
    initial_stage = int(pickup < 0)
    initial_node = initial_stage*cells + start
    stamp[initial_node] = generation
    parents[initial_node] = -1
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
            previous = best[child] if stamp[child] == generation else 2**30
            if t >= previous:
                continue
            remaining = 0
            if next_stage == 0:
                remaining = max(1, int(disks[pickup, neighbor])) + ideal[pickup, drop]
            elif next_stage == 1:
                remaining = max(1, int(disks[drop, neighbor]))
            stamp[child] = generation
            best[child] = t
            parents[child] = node
            heappush(queue, (t+remaining, t, child))
    return np.empty(0, np.int32)


_space = local()


def shortest_service(adj, disks, ideal, frozen, start, pickup, drop):
    size = (len(frozen)+1)*3*len(adj)
    state = _space
    if getattr(state, "size", 0) < size:
        size = max(size, getattr(state, "size", 0)*5//4)
        state.best = np.empty(size, np.int32)
        state.parents = np.empty(size, np.int32)
        state.stamp = np.zeros(size, np.uint32)
        state.size = size
        state.generation = 0
    if state.generation == 2**32-1:
        state.stamp.fill(0)
        state.generation = 0
    state.generation += 1
    return _search(adj, disks, ideal, frozen, start, pickup, drop,
                   state.best, state.parents, state.stamp, state.generation)


def install():
    """Replace only MCA module lookups. Existing Allocator.allocate uses them at call time."""
    if mca.fields is not fields:
        mca.fields.cache_clear()
        mca.fields = fields
    mca.shortest_service = shortest_service


if __name__ == "__main__":
    # Single-process equivalence check. Use the source Python routine so that
    # this test also works without compiled caches from previous experiments.
    original_fields = mca.fields
    original = getattr(mca.shortest_service, "py_func", mca.shortest_service)
    grids = [np.zeros((8,10),bool), np.zeros((8,10),bool)]
    grids[-1][:,5] = True
    rng = np.random.default_rng(67123)
    checked = failures = 0
    for grid in grids:
        pool = np.flatnonzero(~grid.ravel())
        for j in range(2):
            chosen = rng.choice(pool, 9, replace=False)
            sites = tuple((int(q%10),int(q//10)) for q in chosen)
            args = grid.shape,grid.tobytes(),sites
            a,b = original_fields(*args),fields(*args)
            assert all(x.dtype==y.dtype and np.array_equal(x,y) for x,y in zip(a,b))
            adj,_,disks,_,ideal = a
            for k in range(48):
                horizon = (0, 1, 8, 3, 12, 0)[k%6]
                frozen = rng.random((horizon,len(adj),9)) < .24
                start = int(rng.choice(pool))
                pickup = -1 if k%3==0 else k%len(sites)
                drop = pickup if k%3 and k%5==0 else int(rng.integers(len(sites)))
                if k==20:
                    _space.generation = 2**32-1
                args = adj,disks,ideal,frozen,start,pickup,drop
                path = original(*args)
                new_path = shortest_service(*args)
                assert path.dtype==new_path.dtype and np.array_equal(path,new_path)
                checked += 1
                failures += int(len(path)==0)
    install()
    install()
    assert mca.shortest_service is shortest_service and mca.fields is fields
    print(f"{checked} identical paths ({failures} unreachable), 4 identical field tuples")
