"""Finite-horizon delivery recourse with shared wave forecasts and exact prefix accounting."""
from functools import lru_cache
from time import perf_counter

import numpy as np
from numba import njit

from district import stream
from dispatch_rollout import graph_arrays
from forecast import joint_samples
from model import SCALE
from reference import _goal_distance_map
from survival import Decision, exact_price


@lru_cache(maxsize=12)
def district_fields(shape, key, sites):
    adj, codes = graph_arrays(shape, key)
    width = shape[1]
    distances = []
    for radius in (1., 0.):
        fields = [_goal_distance_map(shape, key, p, radius) for p in sites]
        distances.append(np.minimum(10000, np.asarray(fields)).reshape(len(sites), -1).astype(np.int16))
    cells = np.array([y * width + x for x, y in sites], np.int32)
    return adj, codes, *distances, cells


def scenarios(starts, view, law, depth, samples):
    """Only task notices, the public wave law, clock and current fleet are arguments."""
    sites = view.waves.sites
    index = {p: i for i, p in enumerate(sites)}
    order = [job for job in view.current if job] + list(view.pending)
    by_key = {job.key: j for j, job in enumerate(order)}
    agents = np.array([by_key[j.key] if j else -1 for j in view.current], np.int32)
    rng = stream(view.tick + sum((i+1)*(x+179*y) for i, (x, y) in enumerate(starts)),
                 "r16-forecast")
    flags, weights = joint_samples(law, len(starts), depth, samples, rng)
    schedule = [t for t in range(view.tick+1, view.tick+depth+1)
                if t < view.tick+view.remaining and t % view.waves.period == 0
                for _ in range(view.waves.batch)]
    count = len(order) + len(schedule)
    targets = np.zeros((samples, count), np.int32)
    drops = np.full_like(targets, -1)
    release = np.zeros(count, np.int32)
    priority = np.zeros_like(targets)
    for k, job in enumerate(order):
        targets[:, k] = index[job.point]
        drops[:, k] = index[job.drop] if job.drop is not None else -1
        release[k] = job.release
        priority[:, k] = job.priority
    for k, t in enumerate(schedule, len(order)):
        release[k] = t
        for s in range(samples):
            p, q, pr = view.waves.job(t // view.waves.period, rng)
            targets[s, k], drops[s, k], priority[s, k] = index[p], index[q], pr
    state = np.ones(count, np.int32)
    state[agents[agents >= 0]] = 2
    return (agents, state, targets, drops, release, priority, np.ascontiguousarray(flags), weights)


@njit(cache=True)
def congestion_fields(adj, dist, pos, jobs, goals):
    # Local Bellman updates estimate route cost around occupied approaches.
    occupied = np.zeros(adj.shape[0])
    pressure = np.zeros_like(occupied)
    for i, p in enumerate(pos):
        occupied[p] = 1.
        j = jobs[i]
        if j < 0:
            continue
        g = goals[j]
        better = [q for q in adj[p] if q >= 0 and dist[g, q] < dist[g, p]]
        for q in better:
            pressure[q] += 1. / len(better)
    base = dist.astype(np.float64)
    cost = base.copy()
    for _ in range(4):
        prev = cost.copy()
        for g in range(len(cost)):
            for p in range(adj.shape[0]):
                if base[g, p] == 0 or adj[p, 0] < 0:
                    continue
                best = 1.e5
                for q in adj[p, 1:]:
                    if q >= 0:
                        best = min(best, prev[g, q]+1.+1.35*occupied[q]+.42*pressure[q])
                cost[g, p] = best
    return cost, pressure


@njit(cache=True)
def moves(pos, jobs, goals, drops, priorities, adj, codes, width, dist, center, route,
          pressure, masses, cap, tick, mode):
    """Prioritized joint repair; all unresolved vehicles retain their hover reservation."""
    n = len(pos)
    result = np.zeros(n, np.int32)
    order = np.empty(n)
    for i, j in enumerate(jobs):
        rotation = (i+tick) % n
        tie = rotation if mode % 2 == 0 else n-rotation
        order[i] = tie/n + (0. if j < 0 else 3. + .06*priorities[j])
        if mode >= 2 and j >= 0 and drops[j] < 0:
            order[i] += 1.
    spent = 0
    for i in np.argsort(-order):
        p = pos[i]
        j = jobs[i]
        best, selected, selected_cost = 1.e20, 0, spent
        for m, q in enumerate(adj[p]):
            if q < 0:
                continue
            if j < 0:
                score = (.75*pressure[q] if mode >= 2 else 0.) + .18*(m != 0)
            else:
                g = goals[j]
                score = dist[g, q] if mode < 2 else route[g, q]
                score += .042*center[g, q] + .028*(m != 0)
                # Within reach of pickup, select an approach that also opens the loaded leg.
                if drops[j] >= 0 and dist[g, p] <= 2 and mode >= 2:
                    score += .55*dist[drops[j], q]
                if mode >= 2:
                    score += .20*pressure[q]
                # Opposing flows break symmetric detour ties on opposite sides.
                score += .001*((m-2*(i % 2)-tick//5) % 8) if m else 0.
            if score >= best:
                continue
            cost = spent
            ok = True
            if m:
                for k in range(n):
                    if i == k:
                        continue
                    dx, dy = p % width-pos[k] % width, p//width-pos[k]//width
                    if abs(dx) <= 2 and abs(dy) <= 2:
                        code = codes[dx+2, dy+2, m, result[k]]
                        if code >= 16:
                            ok = False
                            break
                        old = codes[dx+2, dy+2, 0, result[k]]
                        cost += masses[i, k, code] - masses[i, k, old]
            if ok and cost <= cap:
                best, selected, selected_cost = score, m, cost
        result[i] = selected
        spent = selected_cost
    return result, spent


@lru_cache(maxsize=20)
def mass_table(law, n):
    return np.array([[[law.debit(i, j, bits) for bits in range(16)]
                      for j in range(n)] for i in range(n)], dtype=np.int64)


@njit(cache=True)
def service_value(priority, age, horizon):
    return (1.+.10*(priority-1)) * (1.-.5*min(horizon, age)/horizon)



plan = None
