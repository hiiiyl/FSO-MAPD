"""Survival-valued prefix portfolios with multi-vehicle service-chain reservation repair."""
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

import reservation
from reservation import Decision, SCALE, exact_price, recourse



@lru_cache(maxsize=8)
def service_disks(shape, key, sites):
    _, _, dist, _, _ = recourse.district_fields(shape, key, sites)
    # A radius-one stop contains at most five free grid cells.
    disks = np.full((len(sites), 5), -1, np.int32)
    for k, row in enumerate(dist):
        access = np.flatnonzero(row == 0)
        disks[k, :len(access)] = access
    return disks


def forecast_pickups(view, index, target, pos, dist, cells):
    """One-to-one forecast for the next released orders at the fleet's delivery endpoints."""
    next_pickup = np.full(len(pos), -1, np.int32)
    if view.remaining <= 1 or not view.pending:
        return next_pickup
    origins = np.array([index[j.point] for j in view.pending], np.int32)
    endpoint = np.where(target >= 0, cells[np.maximum(target, 0)], pos)
    travel = dist[origins[:, None], endpoint].T.astype(float)
    # Current commitments stay sticky in the executor. This matching influences
    # only the side from which a vehicle finishes its current delivery.
    age = np.array([view.tick-j.release for j in view.pending])
    agents, selected = linear_sum_assignment(travel-.015*np.minimum(age, 60))
    next_pickup[agents] = origins[selected]
    return next_pickup


@njit(cache=True)
def chain_fields(pickup, target, future, dist, route, disks):
    """Backward travel-time estimates over physical service disks and onward legs."""
    size = dist.shape[1]
    cost = np.zeros((3, size))
    if future >= 0:
        cost[2] = .30*dist[future]
    for stage in range(1, -1, -1):
        goal = pickup if stage == 0 else target
        if goal < 0:
            cost[stage] = cost[stage+1]
            continue
        onward = 1.e6
        for q in disks[goal]:
            if q >= 0:
                onward = min(onward, cost[stage+1,q])
        for p in range(size):
            travel = .70*dist[goal,p]+.30*route[goal,p]
            # The onward estimate is exact on the service disk. Further away,
            # at most the distance to the disk can be recovered before service.
            bound = max(onward, cost[stage+1,p]-dist[goal,p])
            cost[stage,p] = travel+bound
    return cost


@njit(cache=True)
def repair_path(start, pickup, target, adj, blocked, dist, pressure, potential):
    depth, size, _ = blocked.shape
    inf = 1.e15
    values = np.full((3,size), inf)
    back = np.full((depth,3,size), -1, np.int32)
    stage0 = 2 if target < 0 else int(pickup < 0)
    values[stage0,start] = 0.
    for h in range(depth):
        layer = np.full_like(values, inf)
        for stage in range(3):
            g = pickup if stage == 0 else target
            for p in range(size):
                if values[stage,p] >= inf:
                    continue
                for m,q in enumerate(adj[p]):
                    if q < 0 or blocked[h,p,m]:
                        continue
                    after = stage+int(stage < 2 and dist[g,q] == 0)
                    # Credit an earlier pickup/drop separately from distance paid
                    # after a handoff. A speculative new order has no service reward.
                    cost = (values[stage,p]+.26*(after == 0)+.95*(after < 2)
                            +.11*potential[after,q]+.065*(m != 0)+.16*pressure[q]/(1.+.3*h))
                    if cost < layer[after,q]:
                        layer[after,q] = cost
                        back[h,after,q] = (stage*size+p)*9+m
        values = layer
    best = inf
    last, cell = stage0, start
    for stage in range(3):
        for p in range(size):
            score = values[stage,p]+potential[stage,p]
            if score < best:
                best,last,cell = score,stage,p
    if best >= inf:
        raise ArithmeticError("continuation repair has no feasible path")
    path = np.empty(depth,np.int32)
    for h in range(depth-1,-1,-1):
        transition = back[h,last,cell]
        path[h] = transition%9
        last,cell = (transition//9)//size,(transition//9)%size
    return path


@njit(cache=True)
def reserve_path(blocked, codes, width, adj, p, path, sign):
    for h,m in enumerate(path):
        reservation._reserve(blocked,codes,width,h,p,m,sign)
        p = adj[p,m]


@njit(cache=True)
def repair_paths(pos, pickup, target, future, adj, codes, width, dist, route,
                 disks, pressure, paths, tick):
    """Remove one entire nominal sequence and repair against other vehicles' actual sequences."""
    n, depth = paths.shape
    blocked = np.zeros((depth,len(adj),9), np.int16)
    urgency = np.empty(n)
    for i,p in enumerate(pos):
        reserve_path(blocked,codes,width,adj,p,paths[i],1)
        # Repair stalled commitments first. Loaded jobs can free another vehicle
        # assignment slot upon service.
        g = pickup[i] if pickup[i] >= 0 else target[i]
        stalled = g >= 0 and dist[g,adj[p,paths[i,0]]] >= dist[g,p]
        urgency[i] = 2.*stalled + (g >= 0) + .35*(pickup[i] < 0) + .01*((tick+i)%n)/n
    repaired = paths.copy()
    for i in np.argsort(-urgency):
        p = pos[i]
        reserve_path(blocked,codes,width,adj,p,repaired[i],-1)
        potential = chain_fields(pickup[i],target[i],future[i],dist,route,disks)
        repaired[i] = repair_path(p,pickup[i],target[i],adj,blocked,dist,pressure,potential)
        reserve_path(blocked,codes,width,adj,p,repaired[i],1)
    return repaired
