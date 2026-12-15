"""Rolling space-time reservation and survival-valued portfolio policies on public service states."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import njit

import recourse
from model import SCALE
from survival import Decision, exact_price


@njit(cache=True)
def _reserve(blocked, codes, width, tick, cell, move, delta):
    """Add/remove one other vehicle's swept-edge footprint in a time layer."""
    height = blocked.shape[1] // width
    x, y = cell % width, cell // width
    for dy in range(max(-2, -y), min(2, height-1-y)+1):
        for dx in range(max(-2, -x), min(2, width-1-x)+1):
            p = cell + dx + dy*width
            for m in range(9):
                code = codes[dx+2,dy+2,m,move]
                # Robust to any execution subset on the issued prefix. Future
                # nominal reservations disallow swept contact for both advances.
                if code and (tick == 0 or code & 24):
                    blocked[tick,p,m] += delta


@njit(cache=True)
def _potential(p, stage, pickup, target, dist, route, cells):
    if stage == 2:
        return 0.
    g = pickup if stage == 0 else target
    eta = .60 * dist[g,p] + .40 * route[g,p]
    if stage == 0:
        eta += max(1., dist[target,cells[pickup]]-.7)
    return eta


@njit(cache=True)
def _path(start, pickup, target, priority, adj, blocked, dist, route, pressure, cells):
    """Dynamic program on time, location and pickup/carried/delivered stage."""
    horizon, size, _ = blocked.shape
    unreachable = 1.e15
    values = np.full((3,size), unreachable)
    transitions = np.full((horizon,3,size), -1, dtype=np.int32)
    initial = 2 if target < 0 else int(pickup < 0)
    values[initial,start] = 0.
    for h in range(horizon):
        new = np.full_like(values, unreachable)
        for stage in range(3):
            goal = pickup if stage == 0 else target
            for p in range(size):
                if values[stage,p] >= unreachable:
                    continue
                for m,q in enumerate(adj[p]):
                    if q < 0 or blocked[h,p,m]:
                        continue
                    reached = stage < 2 and dist[goal,q] == 0
                    after = stage+int(reached)
                    eta = _potential(q,after,pickup,target,dist,route,cells)
                    # Intermediate distance breaks ties between early and late
                    # progress. Clearing a service approach matters even when idle.
                    cost = (values[stage,p] + (after < 2) + .085*eta +
                            .07*(m != 0) + .28*pressure[q])
                    if cost < new[after,q]:
                        new[after,q] = cost
                        transitions[h,after,q] = (stage*size+p)*9+m
        values = new
    best = unreachable
    last_stage, last_cell = initial, start
    for stage in range(3):
        for p in range(size):
            if values[stage,p] >= unreachable:
                continue
            value = values[stage,p] + _potential(p,stage,pickup,target,dist,route,cells)
            if value < best:
                best, last_cell, last_stage = value, p, stage
    if best >= unreachable:
        raise ArithmeticError("no reservation path including the hover")
    path = np.zeros(horizon,np.int32)
    for h in range(horizon-1,-1,-1):
        back = transitions[h,last_stage,last_cell]
        path[h] = back % 9
        last_stage, last_cell = (back//9)//size, (back//9)%size
    return path, best*(1.+.1*(priority-1))


@njit(cache=True)
def reservation_paths(pos, pickup, target, priority, release, adj, codes, width,
                      dist, route, pressure, cells, depth, tick, mode):
    """Plan complete trajectories sequentially against earlier plans and outstanding holds."""
    n = len(pos)
    blocked = np.zeros((depth,len(adj),9),np.int16)
    for p in pos:
        for h in range(depth):
            _reserve(blocked,codes,width,h,p,0,1)
    rank = np.empty(n)
    for i,p in enumerate(pos):
        if target[i] < 0:
            urgency = -10.
        elif mode == 0:
            urgency = 2.*(pickup[i] < 0) + .1*priority[i] + .012*(tick-release[i])
        else:
            urgency = pressure[p] + .6*(pickup[i] < 0) + .09*priority[i]
        rotating = (i+tick) % n if mode == 0 else (n-1-i+tick) % n
        rank[i] = urgency + .01*rotating/n
    paths = np.zeros((n,depth),np.int32)
    total = 0.
    for i in np.argsort(-rank):
        p = pos[i]
        for h in range(depth):
            _reserve(blocked,codes,width,h,p,0,-1)
        path,value = _path(p,pickup[i],target[i],priority[i],adj,blocked,dist,route,pressure,cells)
        total += value
        for h,m in enumerate(path):
            paths[i,h] = m
            _reserve(blocked,codes,width,h,p,m,1)
            p = adj[p,m]
    return paths, total
