"""Maximum simultaneous one-step progress under the fleet's zero-code test."""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _first(mask):
    # Bit m represents movement m, with zero reserved for hovering.
    m = 1
    while not (mask & (1 << m)):
        m += 1
    return m


@njit(cache=True, inline="always")
def _compatible(mask, codes, dx, dy, move):
    result = mask
    while mask:
        m = _first(mask)
        mask &= mask - 1
        if codes[dx + 2, dy + 2, move, m]:
            result ^= 1 << m
    return result


@njit(cache=True)
def _component(idx, count, masks, x, y, codes, weights):
    """Depth-first branch and bound; a row contains only still-possible moves."""
    domain = np.empty((count + 1, count), np.int32)
    branch = np.empty(count, np.int32)
    choices = np.empty(count, np.int32)
    value = np.empty(count + 1, np.float64)
    limit = 0.
    for k in range(count):
        domain[0, k] = masks[idx[k]]
        limit += weights[idx[k]]
    value[0] = 0.
    best = 0.
    depth = 0
    entering = True
    while depth >= 0:
        if entering:
            # Pick a most constrained vehicle, breaking ties by weight.
            upper = value[depth]
            selected = -1
            fewest = 10
            for k in range(count):
                mask = domain[depth, k]
                if not mask:
                    continue
                upper += weights[idx[k]]
                size = 0
                while mask:
                    size += 1
                    mask &= mask - 1
                if size < fewest or (size == fewest and weights[idx[k]] > weights[idx[selected]]):
                    selected = k
                    fewest = size
            if selected < 0 or upper <= best:
                best = max(best, value[depth])
                if best >= limit:
                    return limit
                depth -= 1
                entering = False
                continue
            branch[depth] = selected
            choices[depth] = domain[depth, selected]
        if choices[depth] < 0:
            depth -= 1
            entering = False
            continue
        k = branch[depth]
        i = idx[k]
        move = 0
        value[depth + 1] = value[depth]
        if choices[depth]:
            move = _first(choices[depth])
            choices[depth] &= choices[depth] - 1
            value[depth + 1] += weights[i]
        else:
            choices[depth] = -1  # hover is the last branch
        restricted = False
        for h in range(count):
            mask = domain[depth, h]
            if k == h:
                mask = 0
            elif move and mask:
                j = idx[h]
                dx, dy = x[i] - x[j], y[i] - y[j]
                if abs(dx) <= 2 and abs(dy) <= 2:
                    new = _compatible(mask, codes, dx, dy, move)
                    if new != mask:
                        restricted = True
                    mask = new
            domain[depth + 1, h] = mask
        if not restricted:
            # No other domain was restricted. No sibling can do better.
            choices[depth] = -1
        depth += 1
        entering = True
    return best


@njit(cache=True)
def recover(pos, adj, codes, width, dist, goals, weights):
    """Return (exact joint weight, independent upper bound).

    Inputs use dispatch_rollout.graph_arrays conventions. Positions must be
    distinct. Weights are finite and nonnegative. Every vehicle, including
    those without a goal or with zero weight, reserves its hover location.
    """
    n = len(pos)
    x = pos % width
    y = pos // width
    masks = np.zeros(n, np.int32)
    active = np.empty(n, np.int32)
    count = 0
    independent = 0.
    for i in range(n):
        g = goals[i]
        p = pos[i]
        if g < 0 or weights[i] <= 0 or dist[g, p] == 0:
            continue
        mask = 0
        for m in range(1, 9):
            q = adj[p, m]
            if q >= 0 and dist[g, q] < dist[g, p]:
                mask |= 1 << m
        # Code zero covers the other vehicle holding, even if it commands
        # a move. Eliminate moves incompatible with any stationary neighbor.
        for j in range(n):
            if not mask:
                break
            if i == j:
                continue
            dx, dy = x[j] - x[i], y[j] - y[i]
            if abs(dx) <= 2 and abs(dy) <= 2:
                mask = _compatible(mask, codes, dx, dy, 0)
        if mask:
            masks[i] = mask
            active[count] = i
            count += 1
            independent += weights[i]
    if count < 2:
        return independent, independent

    # Join only vehicles with at least one incompatible pair of remaining
    # moves. A linked list per root avoids rebuilding the subproblems.
    parent = np.arange(count, dtype=np.int32)
    links = np.full(count, -1, np.int32)
    tail = parent.copy()
    edges = 0
    for a in range(count):
        i = active[a]
        for b in range(a):
            j = active[b]
            dx, dy = x[i] - x[j], y[i] - y[j]
            if abs(dx) > 2 or abs(dy) > 2:
                continue
            mask = masks[i]
            while mask:
                m = _first(mask)
                mask &= mask - 1
                if _compatible(masks[j], codes, dx, dy, m) == masks[j]:
                    continue
                # 'a' starts as a root; it stays a root through this loop.
                root = b
                while parent[root] != root:
                    root = parent[root]
                if a != root:
                    parent[root] = a
                    links[tail[a]] = root
                    tail[a] = tail[root]
                    edges += 1
                break
    if edges == 0:
        return independent, independent
    group = np.empty(count, np.int32)
    joint = 0.
    for a in range(count):
        if parent[a] != a:
            continue
        if links[a] < 0:
            joint += weights[active[a]]
            continue
        k = a
        size = 0
        while k >= 0:
            group[size] = active[k]
            size += 1
            k = links[k]
        joint += _component(group, size, masks, x, y, codes, weights)
    return min(joint, independent), independent
