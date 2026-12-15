"""Exact incremental evaluation of one-coordinate moves for renew.improve."""
import numpy as np
from numba import njit
from recovery import _component
from renew import improve as _original


@njit(cache=True, inline='always')
def _index(one):
    """Index of a single bit in a positive signed integer."""
    k = 0
    if one >= 1 << 32:
        k += 32
        one >>= 32
    if one >= 1 << 16:
        k += 16
        one >>= 16
    if one >= 1 << 8:
        k += 8
        one >>= 8
    if one >= 1 << 4:
        k += 4
        one >>= 4
    if one >= 1 << 2:
        k += 2
        one >>= 2
    return k + (one >> 1)


@njit(cache=True)
def _blocking(codes):
    """blocked[dx+2,dy+2,m] forbids bits of the second vehicle."""
    blocked = np.zeros((5, 5, 9), np.int32)
    for x in range(5):
        for y in range(5):
            for m in range(9):
                for h in range(9):
                    if codes[x, y, m, h]:
                        blocked[x, y, m] |= 1 << h
    return blocked


@njit(cache=True, inline='always')
def _filtered(i, x, y, raw, blocked):
    mask = raw[i]
    for j in range(len(x)):
        if not mask:
            break
        if i == j:
            continue
        dx, dy = x[j]-x[i], y[j]-y[i]
        if abs(dx) <= 2 and abs(dy) <= 2:
            mask &= ~blocked[dx+2, dy+2, 0]
    return mask


@njit(cache=True)
def _refresh(changed, x, y, masks, weights, edges, share, group, codes, blocked):
    """Update incident edges and contributions of every split/merged component."""
    need = changed
    while changed:
        bit = changed & -changed
        i = _index(bit)
        changed ^= bit
        old = edges[i]
        need |= old
        while old:
            low = old & -old
            edges[_index(low)] &= ~bit
            old ^= low
        edges[i] = 0
        if not masks[i]:
            continue
        for j in range(len(x)):
            if i == j or not masks[j] or (changed & (1 << j)):
                continue
            dx, dy = x[i]-x[j], y[i]-y[j]
            if abs(dx) > 2 or abs(dy) > 2:
                continue
            left = masks[i]
            while left:
                m = _index(left & -left)
                left &= left - 1
                if blocked[dx+2, dy+2, m] & masks[j]:
                    edges[i] |= 1 << j
                    edges[j] |= bit
                    break
    delta = 0.
    while need:
        seed = need & -need
        first = _index(seed)
        if not edges[first]:
            new = weights[first] if masks[first] else 0.
            delta += new - share[first]
            share[first] = new
            need ^= seed
            continue
        frontier = seed
        seen = 0
        size = 0
        while frontier:
            low = frontier & -frontier
            i = _index(low)
            seen |= low
            frontier = (frontier | edges[i]) & ~seen
            group[size] = i
            size += 1
            delta -= share[i]
            share[i] = 0.
        need &= ~seen
        if size == 2:
            i, j = group[0], group[1]
            new = max(weights[i], weights[j])
            left = masks[i]
            while left:
                m = _index(left & -left)
                left &= left - 1
                if masks[j] & ~blocked[x[i]-x[j]+2, y[i]-y[j]+2, m]:
                    new = weights[i] + weights[j]
                    break
        else:
            new = _component(group, size, masks, x, y, codes, weights)
        delta += new
        share[first] = new
    return delta


@njit(cache=True)
def _move(i, nx, ny, raw_i, weight_i, x, y, raw, masks, weights, edges,
          share, group, codes, blocked):
    """Move vehicle i in one scenario. Only its own raw movement set changes."""
    ox, oy = x[i], y[i]
    x[i], y[i] = nx, ny
    raw[i], weights[i] = raw_i, weight_i
    changed = 1 << i
    masks[i] = _filtered(i, x, y, raw, blocked)
    for j in range(len(x)):
        if i == j or not raw[j]:
            continue
        dx, dy = ox-x[j], oy-y[j]
        before = 0
        if abs(dx) <= 2 and abs(dy) <= 2:
            before = blocked[dx+2, dy+2, 0]
        dx, dy = nx-x[j], ny-y[j]
        after = 0
        if abs(dx) <= 2 and abs(dy) <= 2:
            after = blocked[dx+2, dy+2, 0]
        # New blockers can only remove moves. Releasing old blockers can
        # reopen a move, but other hovering neighbors may still forbid it.
        if before & ~after & raw[j]:
            new = _filtered(j, x, y, raw, blocked)
        else:
            new = masks[j] & ~after
        if new != masks[j]:
            masks[j] = new
            changed |= 1 << j
    return _refresh(changed, x, y, masks, weights, edges, share, group, codes, blocked)


@njit(cache=True)
def fast_improve(a, pos, adj, codes, width, dist, flags, prob, immediate, after,
                 cont, pen, mode, discount, order):
    """Same argument order, in-place updates and return values as renew.improve."""
    n = len(pos)
    if mode != 1 or n > 62:
        return _original(a, pos, adj, codes, width, dist, flags, prob, immediate,
                         after, cont, pen, mode, discount, order)
    initial = a.copy()
    samples = len(prob)
    blocked = _blocking(codes)
    options = np.zeros((n, 9), np.int32)
    direct = np.zeros((n, 9))
    bx = pos % width
    by = pos // width
    for i in range(n):
        for m, q in enumerate(adj[pos[i]]):
            if q < 0:
                continue
            direct[i, m] = -pen[i, m]
            for s in range(samples):
                direct[i, m] += prob[s] * immediate[i, m if flags[i, s, 0] else 0]
            g = after[i, m]
            if g < 0 or cont[i, m] <= 0 or dist[g, q] == 0:
                continue
            for r in range(1, 9):
                dest = adj[q, r]
                if dest >= 0 and dist[g, dest] < dist[g, q]:
                    options[i, m] |= 1 << r
    x = np.empty((samples, n), np.int32)
    y = np.empty_like(x)
    raw = np.empty_like(x)
    masks = np.empty_like(x)
    weights = np.empty((samples, n))
    edges = np.zeros((samples, n), np.int64)
    share = np.zeros((samples, n))
    group = np.empty(n, np.int32)
    start = 0.
    for i in range(n):
        start += direct[i, a[i]]
    for s in range(samples):
        for i in range(n):
            m = a[i] if flags[i, s, 0] else 0
            q = adj[pos[i], m]
            x[s, i], y[s, i] = q % width, q // width
            raw[s, i] = options[i, m]
            weights[s, i] = cont[i, m]
        for i in range(n):
            masks[s, i] = _filtered(i, x[s], y[s], raw[s], blocked)
        joint = _refresh((1 << n)-1, x[s], y[s], masks[s], weights[s], edges[s],
                         share[s], group, codes, blocked)
        start += discount * prob[s] * joint

    best = start
    cnt = 1
    for i in order:
        current = take = a[i]
        value = best
        forbidden = 0
        for j in range(n):
            if i == j:
                continue
            dx, dy = bx[j]-bx[i], by[j]-by[i]
            if abs(dx) <= 2 and abs(dy) <= 2:
                forbidden |= blocked[dx+2, dy+2, a[j]]
        for trial in range(10):
            # Last transition restores the accepted action for this coordinate.
            m = trial if trial < 9 else take
            q = adj[pos[i], m]
            if trial < 9:
                if q < 0 or m == take or forbidden & (1 << m):
                    continue
                cnt += 1
            elif m == current:
                break
            value += direct[i, m] - direct[i, current]
            for s in range(samples):
                if not flags[i, s, 0]:
                    continue
                delta = _move(i, q % width, q // width, options[i, m], cont[i, m],
                              x[s], y[s], raw[s], masks[s], weights[s], edges[s],
                              share[s], group, codes, blocked)
                value += discount * prob[s] * delta
            current = m
            if trial < 9 and abs((value-best)-1.e-8) <= 1.e-11:
                # Addition order differs from the full objective. For a gain
                # on the decision boundary, replay with the original arithmetic.
                a[:] = initial
                return _original(a, pos, adj, codes, width, dist, flags, prob,
                                 immediate, after, cont, pen, mode, discount, order)
            if trial < 9 and value > best + 1.e-8:
                best = value
                take = m
        a[i] = take
    return a, start, best, cnt
