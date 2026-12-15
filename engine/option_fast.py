"""Incremental opportunity updates for the nominal single-scenario search."""
import numpy as np
from numba import njit
from affect import _blocking, _filtered
from renew import improve as _original


@njit(cache=True, inline='always')
def _score(a, masks, immediate, cont, pen, discount):
    # Preserve the exact summation order of objective and recover.
    value = 0.
    reward = 0.
    independent = 0.
    for j in range(len(a)):
        m = a[j]
        value -= pen[j, m]
        reward += immediate[j, m]
        if masks[j]:
            independent += cont[j, m]
    return value + (reward + discount * independent)


@njit(cache=True)
def option_improve(a, pos, adj, codes, width, dist, flags, prob, immediate, after,
                   cont, pen, mode, discount, order):
    if mode != 2 or len(prob) != 1 or prob[0] != 1. or not np.all(flags[:, 0, 0]):
        return _original(a, pos, adj, codes, width, dist, flags, prob, immediate,
                         after, cont, pen, mode, discount, order)
    n = len(pos)
    blocked = _blocking(codes)
    options = np.zeros((n, 9), np.int32)
    bx, by = pos % width, pos // width
    x = np.empty(n, np.int32)
    y = np.empty(n, np.int32)
    raw = np.empty(n, np.int32)
    masks = np.empty(n, np.int32)
    for i in range(n):
        for m, q in enumerate(adj[pos[i]]):
            g = after[i, m]
            if q < 0 or g < 0 or cont[i, m] <= 0 or dist[g, q] == 0:
                continue
            for r in range(1, 9):
                dest = adj[q, r]
                if dest >= 0 and dist[g, dest] < dist[g, q]:
                    options[i, m] |= 1 << r
        p = adj[pos[i], a[i]]
        x[i], y[i] = p % width, p // width
        raw[i] = options[i, a[i]]
    for i in range(n):
        masks[i] = _filtered(i, x, y, raw, blocked)
    best = start = _score(a, masks, immediate, cont, pen, discount)
    cnt = 1
    base = np.empty_like(masks)
    saved = np.empty_like(masks)
    for i in order:
        take = a[i]
        forbidden = 0
        ox, oy = x[i], y[i]
        # Temporarily remove i. Reopen only movements it could have blocked.
        x[i] = -10
        for j in range(n):
            base[j] = saved[j] = masks[j]
            if i == j:
                continue
            dx, dy = bx[j]-bx[i], by[j]-by[i]
            if abs(dx) <= 2 and abs(dy) <= 2:
                forbidden |= blocked[dx+2, dy+2, a[j]]
            dx, dy = ox-x[j], oy-y[j]
            if abs(dx) <= 2 and abs(dy) <= 2 and raw[j] & blocked[dx+2, dy+2, 0]:
                base[j] = _filtered(j, x, y, raw, blocked)
        for m, q in enumerate(adj[pos[i]]):
            if q < 0 or m == take or forbidden & (1 << m):
                continue
            a[i] = m
            nx, ny = q % width, q // width
            own = options[i, m]
            for j in range(n):
                if j == i:
                    continue
                dx, dy = nx-x[j], ny-y[j]
                masks[j] = base[j]
                if abs(dx) <= 2 and abs(dy) <= 2:
                    masks[j] &= ~blocked[dx+2, dy+2, 0]
                    own &= ~blocked[2-dx, 2-dy, 0]
            masks[i] = own
            value = _score(a, masks, immediate, cont, pen, discount)
            cnt += 1
            if value > best + 1.e-8:
                take = m
                best = value
                saved[:] = masks
        a[i] = take
        p = adj[pos[i], take]
        x[i], y[i] = p % width, p // width
        raw[i] = options[i, take]
        masks[:] = saved
    return a, start, best, cnt
