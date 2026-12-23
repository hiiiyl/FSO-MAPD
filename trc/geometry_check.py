"""E3. Exact target matching M and observational, paired candidate diagnostics.

The frozen J and I kernels are the actual policies. Only m_improve is a new
online policy. diagnose is called on a copy of the arguments *after* timing.
Run python -m trc.geometry_check to verify all three against exact enumeration.
"""
from time import perf_counter_ns
from uuid import uuid4

from . import RUNS
import numpy as np
from numba import njit

from affect import fast_improve, _blocking, _filtered
from option_fast import option_improve
from recovery import recover
from assignment import conflict

OUT = RUNS / "geometry"
TOL = 1.e-8                       # Acceptance tolerance in engine/renew.py
EPS = 1.e-10                      # Roundoff allowance for sums of positive weights


def _counterexample(prefix, args, **details):
    dst = OUT / "counterexamples"
    dst.mkdir(exist_ok=True, parents=True)
    path = dst / f"{prefix}-{uuid4().hex}.npz"
    np.savez_compressed(path, *args, **details)
    return path


@njit(cache=True)
def _matching(pos, adj, blocked, width, dist, goals, w):
    """Maximum sum of row weights over matching edges after hover filtering.

    Sets of rows admitting a matching form a transversal matroid. Visit rows
    in descending weight order. A new row can be retained iff a path from
    that row to an unoccupied target exists in the alternating graph. Earlier
    rows may have to change targets. No tie convention can change the sum.
    """
    n = len(pos)
    x, y = pos % width, pos // width
    masks = np.zeros(n, np.int32)
    order = np.empty(n, np.int32)
    size = 0
    for i in range(n):
        g, p = goals[i], pos[i]
        if g < 0 or w[i] <= 0 or dist[g, p] == 0:
            continue
        for m in range(1, 9):
            q = adj[p, m]
            if q >= 0 and dist[g, q] < dist[g, p]:
                masks[i] |= 1 << m
        masks[i] = _filtered(i, x, y, masks, blocked)
        if masks[i]:
            k = size
            while k > 0 and w[order[k-1]] < w[i]:
                order[k] = order[k-1]
                k -= 1
            order[k] = i
            size += 1
    if size <= 1:
        return w[order[0]] if size else 0.
    owner = np.full(len(adj), -1, np.int32)
    at = np.full(n, -1, np.int32)
    parent = np.empty(n, np.int32)
    seen = np.full(n, -1, np.int32)
    queue = np.empty(n, np.int32)
    for k in range(size):
        root = order[k]
        parent[root] = -1
        seen[root] = k
        queue[0] = root
        head, tail = 0, 1
        free, last = -1, -1
        while head < tail and free < 0:
            i = queue[head]
            head += 1
            for m in range(1, 9):
                if not masks[i] & (1 << m):
                    continue
                q = adj[pos[i], m]
                j = owner[q]
                if j < 0:
                    free, last = q, i
                    break
                if seen[j] != k:
                    seen[j] = k
                    parent[j] = i
                    queue[tail] = j
                    tail += 1
        while last >= 0:
            owner[free] = last
            old = at[last]
            at[last] = free
            free = old
            last = parent[last]
    value = 0.
    for i in range(n):
        if at[i] >= 0:
            value += w[i]
    return value


@njit(cache=True)
def _score(a, pos, adj, codes, blocked, width, dist, immediate, after, cont, pen,
           discount, mode, collect, table, acts, k):
    n = len(a)
    p, g, w = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n)
    reward, cost = 0., 0.
    for i in range(n):
        m = a[i]
        p[i] = adj[pos[i], m]
        g[i] = after[i, m]
        w[i] = cont[i, m]
        reward += immediate[i, m]
        cost -= pen[i, m]
    M = _matching(p, adj, blocked, width, dist, g, w)
    I = J = 0.
    if collect:
        J, I = recover(p, adj, codes, width, dist, g, w)
        table[k, 0] = cost + reward
        table[k, 1] = I
        table[k, 2] = M
        table[k, 3] = J
        for i in range(n):
            acts[k, i] = a[i]
    extra = M if mode == 3 else I if mode == 2 else J if mode == 1 else 0.
    return cost + (reward + discount * extra)


@njit(cache=True)
def _sweep(a, pos, adj, codes, width, dist, immediate, after, cont, pen,
           mode, discount, order, collect):
    # Same nominal first move, order, zero-code check and strict acceptance
    # rule as renew.improve. Mode 3 is exclusive to M.
    size = 1 + 9 * len(a) if collect else 0
    table = np.empty((size, 4))
    acts = np.empty((size, len(a)), np.int8)
    blocked = _blocking(codes)
    start = _score(a, pos, adj, codes, blocked, width, dist, immediate, after, cont,
                   pen, discount, mode, collect, table, acts, 0)
    best = start
    count = 1
    for i in order:
        p, take = pos[i], a[i]
        forbidden = 0
        for j, r in enumerate(pos):
            if i == j:
                continue
            dx, dy = p % width - r % width, p // width - r // width
            if abs(dx) <= 2 and abs(dy) <= 2:
                forbidden |= blocked[2-dx, 2-dy, a[j]]
        for m, q in enumerate(adj[p]):
            if q < 0 or m == take or forbidden & (1 << m):
                continue
            a[i] = m
            value = _score(a, pos, adj, codes, blocked, width, dist, immediate, after,
                           cont, pen, discount, mode, collect, table, acts, count)
            count += 1
            if value > best + TOL:
                take, best = m, value
        a[i] = take
    return a, start, best, count, acts[:count], table[:count]


def _nominal(flags, prob):
    if len(prob) != 1 or prob[0] != 1. or not np.all(flags[:, 0, 0]):
        raise AssertionError("E3 uses nominal opportunities only")


def m_improve(a, pos, adj, codes, width, dist, flags, prob, immediate, after, cont,
              pen, mode, discount, order):
    """Drop-in for arm rnom only. Retain all safety checks on the first move."""
    _nominal(flags, prob)
    assert mode == 1
    return _sweep(a, pos, adj, codes, width, dist, immediate, after, cont, pen,
                  3, discount, order, False)[:4]


@njit(cache=True)
def _ranking(acts, table, discount):
    n = len(acts)
    # A move can be tested twice when its coordinate incumbent changes before
    # the old incumbent's turn. An identical command never constitutes a tie.
    first = np.zeros(3, np.int32)
    same = np.zeros(3, np.int32)
    rank = np.zeros(3, np.int32)
    score = np.empty((n, 3))
    im = mj = jm = 0.
    lost_im = lost_mj = positive = 0
    for k in range(n):
        I, M, J = table[k, 1], table[k, 2], table[k, 3]
        if not (0 <= J <= M + EPS and M <= I + EPS and M <= 2 * J + EPS):
            raise AssertionError("J <= M <= I and 2J >= M")
        if I - M > EPS:
            im += I-M
            lost_im += 1
        if M - J > EPS:
            mj += M-J
            lost_mj += 1
        if M > 0:
            jm += J / M
            positive += 1
        for b in range(3):
            score[k, b] = table[k, 0] + discount * table[k, 1+b]
            if score[k, b] > score[first[b], b] + TOL:
                first[b] = k
    for k in range(n):
        for b in range(3):
            h = first[b]
            if abs(score[k, b] - score[h, b]) <= TOL:
                for i in range(acts.shape[1]):
                    if acts[k, i] != acts[h, i]:
                        same[b] = 1
                        break
        if not lost_im and not lost_mj:
            continue
        for t in range(k):
            # A rank change includes a strict preference becoming a tie.
            x = score[k, 0] - score[t, 0]
            y = score[k, 1] - score[t, 1]
            z = score[k, 2] - score[t, 2]
            a = 1 if x > TOL else -1 if x < -TOL else 0
            b = 1 if y > TOL else -1 if y < -TOL else 0
            c = 1 if z > TOL else -1 if z < -TOL else 0
            if a != b:
                rank[0] = 1
            if b != c:
                rank[1] = 1
            if a != c:
                rank[2] = 1
    return first, same, rank, im, mj, lost_im, lost_mj, jm, positive


MOTION = {"J": 1, "I": 2, "M": 3, "no_next": 0}
METHODS = (("I", option_improve, 2), ("M", m_improve, 1), ("J", fast_improve, 1))
_WARM = set()


def _trace(args, motion):
    a, pos, adj, codes, width, dist, flags, prob, reward, after, cont, pen, mode, gamma, order = args
    _nominal(flags, prob)
    assert mode == (1 if motion == "M" else MOTION[motion])
    return _sweep(a.copy(), pos, adj, codes, width, dist, reward, after, cont,
                  pen, MOTION[motion], gamma, order, True)


def diagnose(args, actual_action, motion, snapshot=False):
    """Score the exact candidates traversed in this state, without feeding back.

    args[0] must be a copy of the *input* incumbent. The us_* clocks cover
    each full search from that incumbent, excluding compilation and logging.
    """
    try:
        chosen, start, best, count, acts, table = _trace(args, motion)
        assert np.array_equal(chosen, actual_action), "registered search diverged"
        first, same, rank, im, mj, li, lj, jm, positive = _ranking(acts, table, args[13])
        out = dict(n=count, sum_IM=im, sum_MJ=mj, loss_IM=li, loss_MJ=lj,
                   positive_M=positive, sum_JM=jm)
        decisions = {}
        # Rotate order of measurements. The policy input arrays are read-only
        # except the first argument. Trigger JIT on a private copy if needed.
        offset = int(args[1][0]) % 3
        for name, method, mode in METHODS[offset:] + METHODS[:offset]:
            inputs = (*args[1:12], mode, *args[13:])
            if name not in _WARM:
                method(args[0].copy(), *inputs)
                _WARM.add(name)
            a = args[0].copy()
            t0 = perf_counter_ns()
            act, v0, v1, n = method(a, *inputs)
            out["us_"+name] = (perf_counter_ns()-t0) / 1000
            assert np.all(args[2][args[1], act] >= 0)
            assert conflict(args[1], args[3], args[4], act) == (-1, -1)
            if motion == name:
                assert n == count and np.array_equal(act, chosen)
                assert abs(v0-start) < TOL and abs(v1-best) < TOL
            decisions[name] = act
        for b, name in enumerate("IMJ"):
            out["tie_"+name] = int(same[b])
            out["sum_"+name] = float(table[:, 1+b].sum())
        for k, pair in enumerate(("IM", "MJ", "IJ")):
            i, j = pair
            out["rank_"+pair] = int(rank[k])
            s, t = ("IMJ".index(x) for x in pair)
            out["best_"+pair] = int(not np.array_equal(acts[first[s]], acts[first[t]]))
            out["action_"+pair] = int(not np.array_equal(decisions[i], decisions[j]))
        if snapshot:
            out["snapshot"] = dict(
                pos=args[1].tolist(), width=int(args[4]), incumbent=args[0].tolist(),
                order=args[14].tolist(), immediate=args[8].tolist(), after=args[9].tolist(),
                cont=args[10].tolist(), penalty=args[11].tolist(), discount=float(args[13]),
                acts=acts.tolist(), base_I_M_J=table.tolist(),
                actions={k: v.tolist() for k, v in decisions.items()})
        return out
    except Exception as exc:
        path = _counterexample("live", args, actual=actual_action, motion=motion, error=str(exc))
        raise AssertionError(f"Replay E3 failure from {path}") from exc


def main():
    from .geometry_stress import validate
    return validate()


if __name__ == "__main__":
    main()
