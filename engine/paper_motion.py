"""Zero-code priority planning with PIBT distance or Hindrance preferences.

Okumura & Nagai (SoCS 2025), Eq. 1 and Alg. 2. Priority inheritance has
no admissible trigger here: every currently occupied vertex is reserved
against an unexpected hold. See paper_motion.md for the scope of the adaptation.
"""
from time import perf_counter

import numpy as np
from numba import njit
from recourse import district_fields
from survival import Decision, exact_price


@njit(cache=True)
def _pick(pos, adj, codes, width, dist, goals, order, jitter, hindrance):
    n = len(pos)
    owner = np.full(len(adj), -1, np.int32)
    for i in range(n):
        owner[pos[i]] = i
    # Unplanned agents keep their hover reservation.
    action = np.zeros(n, np.int32)
    for i in order:
        p = pos[i]
        g = goals[i]
        best = (1.e20, 0, 0.)
        for m, u in enumerate(adj[p]):
            if u < 0:
                continue
            feasible = True
            for j, r in enumerate(pos):
                if j == i:
                    continue
                dx, dy = p % width - r % width, p // width - r // width
                if abs(dx) <= 2 and abs(dy) <= 2 and codes[dx+2, dy+2, m, action[j]]:
                    feasible = False
                    break
            if not feasible:
                continue
            d = float(dist[g, u]) if g >= 0 else 0.
            h = 0
            if hindrance:
                # The neighbor's goal distance is compared with that at i's
                # current cell. The configuration here is the pre-move one.
                for r in adj[p, 1:]:
                    if r < 0 or r == u:
                        continue
                    j = owner[r]
                    if j >= 0 and goals[j] >= 0:
                        gj = goals[j]
                        if dist[gj, u] < dist[gj, p]:
                            h += 1
            rank = (d, h, jitter[i, m])
            if rank < best:
                best = rank
                action[i] = m
    return action


def plan(network, starts, view, law, ledger, variant="no-pooling", *,
         arm="hindrance", depth=2, samples=4, deadline=None, price=0.,
         mu=.16, penalty_stage="both", search=True, stats=None, log=None):
    if arm not in ("hindrance", "pibt"):
        raise ValueError("Expected hindrance or pibt")
    n = len(starts)
    width = network.mask.shape[1]
    sites = view.waves.sites
    index = {q: k for k, q in enumerate(sites)}
    adj, codes, dist, _, _ = district_fields(network.mask.shape, network.key, sites)
    pos = np.array([y*width+x for x, y in starts], np.int32)
    goals = np.array([index[j.point] if j else -1 for j in view.current], np.int32)
    # Independent of mission noise. Both arms share agent and action tie keys.
    if not hasattr(ledger, "_paper_priority"):
        keys = [None]*n
        since = np.full(n, view.tick, np.int64)
        priority = np.random.default_rng([725031, n]).random(n)
        ledger._paper_priority = keys, since, priority
    keys, since, priority = ledger._paper_priority
    for i, job in enumerate(view.current):
        key = job.key if job else None
        if key != keys[i]:
            keys[i], since[i] = key, view.tick
    age = np.where(goals >= 0, view.tick-since, -1)
    order = np.argsort(-(age + priority))
    jitter = np.random.default_rng([725032, n, view.tick]).random((n, 9))
    action = _pick(pos, adj, codes, width, dist, goals, order, jitter, arm == "hindrance")
    command = tuple(None if m == 0 else (int(adj[p, m] % width), int(adj[p, m] // width))
                    for p, m in zip(pos, action))
    debits = exact_price(starts, command, network, law)
    if debits:
        raise ArithmeticError("Nonzero debit in a zero-code command")
    reserve = ledger.cap*2//5
    if deadline is not None and perf_counter() >= deadline:
        return Decision((None,)*n, {}, 0., 0., 1, 1, reserve, True, "deadline")
    if log is not None:
        log.append([1, 0, 0, 0, 0])
    return Decision(command, debits, 0., 0., 1, 1, reserve)
