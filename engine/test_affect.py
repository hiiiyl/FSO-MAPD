"""Single-process paired test of incremental and full one-coordinate search."""
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RCSR_REFERENCE", str(next((d / "reference" for d in ROOT.parents if (d / "reference/experiments/simulator").is_dir()), ROOT.parent / "reference")))
for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from dispatch_rollout import graph_arrays
from renew import improve, values
from affect import fast_improve


def legal(a, pos, adj, codes, width):
    if np.any(adj[pos, a] < 0):
        return False
    y, x = np.divmod(pos, width)
    dx = x[:, None] - x
    dy = y[:, None] - y
    i, j = np.where(np.triu((abs(dx) <= 2) & (abs(dy) <= 2), k=1))
    return not np.any(codes[dx[i, j]+2, dy[i, j]+2, a[i], a[j]])


def sample(rng, n, width, height, s=4, mode=1, ties=False, walls=False):
    mask = rng.random((height, width)) < (.10 if walls else 0.)
    if (~mask).sum() < n:
        mask.fill(False)
    adj, codes = graph_arrays(mask.shape, mask.tobytes())
    pos = rng.choice(np.flatnonzero(~mask.ravel()), n, replace=False).astype(np.int32)
    # Random legal first command constructed vehicle by vehicle.
    a = np.zeros(n, np.int32)
    y, x = np.divmod(pos, width)
    for i in rng.permutation(n):
        dx, dy = x[i] - x, y[i] - y
        js = np.flatnonzero((abs(dx) <= 2) & (abs(dy) <= 2) & ((dx != 0) | (dy != 0)))
        ok = adj[pos[i]] >= 0
        ok &= ~np.any(codes[dx[js]+2, dy[js]+2, :, a[js]], axis=0)
        a[i] = rng.choice(np.flatnonzero(ok))
    assert legal(a, pos, adj, codes, width)
    m = len(adj)
    u, j = np.where(adj[:, 1:] >= 0)
    graph = csr_matrix((np.ones(len(u)), (u, adj[u, j+1])), shape=(m, m))
    sites = rng.choice(np.flatnonzero(~mask.ravel()), 2*n)
    dist = np.minimum(10000, shortest_path(graph, directed=False, unweighted=True,
                                           indices=sites)).astype(np.int16)
    target = rng.integers(0, 2*n, n, dtype=np.int32)
    target[rng.random(n) < .08] = -1
    pickup = rng.integers(0, 2*n, n, dtype=np.int32)
    pickup[(target < 0) | (rng.random(n) < .5)] = -1
    goals = np.where(pickup >= 0, pickup, target)
    age = rng.integers(0, 12, n, dtype=np.int32)
    flags = rng.random((n, s, 2)) >= .2
    prob = np.full(s, 1./s)
    if s == 1:
        flags[:] = True
    if s == 3:
        prob = rng.dirichlet(np.ones(s))
    speeds = rng.choice([.76, .84, .92], n)
    visits = rng.integers(0, 5, size=(n, m)) * .5
    route = dist.astype(float)
    if not ties:
        route += rng.random(dist.shape)
    immediate, after, cont = values(pos, adj, dist, goals, pickup, target, speeds,
                                    age, visits, route, int(rng.integers(2, 20)))
    pen = .09 * np.minimum(3., visits[np.arange(n)[:, None], adj[pos]]) * (goals >= 0)[:, None]
    pen[:, 0] += .43 * (goals >= 0)
    if ties:
        immediate = np.rint(immediate)
        cont = np.rint(cont)
        pen.fill(0.)
    return (a, pos, adj, codes, width, dist, flags, prob, immediate, after,
            cont, pen, mode, .9, rng.permutation(n))


def compare(state):
    old = improve(state[0].copy(), *state[1:])
    new = fast_improve(state[0].copy(), *state[1:])
    assert np.array_equal(old[0], new[0]), (old, new)
    assert old[3] == new[3], (old, new)
    assert legal(new[0], *state[1:5])
    err = max(abs(old[k] - new[k]) for k in (1, 2))
    assert err <= 1.e-8, (old, new)
    return old[3], err


def test_search():
    rng = np.random.default_rng(123380)
    dimensions = [(1, 3, 3), (6, 4, 4), (12, 8, 6), (24, 9, 8),
                  (24, 15, 16), (32, 12, 8), (32, 20, 16)]
    calls, error = 0, 0.
    count = 0
    for k in range(360):
        dim = dimensions[k % len(dimensions)]
        state = sample(rng, *dim, s=(1, 3, 4, 4)[k % 4], ties=k % 5 == 0, walls=k % 3 == 0)
        c, e = compare(state)
        calls += c
        error = max(error, e)
        count += 1
    for n, mode in [(24, 0), (32, 2), (48, 1), (62, 1), (63, 1), (64, 1)]:
        c, e = compare(sample(rng, n, 16, 12, mode=mode))
        calls += c
        error = max(error, e)
        count += 1
    # Strict acceptance at the numerical cutoff, on either side and at equality.
    for gain in (1.e-8 - 1.e-13, 1.e-8, 1.e-8 + 1.e-13):
        state = sample(rng, 1, 3, 3, s=1)
        state[0].fill(0)
        state[8].fill(gain)
        state[8][0, 0] = 0.
        state[10].fill(0.)
        state[11].fill(0.)
        c, e = compare(state)
        calls += c
        error = max(error, e)
        count += 1
    print(f"{count} coordinate sweeps, {calls:,} objective evaluations, max abs error {error:.3g}")


def timed(method, states):
    start = perf_counter()
    for state in states:
        method(state[0].copy(), *state[1:])
    return (perf_counter() - start) * 1000. / len(states)


def benchmark():
    rng = np.random.default_rng(123381)
    for n, w, h in [(24, 9, 8), (24, 15, 16), (32, 12, 8), (32, 20, 16)]:
        states = [sample(rng, n, w, h) for _ in range(32)]
        counts = [compare(s)[0] for s in states]
        times = {improve: [], fast_improve: []}
        for k in range(5):
            order = [improve, fast_improve]
            if k % 2:
                order.reverse()
            for method in order:
                times[method].append(timed(method, states))
        full, inc = [np.median(times[m]) for m in (improve, fast_improve)]
        print(f"{n} on {w}x{h}, {np.mean(counts):.1f} evaluations, "
              f"{full:.3f} -> {inc:.3f} ms, {full / inc:.2f}x")


if __name__ == "__main__":
    test_search()
    if "--bench" in sys.argv:
        benchmark()
