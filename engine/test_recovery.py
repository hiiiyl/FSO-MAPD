"""Independent exhaustive verification and optional timing of recovery.recover."""

import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RCSR_REFERENCE", str(next((d / "reference" for d in ROOT.parents if (d / "reference/experiments/simulator").is_dir()), ROOT.parent / "reference")))
sys.path.insert(0, str(ROOT / "src"))
from dispatch_rollout import graph_arrays
from recovery import recover


@njit
def _brute(pos, adj, codes, width, dist, goals, weights):
    """Enumerate the Cartesian product, including zero-weight moves."""
    n = len(pos)
    menu = np.zeros((n, 9), np.int32)
    size = np.ones(n, np.int32)
    total = 1
    for i in range(n):
        p, g = pos[i], goals[i]
        if g >= 0:
            for m in range(1, 9):
                q = adj[p, m]
                if q >= 0 and dist[g, q] < dist[g, p]:
                    menu[i, size[i]] = m
                    size[i] += 1
        total *= size[i]
    move = np.empty(n, np.int32)
    single = np.zeros(n)
    optimum = 0.
    for z in range(total):
        digits = z
        valid = True
        value = 0.
        moved = 0
        last = -1
        for i in range(n):
            move[i] = menu[i, digits % size[i]]
            digits //= size[i]
            if move[i]:
                value += weights[i]
                moved += 1
                last = i
            for j in range(i):
                dx = (pos[i] % width) - (pos[j] % width)
                dy = (pos[i] // width) - (pos[j] // width)
                if abs(dx) <= 2 and abs(dy) <= 2 and codes[dx + 2, dy + 2, move[i], move[j]]:
                    valid = False
                    break
            if not valid:
                break
        if valid:
            optimum = max(optimum, value)
            if moved == 1:
                single[last] = value
    return optimum, single.sum(), total


def check(args, expected=None):
    exact, independent, total = _brute(*args)
    answer = recover(*args)
    if expected is not None:
        assert (exact, independent) == expected
    if not np.allclose(answer, (exact, independent), atol=1.e-11, rtol=1.e-12):
        raise AssertionError((answer, (exact, independent), args))
    return total


def one_choice(pos, dest, weights, width, expected):
    # Each vehicle has exactly one strictly improving cell, if adjacent.
    grid = (3, width)
    adj, codes = graph_arrays(grid, bytes(3 * width))
    dist = np.ones((len(pos), 3 * width), dtype=np.int16)
    dist[np.arange(len(pos)), dest] = 0
    args = (np.array(pos, np.int32), adj, codes, width, dist,
            np.arange(len(pos), dtype=np.int32), np.array(weights, np.float64))
    check(args, expected)


def test_examples():
    one_choice([3, 5], [4, 4], [2, 3], 3, (3., 5.))
    # Different end cells but conflicting swept paths.
    one_choice([0, 5], [4, 1], [2, 3], 3, (3., 5.))
    # Can't use another's occupied starting cell even if it would leave.
    one_choice([0, 1], [1, 2], [3, 0], 3, (0., 0.))
    # Separate contested cells, with a third isolated free move.
    one_choice([0, 2, 5, 7, 10], [1, 1, 6, 6, 11], [2, 3, 4, 1, 5],
               12, (12., 15.))


def instance(rng, n, width, height, random_dist=False, active=0.85, blocks=None):
    if blocks is None:
        blocks = np.zeros((height, width), bool)
    adj, codes = graph_arrays(blocks.shape, blocks.tobytes())
    pool = np.flatnonzero(~blocks.ravel())
    pos = rng.choice(pool, n, replace=False).astype(np.int32)
    goals = np.arange(n, dtype=np.int32)
    goals[rng.random(n) > active] = -1
    targets = rng.choice(pool, n)
    if random_dist:
        dist = rng.integers(0, 8, (n, height * width), dtype=np.int16)
    else:
        y, x = np.divmod(np.arange(width * height), width)
        ty, tx = np.divmod(targets[:, None], width)
        dist = np.maximum(abs(ty - y), abs(tx - x)).astype(np.int16)
    weights = rng.random(n)
    weights[rng.random(n) > active] = 0.
    return pos, adj, codes, width, dist, goals, weights


def test_random():
    rng = np.random.default_rng(67052)
    grids = [rng.random((5, 6)) < .12 for _ in range(4)]
    combinations = gaps = 0
    for k in range(4000):
        noisy = k % 2 == 0
        n = int(rng.integers(1, 7 if noisy else 9))
        args = instance(rng, n, 6, 5, noisy, .85 if k % 3 else 1., grids[k % 4])
        combinations += check(args)
        joint, upper = recover(*args)
        gaps += joint + 1.e-10 < upper
    assert gaps > 0
    print(f"4000 states, {combinations:,} complete command tuples, {gaps} strict gaps")


def benchmark():
    rng = np.random.default_rng(67053)
    for n, width, height in ((24, 9, 8), (32, 12, 8), (32, 20, 16)):
        states = [instance(rng, n, width, height, active=1.) for _ in range(512)]
        answers = [recover(*s) for s in states]
        start = perf_counter()
        for _ in range(30):
            for s in states:
                recover(*s)
        usec = (perf_counter() - start) * 1.e6 / (30 * len(states))
        gaps = sum(a + 1.e-10 < b for a, b in answers)
        print(f"{n} vehicles on {width}x{height}, {usec:.2f} us/call, {gaps}/512 strict gaps")


if __name__ == "__main__":
    test_examples()
    test_random()
    if "--bench" in sys.argv:
        benchmark()
