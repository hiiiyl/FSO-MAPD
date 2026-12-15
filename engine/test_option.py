"""Single-process equality test for nominal independent-opportunity scoring."""
from test_affect import sample, legal, timed, np, improve
from option_fast import option_improve


def check(state):
    baseline = improve(state[0].copy(), *state[1:])
    result = option_improve(state[0].copy(), *state[1:])
    assert np.array_equal(baseline[0], result[0]), (baseline, result)
    assert baseline[1:] == result[1:], (baseline, result)
    assert legal(result[0], *state[1:5])
    return result[3]


def test_option():
    rng = np.random.default_rng(281204)
    dims = [(1, 3, 3), (5, 4, 4), (12, 8, 6), (24, 9, 8),
            (24, 15, 16), (32, 12, 8), (32, 20, 16)]
    count = 0
    for k in range(420):
        state = sample(rng, *dims[k % len(dims)], s=1, mode=2,
                       walls=k % 3 == 0, ties=k % 5 == 0)
        count += check(state)
    for n in (48, 64, 96):
        count += check(sample(rng, n, 18, 16, s=1, mode=2))
    print(f"423 nominal sweeps, {count:,} evaluations, exact equality")
    for mode, s in ((0, 1), (1, 1), (2, 3), (2, 4)):
        check(sample(rng, 24, 9, 8, s=s, mode=mode))
    state = sample(rng, 24, 9, 8, s=1, mode=2)
    state[6][0, 0, 0] = False
    check(state)
    print("5 fallback cases, exact equality")


def benchmark():
    rng = np.random.default_rng(281205)
    for n, w, h in [(24, 9, 8), (24, 15, 16), (32, 12, 8), (32, 20, 16)]:
        states = [sample(rng, n, w, h, s=1, mode=2) for _ in range(32)]
        counts = [check(s) for s in states]
        times = {improve: [], option_improve: []}
        for k in range(5):
            methods = [improve, option_improve]
            if k % 2:
                methods.reverse()
            for method in methods:
                times[method].append(timed(method, states))
        old, new = [np.median(times[m]) for m in (improve, option_improve)]
        print(f"{n} on {w}x{h}, {np.mean(counts):.1f} evaluations, "
              f"{old:.3f} -> {new:.3f} ms, {old / new:.2f}x")


if __name__ == "__main__":
    import sys
    test_option()
    if "--bench" in sys.argv:
        benchmark()
