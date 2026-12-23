"""Reconstruct the numerical tables and figure series from paired mission records."""
import csv
import json
from collections import defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np

POLICIES = {
    "SlotWide@Chain": "Joint service",
    "SlotOwn@Chain": "Independent",
    "SlotNow@Chain": "Current only",
    "Ponly@Chain": "Loss only",
    "PickupJoint@Chain": "Joint pickup time",
    "FlowQuota@Chain": "Flow",
    "Budget64@Chain": "ALNS-64",
    "FLocal@Chain": "FLocal",
    "Budget64@J": "ALNS-64 (J)",
    "FLocal@J": "FLocal (J)",
}
FOCUS = "SlotWide@Chain"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: format(x, ".12g") if isinstance(x, (float, np.floating)) else x
                        for k, x in row.items()})


@lru_cache(None)
def weights(m, n):
    rng = np.random.default_rng(20261222)
    sample = rng.integers(n, size=(20000, m, n)) + n * np.arange(m)[None, :, None]
    w = np.zeros((20000, m * n))
    np.add.at(w, (np.arange(20000)[:, None], sample.reshape(20000, -1)), 1 / (m * n))
    return w


def interval(delta):
    """The sampling unit is a replication within a map, with loads kept together."""
    a = np.asarray(delta)
    boot = weights(*a.shape) @ a.ravel()
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(delta=a.mean(), lo95=lo, hi95=hi)


def write_results(work, dest, root):
    src = work / "evidence"
    tables = src / "results"
    plans = json.loads((root / "replication" / "panels.json").read_text(encoding="utf-8"))
    raw, data = {}, {}
    original = {(x["panel"], x["id"]): float(x["B"]) for x in read(src / "original.csv")}
    safety = []
    for panel, plan in plans.items():
        runs = read(tables / f"Q1_{panel}.csv")
        assert len(runs) == plan["total"]
        if panel == "T02":
            runs += read(tables / "P1Q.csv")
        raw[panel] = runs
        index = defaultdict(dict)
        for row in runs:
            key = row["map"], int(row["rep"]), row["condition"]
            assert key not in index[row["arm"]]
            index[row["arm"]][key] = row
        keys = {(m, i, level) for m in plan["maps"] for i in range(plan["reps"]) for level in plan["levels"]}
        assert all(set(group) == keys for group in index.values())
        assert all(len({group[k]["input_sha"] for group in index.values()}) == 1 for k in keys)
        data[panel] = index
        minimum = min(float(q["min_robust"]) for q in runs)
        violations = sum(int(q["violations"]) for q in runs)
        assert minimum >= .75 and violations == 0 and all(q["verified"] == "1" for q in runs)
        safety.append(dict(panel=panel, inputs=len(keys), policy_runs=len(runs),
                           min_robust=minimum, violations=violations))
    save(dest, "safety", safety)

    def matrix(panel, arm, level=None, metric="B", before=False):
        p = plans[panel]
        cells = data[panel][arm]
        levels = [level] if level else p["levels"]

        def value(key):
            row = cells[key]
            if before:
                assert metric == "B"
                return original[panel, row["id"]]
            return float(row[metric])

        return np.array([[mean(value((m, i, l)) for l in levels)
                          for i in range(p["reps"])] for m in p["maps"]])

    main = read(work / "mains.csv")
    order = {p: i for i, p in enumerate(("R01", "W01", "T01", "T02", "C01"))}
    primary = []
    for d in sorted(main, key=lambda v: order[v["panel"]]):
        p, a, b = d["panel"], d["a"], d["b"]
        before = matrix(p, b, before=True) - matrix(p, a, before=True)
        record = next(x for x in read(tables / "main_Q1.csv") if
                      (x["panel"], x["method"], x["control_arm"]) == (p, a, b))
        assert abs(before.mean() - float(record["original"])) < 1e-9
        after = matrix(p, b) - matrix(p, a)
        assert abs(after.mean() - float(d["delta"])) < 1e-9
        primary.append(dict(panel=p, treatment=a, control=b, blocks=after.size, original=before.mean(),
                            corrected=after.mean(), lower=float(d["loFamily"]), upper=float(d["hiFamily"]),
                            wins=d["wins"], ties=d["ties"], losses=d["losses"]))
    assert len(primary) == 21
    save(dest, "table2_backlog", primary)

    # Table 3 averages mission-level rates. Table 4 pools counts of old orders.
    tail = {r["arm"]: r for r in read(tables / "tail_integer.csv")}
    operating, delays = [], []
    for arm, label in POLICIES.items():
        def avg(metric):
            return matrix("T02", arm, metric=metric).mean()
        operating.append(dict(policy=label, arm=arm, backlog=avg("B"),
                              gain_pct=100 * (1 - matrix("T02", FOCUS).mean() / avg("B")),
                              delivered=avg("all_done"), empty_moves=avg("empty_steps"),
                              long_pct=100 * avg("long_rate"), urgent_pct=100 * avg("p3_rate"),
                              response90=avg("p3_cap90")))
        row = tail[arm]
        assert int(row["early"]) == 14430
        counts = {k: int(row[k]) for k in ("any_old", "waiting", "empty", "loaded", "over")}
        assert counts["over"] == sum(counts[k] for k in ("waiting", "empty", "loaded"))
        delays.append(dict(policy=label, **counts, early=int(row["early"]),
                           over_pct=100 * counts["over"] / int(row["early"]), oldest=avg("oldest")))
    save(dest, "table3_fleet", operating)
    save(dest, "table4_delays", delays)

    replacements = {v["id"] for v in raw["R01"] if v["origin"] == "rerun"}
    pivots = [q for q in read(src / "pivotal.csv")
              if q["version"] == ("Q1" if q["id"] in replacements else "frozen")]
    assert len(pivots) == 45888
    mechanism, fig3 = [], []
    for a, b in plans["R01"]["primary"]:
        obs = [q for q in pivots if q["arm"] == a]
        changed = sum(int(q["changed"]) for q in obs)
        mechanism.append(dict(arm=a, eligible=len(obs), changed=changed,
                              changed_pct=100 * changed / len(obs),
                              positive_cost=sum(float(q["penalty"]) > 1e-8 for q in obs)))
        for level in plans["R01"]["levels"]:
            gain = matrix("R01", b, level) - matrix("R01", a, level)
            for m, values in zip(plans["R01"]["maps"], gain):
                fig3.append(dict(treatment=a, control=b, map=m, load=level, delta=values.mean()))
    assert sum(x["changed"] for x in mechanism) == 10727
    save(dest, "r01_decisions", mechanism)
    save(dest, "figure3_competition", fig3)
    fig4 = []
    for arm in ("SlotOwn@Chain", "Ponly@Chain", "Budget64@Chain", "FlowQuota@Chain", "PickupJoint@Chain"):
        for c in (3, 2, 1):
            for metric, scale in [("rate", 100), ("cap90", -1)]:
                key = f"p{c}_{metric}"
                gain = scale * (matrix("T02", FOCUS, metric=key) - matrix("T02", arm, metric=key))
                fig4.append(dict(control=arm, metric=key, **interval(gain)))
    save(dest, "figure4_priority", fig4)
    for p, filename in [("X02", "figure5_transfer"), ("L02", "long_horizon"), ("S02", "station_access")]:
        extra = []
        for level in plans[p]["levels"]:
            for arm in ["SlotOwn@Chain", "Budget64@Chain"]:
                f, c = matrix(p, FOCUS, level), matrix(p, arm, level)
                extra.append(dict(panel=p, condition=level, control=arm, pairs=c.size, focus_B=f.mean(),
                                  control_B=c.mean(), **interval(c - f),
                                  growth_per_100=100 * matrix(p, FOCUS, level, "growth").mean(),
                                  final_queue=matrix(p, FOCUS, level, "all_q_out").mean()))
        save(dest, filename, extra)

    checks = []
    for label, p, a, b, c, d, before in [
        ("Price with forecast weights", "T01", "Dispatch@Gate", "Unpriced@Gate", None, None, False),
        ("Price with equal weights", "T01", "Untimed@Gate", "UniformFree@Gate", None, None, False),
        ("Price by forecast weights", "T01", "Dispatch@Gate", "Unpriced@Gate", "Untimed@Gate", "UniformFree@Gate", False),
        ("Distance threshold", "T01", "Alternative@Gate", "Dispatch@Gate", None, None, False),
        ("Loss only", "T01", "Ponly@Gate", "Dispatch@Gate", None, None, False),
        ("ALNS movement before correction", "T02", "Budget64@Chain", "Budget64@Gate", None, None, True),
        ("ALNS movement", "T02", "Budget64@Chain", "Budget64@Gate", None, None, False),
        ("Joint service minus ALNS movement", "T02", FOCUS, "SlotWide@Gate", "Budget64@Chain", "Budget64@Gate", False),
    ]:
        gain = matrix(p, b, before=before) - matrix(p, a, before=before)
        if c:
            gain -= matrix(p, d) - matrix(p, c)
        checks.append(dict(panel=p, comparison=label, **interval(gain)))
    save(dest, "pricing_and_movement", checks)

    times = defaultdict(list)
    for row in read(src / "timing_steps.csv"):
        times[row["arm"]].append(float(row["dispatch_ms"]) + float(row["move_ms"]))
    timing = []
    for policy, samples in times.items():
        assert len(samples) == 5760
        timing.append(dict(policy=policy, steps=len(samples), median_ms=np.median(samples),
                           p99_ms=np.percentile(samples, 99), max_ms=max(samples)))
    save(dest, "serial_timing", timing)
    flow = read(src / "compact_replays.csv")
    assert len(flow) == 174 and all(x["same"] == x["all_assigned"] == "True" and
                                    x["sha"] == x["new"] for x in flow)
    worst = max(flow, key=lambda x: float(x["seconds_before"]))
    save(dest, "flow_check", [dict(replays=len(flow), identical=len(flow), slowest=worst["id"],
                                   original_seconds=float(worst["seconds_before"]))])
    audit = read(root / "results" / "integer_audit.csv")
    fields = ("missions", "applicable_dispatches", "shortfalls", "flagged",
              "changed_assignments", "changed_motion_commands", "changed_backlogs")
    assert len(audit) == 22
    assert [sum(int(d[f]) for d in audit) for f in fields] == [17676, 4316630, 224, 345, 225, 224, 178]
    print("Verified Tables 2–4, Figures 3–5, transfer, timing, safety and rounding audit.")
