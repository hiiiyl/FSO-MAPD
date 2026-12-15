"""Offline integrity checks and paired estimates from the archived runs. Requires NumPy and SciPy."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "engine"))
import gate_inputs
import goal_lock
import service_audit

if not __debug__:
    raise RuntimeError("Run without -O so verification checks remain active.")


def records(path):
    with gzip.open(path) as stream:
        yield from map(json.loads, stream)


def interval(d, m, alpha):
    # One row per batch x operating condition. Equal group weights.
    v = d.var(axis=1, ddof=1) / d.shape[1]
    df = v.sum()**2 / (v @ v / (d.shape[1] - 1))
    half = t.isf(alpha / (2 * m), df) * np.sqrt(v.sum()) / len(v)
    return np.array([d.mean() - half, d.mean() + half])


def gains(x, z, m):
    r = x.mean() / z.mean()
    def bound(q, i):
        return interval(x - q*z, m, 0.05/12)[i]
    return 100 * (np.array([brentq(bound, 0, r, args=(0,)), brentq(bound, r, 3, args=(1,))]) - 1)


def main():
    plan = goal_lock.verify(3)
    meta = gate_inputs.load_inputs(list(records(DATA / "round3_inputs.jsonl.gz")))
    rows = {}
    for tag in ("round3_a", "round3_b", "external_a", "external_b",
                "round3_ablation", "round3_literature", "round3_cross"):
        group = list(records(DATA / (tag + ".jsonl.gz")))
        gate_inputs.verify_rows(group, list(meta.values()))
        for r in group:
            if tag == "round3_cross":
                assert r["policy"] == "FLocal" and r["arm"] == "no_next"
                method = "FLocal+no_next"
            else:
                method = r["arm"]
            key = r["seed"], method
            assert key not in rows
            assert r["checks"] == r["n"]*(r["n"]-1)//2*r["h"]
            assert r["collision"] == r["charged"] == r["fallbacks"] == 0
            assert r["throughput"] == r["completed"]/r["h"]
            rows[key] = r
    assert len(meta) == 384 and len(rows) == 4352
    assert sum(r["checks"] for r in rows.values()) == 266342400
    seen = set()
    for row in csv.DictReader((DATA/"per_seed.csv").read_text().splitlines()):
        seed = int(row["seed"])
        key = seed, row.pop("method")
        assert key not in seen
        seen.add(key)
        assert row.pop("batch") == "ABC"[plan["starts"].index(meta[seed]["base"])]
        src = {**meta[seed], **rows[key]}
        assert all(str(src[k]) == v for k,v in row.items())
    assert seen == set(rows)
    print("Verified 384 paired missions, 4,352 runs and 266,342,400 separation checks.")
    seeds = sorted(meta)
    ab, c = seeds[:256], seeds[256:]
    baselines = plan["primary"] + plan["controls"][:4]
    variants = ["Fleet", *plan["controls"], *plan["mechanism"], "FLocal+no_next"]
    assert set(rows) == {(s,a) for s in ab for a in baselines} | {(s,a) for s in c for a in variants}

    def series(ids, name, field="throughput"):
        return np.array([rows[s, name][field] for s in ids]).reshape(-1,16)

    for ids, names, m, alpha in [(ab,baselines,6,.05/12),(c,variants[:-1],18,.05)]:
        x = series(ids,"Fleet")
        print("\nMissions",len(ids),"\nmethod, deliveries, rate, gain %, interval (absolute), W/T/L")
        for name in names:
            z = series(ids,name)
            print(name, series(ids,name,"completed").sum(), f"{z.mean():.5f}", end=" ")
            if name == "Fleet":
                print()
                continue
            d = x-z
            print(f"{100*(x.mean()/z.mean()-1):+.2f}", interval(d,m,alpha).round(5),
                  (d>0).sum(),(d==0).sum(),(d<0).sum())
            if name in plan["mechanism"]:
                for mode in ("citywide","district"):
                    subset = [s for s in c if meta[s]["mode"]==mode]
                    u,v = [series(subset,k) for k in ("Fleet",name)]
                    # Identical paired rates leave the Welch degrees of freedom undefined.
                    if np.array_equal(u, v):
                        print(" ", mode, "0.0 (all paired rates identical; interval undefined)")
                    else:
                        print(" ", mode, round(100*(u.mean()/v.mean()-1),2), interval(u-v,22,.05).round(5))

    for name in ("ALNS","Budget64"):
        x,z = [series(ab,k) for k in ("Fleet",name)]
        print("\nPlanned",name,"gain CI (%)",gains(x,z,2).round(2))
        for r in (1,1.05):
            print("r =",r,interval(x-r*z,2,.05/12).round(5))
        for field,m in [("base",4),("mode",4),("map_id",8),("n",4)]:
            for level in sorted({meta[s][field] for s in ab}):
                subset = [s for s in ab if meta[s][field]==level]
                u,v = [series(subset,k).reshape(16,-1) if field=="map_id" else series(subset,k)
                       for k in ("Fleet",name)]
                print(field,level,round(100*(u.mean()/v.mean()-1),2),gains(u,v,m).round(2))
        subset = [s for s in ab if meta[s]["map_id"]!=9403]
        u,v = [series(subset,k) for k in ("Fleet",name)]
        print("Without 9403",round(100*(u.mean()/v.mean()-1),2))
        def difference(field):
            return series(ab,"Fleet",field).sum()-series(ab,name,field).sum()
        net,late = difference("completed"),difference("late")
        print("Late / net",late,net,round(100*late/net,1),"%")
        assert (net,late)=={"ALNS":(2124,2058),"Budget64":(2141,2060)}[name]

    y00,y10,y01,y11 = [series(c,k) for k in ("FLocal+no_next","no_next","FLocal","Fleet")]
    for name,effect in [("assignment", (y10-y00+y11-y01)/2),
                        ("movement",(y01-y00+y11-y10)/2),("interaction", (y11-y10)-(y01-y00))]:
        print(name,round(effect.mean(),5),interval(effect,3,.05).round(5),
              Counter(np.sign(effect.round(12)).ravel()))

    stats = defaultdict(Counter)
    common = defaultdict(list)
    overlap = Counter()
    unique = set()
    for f in sorted((DATA/"orders").glob("*.gz")):
        for rec in records(f):
            s = rec["seed"]
            assert s not in unique
            unique.add(s)
            group = {k:{f:v for f,v in rows[s,k].items() if f!="latency"} for k in plan["primary"]}
            service_audit.verify_seed(rec,meta[s],group)
            by_arm = {}
            for k,data in rec["arms"].items():
                by_arm[k] = {a["key"]:a["delivered_at"] for a in data["assignments"] if a["delivered_at"] is not None}
                stats[k]["accepted"] += len(data["assignments"])
                stats[k]["accepted_long"] += sum(a["long_at_assignment"] for a in data["assignments"])
            for o in rec["orders"]:
                oid = o["key"]
                phase = "early" if o["release"] < meta[s]["h"]/2 else "late"
                done = [k for k in by_arm if oid in by_arm[k]]
                for k in ["released",*done]:
                    stats[k].update([phase, "long" if o["length"]>=rec["final_cutoff"] else "short",
                                     "priority"+str(o["priority"])])
                overlap[phase,"Fleet" in done,"ALNS" in done] += 1
                if "Fleet" in done:
                    for k in ("ALNS","Budget64"):
                        if k in done:
                            common[k].append(by_arm[k][oid]-by_arm["Fleet"][oid])
    assert unique == set(ab)
    for k, counts in stats.items():
        print(k,dict(counts))
    print("Overlap (phase,Fleet,ALNS-16)",dict(overlap))
    for k,diffs in common.items():
        print("Shared responses",k,round(np.mean(diffs),2),np.median(diffs))
    with gzip.open(DATA/"serial.json.gz") as f:
        traces = json.load(f)["traces"]
    assert len(traces)==56
    timings=defaultdict(list)
    for tr in traces:
        r=tr["row"]
        assert all(k=="latency" or r[k]==v for k,v in rows[r["seed"],r["arm"]].items())
        timings[r["arm"]].extend(tr["ms"])
    for k in baselines:
        ms=timings[k]
        assert len(ms)==1200
        def total(field):
            return series(ab,k,field).sum()
        rates=[series([s for s in ab if meta[s]["mode"]==mode],k).mean() for mode in ("district","citywide")]
        print(k,"district/citywide",np.round(rates,4),"early",total("completed")-total("late"),
              "late",total("late"),"priority",total("weighted_service"),
              "response",round(total("response_sum")/total("completed"),2),
              "ms",np.round([np.mean(ms),*np.percentile(ms,[50,95,100])],3))
    print("All archived input, result, order and timing checks passed.")


if __name__ == "__main__":
    main()