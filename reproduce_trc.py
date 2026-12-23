"""Reproduce the paired analyses or replay one synthetic flight scenario."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from io import BytesIO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "replication"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def unpack(out):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    payload = (DATA / "evidence.zip").read_bytes()
    if digest(payload) != manifest["sha256"]:
        raise ValueError("Incomplete or changed evidence archive")
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        assert sorted(archive.namelist()) == sorted(manifest["files"])
        for name, info in manifest["files"].items():
            dst = (out / name).resolve()
            assert dst.is_relative_to(out.resolve()) and dst.suffix == ".csv"
            content = archive.read(name)
            assert digest(content) == info["sha256"] and len(content) == info["bytes"], name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def equivalent(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10)
    except (ValueError, TypeError):
        return False


def statistics(work):
    subprocess.run([sys.executable, "-B", str(DATA / "verify_results.py"), str(work)],
                   cwd=work, check=True)
    dest = ROOT / "trc_runs" / "statistics"
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("mains.csv", "T02.csv"):
        a = list(rows(work / f))
        b = list(rows(work / "expected" / f))
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            assert x.keys() == y.keys()
            for field in x:
                assert equivalent(x[field], y[field]), (f, i, field, x[field], y[field])
        (dest / f).write_bytes((work / f).read_bytes())
        print(f"Verified {len(a)} rows in {f}")
    from replication.paper import write_results
    write_results(work, dest, ROOT)
    for snapshot in sorted((ROOT / "results").glob("*.csv")):
        if snapshot.name == "integer_audit.csv":
            # Section 5.4 uses the archived panel counts checked in write_results.
            continue
        current = list(rows(dest / snapshot.name))
        expected = list(rows(snapshot))
        assert len(current) == len(expected), snapshot
        for i, (x, y) in enumerate(zip(current, expected)):
            assert x.keys() == y.keys()
            for k in x:
                assert equivalent(x[k], y[k]), (snapshot.name, i, k, x[k], y[k])
    print(f"Tables saved to {dest}")


def simulate(work, p, tape, ref, *, original=False, compact=False):
    from revision.policy import model
    from mechanism_review import execute
    from trc.io import get, put
    from contextlib import nullcontext
    from unittest.mock import patch
    from mechanism_review import capacity, cohort
    from mechanism_review.compact import fast

    arm = ref["arm"]
    src, raw = work / "input.json.gz", work / "raw.json.gz"
    run = get(src)
    assert run["digests"] == tape["digests"]
    first = patch.object(capacity, "seats", fast) if compact else nullcontext()
    second = patch.object(cohort, "seats", fast) if compact else nullcontext()
    with model(p, run, not original), first, second:
        put(raw, execute.simulate(run, arm, p.get("plugins", [])))
        outcome = execute.score(run, get(raw), arm)
    assert outcome["command"] == ref["command"], "Different flight commands"
    for k in ("B", "done", "q_out", "violations", "p1_done", "p2_done", "p3_done"):
        if k in ref:
            assert equivalent(outcome[k], ref[k]), (k, outcome[k], ref[k])
    print(p["key"], ref["input_id"], arm, "verified",
          {k: outcome[k] for k in ("B", "done", "violations", "command")}, flush=True)


def replay(work, opts):
    from mechanism_review import execute
    from trc.io import get, put

    plans = get(DATA / "panels.json")
    execute.engine.start()
    inputs = 0
    runs = 0
    for key, p in plans.items():
        if opts.replay and key != opts.replay[0] or opts.panel and key != opts.panel:
            continue
        seeds = {s["input_id"]: s for s in rows(work / "seeds" / (key + ".csv"))}
        results = work / "evidence" / "results"
        records = list(rows(results / f"Q1_{key}.csv"))
        if key == "T02" and not opts.original:
            records.extend(rows(results / "P1Q.csv"))
        if opts.original:
            source = {d["id"]: d for d in rows(work / "evidence" / "original.csv") if d["panel"] == key}
            records = [dict(input_id=d["input_id"], input_sha=d["input_sha"], arm=d["arm"],
                            **source[d["id"]]) for d in records]
        observed = set()
        for tape, _ in execute.module(p["plan"]).tapes(p):
            token = "_".join([tape["map"], str(tape["rep"]), tape["condition"]])
            if opts.replay and token != opts.replay[1]:
                continue
            assert token not in observed
            observed.add(token)
            seed = seeds[token]
            assert all(seed["hash_" + k] == v for k, v in tape["digests"].items())
            digest = put(work / "input.json.gz", tape)
            assert digest == seed["sha"], (key, token, "Input checksum mismatch")
            choices = [d for d in records if d["input_id"] == token]
            assert choices and all(d["input_sha"] == digest for d in choices)
            inputs += 1
            if opts.check_inputs:
                continue
            for ref in choices:
                if opts.replay and ref["arm"] != opts.replay[2]:
                    continue
                simulate(work, p, tape, ref, original=opts.original, compact=opts.compact)
                runs += 1
            if opts.replay:
                break
        if not opts.replay:
            assert observed == seeds.keys()
            print(key, len(observed), "verified inputs", flush=True)
    if opts.replay and runs != 1 or opts.panel and not runs:
        raise ValueError("No matching archived combination of panel, input and policy")
    print("Input checks:", inputs, "simulation checks:", runs)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that verification remains enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--replay", nargs=3, metavar=("PANEL", "INPUT", "ARM"))
    action.add_argument("--panel", help="Run and verify every recorded policy in one panel")
    action.add_argument("--check-inputs", action="store_true", help="Regenerate every input")
    action.add_argument("--theory", action="store_true", help="Run the enumeration checks")
    parser.add_argument("--original", action="store_true", help="Use the pre-correction counts")
    parser.add_argument("--compact", action="store_true", help="Use the flow solver without forecast rows")
    opts = parser.parse_args()
    if (opts.original or opts.compact) and not (opts.replay or opts.panel):
        parser.error("--original and --compact require --panel or --replay")
    if opts.theory:
        for cmd in (["-m", "mechanism_review.test_omission"], ["tests/check_corollary.py"],
                    ["tests/check_decomposition.py"]):
            subprocess.run([sys.executable, "-B", *cmd], cwd=ROOT, check=True)
        return
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(work)
        if opts.replay or opts.check_inputs or opts.panel:
            replay(work, opts)
        else:
            statistics(work)


if __name__ == "__main__":
    main()
