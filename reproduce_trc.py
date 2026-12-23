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
    payload = b"".join(path.read_bytes() for path in sorted(DATA.glob("evidence.zip*")))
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
    print(f"Tables saved to {dest}")


def replay(work, panel, input_id, arm):
    from revision.policy import model
    from mechanism_review import execute
    from trc.io import put, get

    p = get(DATA / "panels.json")[panel]
    cell = "P1Q" if (panel, arm) == ("T02", "PickupJoint@Chain") else "Q1_" + panel
    table = work / "evidence" / "results" / (cell + ".csv")
    matching = [q for q in rows(table) if (q["input_id"], q["arm"]) == (input_id, arm)]
    if len(matching) != 1:
        raise ValueError("Specify one archived panel, input and policy combination")
    row = matching[0]
    seed = next(s for s in rows(work / "seeds" / (panel + ".csv")) if s["input_id"] == input_id)
    for tape, _ in execute.module(p["plan"]).tapes(p):
        token = "_".join([tape["map"], str(tape["rep"]), tape["condition"]])
        if token == input_id:
            break
    else:
        raise ValueError("Input absent from panel generator")
    src, raw = work / "input.json.gz", work / "raw.json.gz"
    reconstructed = put(src, tape)
    assert all(seed["hash_" + k] == v for k, v in tape["digests"].items())
    assert reconstructed == seed["sha"] == row["input_sha"], "Input checksum mismatch"
    r = get(src)
    with model(p, r, True):
        put(raw, execute.simulate(r, arm, p.get("plugins", [])))
        outcome = execute.score(r, get(raw), arm)
    assert outcome["command"] == row["command"], "Different flight commands"
    for k in ("B", "done", "q_out", "violations", "p1_done", "p2_done", "p3_done"):
        assert equivalent(outcome[k], row[k]), (k, outcome[k], row[k])
    print(panel, input_id, arm, "verified", {k: outcome[k] for k in
                                           ("B", "done", "violations", "command")})


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that the verification checks are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", nargs=3, metavar=("PANEL", "INPUT", "ARM"))
    opts = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(work)
        if opts.replay:
            replay(work, *opts.replay)
        else:
            statistics(work)


if __name__ == "__main__":
    main()
