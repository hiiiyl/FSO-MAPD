"""Rebuild the three evaluation batches without writing into the reference or data directories."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def compare(path, limit=None):
    def table(lines):
        rows = {}
        for row in map(json.loads, lines):
            row.pop("latency", None)
            key = row["seed"], row.get("arm", "")
            assert key not in rows, key
            rows[key] = row
        return rows
    with gzip.open(DATA / (path.name + ".gz")) as stream:
        ref = table(stream)
    new = table(path.read_bytes().splitlines())
    assert len(new) == (limit or len(ref))
    for key, row in new.items():
        assert ref[key] == row, (key, [k for k in row if ref[key].get(k) != row[k]])
    print("Verified", len(new), path.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--reference", type=Path, default=ROOT / "simulator",
                   help="Optional path to an identical simulator snapshot (default: bundled copy)")
    m = p.add_mutually_exclusive_group(required=True)
    for name in ("smoke", "full", "structure"):
        m.add_argument("--" + name, action="store_true")
    p.add_argument("--with-audits", action="store_true", help="Also rerun order-level and serial timing studies with --full")
    opts = p.parse_args()
    if not __debug__ or opts.jobs < 1 or (opts.with_audits and not opts.full):
        p.error("Use positive jobs, normal Python assertions and --with-audits only with --full")
    reference = opts.reference.resolve()
    manifest = json.loads((ROOT / "engine/src/reference_manifest.json").read_bytes())
    for name, expected in manifest["blobs"].items():
        if not name.startswith("experiments/simulator/"):
            continue
        path = reference / name
        if not path.is_file():
            p.error(f"Missing simulator input: {path}")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        header = f"blob {len(data)}\0".encode()
        if hashlib.sha1(header + data).hexdigest() != expected:
            p.error(f"Simulator input differs from the archived experiment: {path}")
    work = ROOT / "replays"
    work.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=work))
    engine = out / "engine"
    shutil.copytree(ROOT / "engine", engine, ignore=shutil.ignore_patterns("__pycache__", "results"))
    results = engine / "results"
    results.mkdir()
    print("Output", out, flush=True)
    env = dict(os.environ, RCSR_REFERENCE=str(reference), Q_VAC="1", QUICK="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               NUMBA_CACHE_DIR=str(out / "cache"), PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    def run(*args):
        subprocess.run([sys.executable, "-B", *map(str, args)], check=True, env=env, cwd=engine)
    run("goal_lock.py", "verify", 3)
    if opts.structure:
        run("check_structure.py", "--save")
        return
    plan = json.loads((engine / "round3.json").read_bytes())
    a, b, c = plan["starts"]
    fleet = plan["policy"]
    if opts.full:
        run("gate_inputs.py", "--base", a, b, c, "--dest", results / "round3_inputs.jsonl")
        compare(results / "round3_inputs.jsonl")
    for name, base, policy, arms in [
        ("round3_a", a, None, plan["primary"]),
        ("external_a", a, fleet, plan["controls"][:4]),
        ("round3_b", b, None, plan["primary"]),
        ("external_b", b, fleet, plan["controls"][:4]),
        ("round3_ablation", c, None, [fleet, *plan["mechanism"]]),
        ("round3_literature", c, fleet, plan["controls"]),
        ("round3_cross", c, "FLocal", ["no_next"]),
    ]:
        cmd = ["context_arms.py", name, *arms, "--policy", policy] if policy else ["batch.py", name, *arms]
        if opts.smoke:
            cmd.extend(["--j", "1", "--c", "2", "--serial"])
        run(*cmd, "--base", base, "--jobs", opts.jobs)
        compare(results / (name + ".jsonl"), len(arms) if opts.smoke else None)
    if opts.with_audits:
        run("service_audit.py", "--jobs", opts.jobs)
        archived = {}
        for f in sorted((DATA / "orders").glob("*.gz")):
            with gzip.open(f) as stream:
                archived.update({r["seed"]:r for r in map(json.loads, stream)})
        rebuilt = {r["seed"]:r for r in map(json.loads,(results/"round3_service.jsonl").read_bytes().splitlines())}
        assert rebuilt == archived
        run("timed_replay.py")
    print("All requested simulation checks passed.")


if __name__ == "__main__":
    main()