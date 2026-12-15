"""Run full-city literature controls and motion ablations on batch.py seeds.

Example: py -3.10 context_arms.py context --policy YLock --base 86000000 --jobs 4
The optional 'full' control is recorded with the policy name, as in batch.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import batch  # sets up src and the single-threaded numerical libraries
import experiment


ARMS = ('flow', 'mca', 'pibt', 'hindrance', 'no_next', 'no_search', 'I')


def start():
    os.environ['Q_VAC'] = '1'
    os.environ['QUICK'] = '1'
    batch.start()
    import fast_mca
    fast_mca.install()


def task(args):
    base, c, j, policy, arms = args
    cls = batch.alloc(policy)
    names = ['LHistory' if arm == 'full' else arm for arm in arms]
    # A city key outside experiment's fixed batches dispatches to region() and
    # execute(), including simulator.audit_row and the original digest format.
    # The two literature dispatchers set their own Demand inside execute().
    with patch.dict(experiment.BASE, {'context_c': base}), \
            patch.object(experiment.local, 'LHistory', cls):
        rows = experiment.work(('context_c', c, j, names))
    for row, arm in zip(rows, arms, strict=True):
        row.update(arm=policy if arm == 'full' else arm, base=base, policy=policy)
    return rows


def register(row, policy, done, inputs):
    """Check new and resumed rows, including pairing across separate invocations."""
    c, j, seed = row['c'], row['j'], row['seed']
    n, h = (24, 120) if c < 4 else (32, 180)
    key = seed, row['arm']
    if (row['policy'] != policy or row['arm'] not in (*ARMS, policy)
            or row['layout'] != 'city' or not (0 <= c < 8 and 0 <= j < 16)
            or seed != row['base'] + 100*c + j or (row['n'], row['h']) != (n, h)
            or row['checks'] != n*(n-1)//2*h or row['collision'] or row['charged']
            or row['fallbacks'] or abs(row['throughput'] - row['completed']/h) > 1e-12
            or any(len(bytes.fromhex(row[k])) != 32 for k in ('tape', 'inputs', 'mask', 'cmd'))):
        raise ValueError(f'invalid row or policy mismatch: {key}')
    if key in done:
        raise ValueError(f'duplicate row: {key}')
    pair = tuple(row[k] for k in ('base', 'c', 'j', 'tape', 'mask', 'inputs', 'released', 'planner'))
    if inputs.setdefault(seed, pair) != pair:
        raise ValueError(f'unpaired inputs: {key}')
    done.add(key)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', help='JSONL stem under results/')
    cli.add_argument('arms', nargs='*', help='default: ' + ' '.join(ARMS) + ' (optional: full)')
    cli.add_argument('--policy', required=True)
    cli.add_argument('--base', type=int, default=85000000)
    cli.add_argument('--jobs', type=int, default=8)
    cli.add_argument('--serial', action='store_true')
    cli.add_argument('--c', default=','.join(map(str, range(8))))
    cli.add_argument('--j', default=','.join(map(str, range(16))))
    args = cli.parse_args()
    if not args.out or Path(args.out).name != args.out or args.jobs < 1:
        cli.error('provide an output stem and a positive worker count')
    arms = tuple(dict.fromkeys(args.arms or ARMS))
    if set(arms) - {*ARMS, 'full'} or args.policy in (*ARMS, 'full'):
        cli.error('invalid arm or policy')
    cs = tuple(dict.fromkeys(map(int, args.c.split(','))))
    js = tuple(dict.fromkeys(map(int, args.j.split(','))))
    if not set(cs) <= set(range(8)) or not set(js) <= set(range(16)):
        cli.error('c must be 0..7 and j must be 0..15')
    batch.analysis.verify()
    path = batch.R / (args.out + '.jsonl')
    done, inputs = set(), {}
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                register(json.loads(line), args.policy, done, inputs)
    tasks = []
    for j in js:
        for c in cs:
            seed = args.base + 100*c + j
            remaining = [a for a in arms if (seed, args.policy if a == 'full' else a) not in done]
            if remaining:
                tasks.append((args.base, c, j, args.policy, remaining))
    print(args.out, args.policy, args.base, len(tasks), arms, flush=True)
    if not tasks:
        return
    started = time.perf_counter()
    path.parent.mkdir(exist_ok=True)
    with ExitStack() as stack:
        out = stack.enter_context(path.open('a', encoding='utf-8'))
        if args.serial or args.jobs == 1:
            start()
            groups = map(task, tasks)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(args.jobs, initializer=start))
            futures = [pool.submit(task, t) for t in tasks]
            groups = (f.result() for f in as_completed(futures))
        for i, rows in enumerate(groups, 1):
            for row in rows:
                register(row, args.policy, done, inputs)
                out.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            out.flush()
            if i <= 2 or i % 8 == 0 or i == len(tasks):
                print(args.out, i, len(tasks), round(time.perf_counter() - started, 1), flush=True)


if __name__ == '__main__':
    main()
