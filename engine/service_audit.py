"""Paired service audit. Run from this directory with Python 3.10.

    py -3.10 -B service_audit.py --smoke
    py -3.10 -B service_audit.py --jobs 10
    py -3.10 -B service_audit.py --check

One JSONL record per seed. In each record orders contain all published
pickup keys, while arms[name].assignments contains only the assigned subset.
The unique join is (seed, key). In workload.Demand, the delivery key is key+1.
Null pickup/delivery timestamps mean the stage had not finished by the horizon.

--check needs only the standard library, the lock, inputs, original A/B rows
and the supplemental JSONL. It verifies recorded labels, assignment counts and
deadlines, but does not reconstruct trajectories or solve paths on the map.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
ROUND = 3
PREFIX = f'round{ROUND}'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def records(path, live=False):
    with path.open('rb') as stream:
        for line in stream:
            if live and not line.endswith(b'\n'):
                break
            yield json.loads(line)


def sources(smoke):
    lock = json.loads((ROOT/f'{PREFIX}.json').read_bytes())
    arms = lock['primary']
    bases = lock['starts'][:2]
    require(arms == [lock['policy'],'ALNS','Budget64'] and len(set(arms)) == 3,
            'Unexpected primary arms')
    manifest = {}
    for r in records(RESULTS/f'{PREFIX}_inputs.jsonl'):
        if r['base'] not in bases:
            continue
        s = r['seed']
        require(s not in manifest and s == r['base'] + 100*r['c'] + r['j'] and
                0 <= r['c'] < 8 and 0 <= r['j'] < 16 and r['layout'] == 'city',
                f'Unexpected input {s}')
        require(digest({k:v for k,v in r.items() if k != 'record_sha256'}) == r['record_sha256'],
                f'Input record digest {s}')
        manifest[s] = r
    require(len(manifest) == 256, 'Incomplete A/B input manifest')
    runs = defaultdict(dict)
    for letter, base in zip('ab', bases):
        path = RESULTS/f'{PREFIX}_{letter}.jsonl'
        if smoke and not path.exists():
            continue
        for row in records(path, live=smoke):
            s, name = row['seed'], row['arm']
            require(s in manifest and row['base'] == base and name in arms and name not in runs[s],
                    f'Unexpected or duplicate primary row {s} {name}')
            for key in ('base','c','j','layout','n','h','planner','tape','mask','inputs','released'):
                require(row[key] == manifest[s][key], f'Unpaired input {s} {name} {key}')
            require(row['checks'] == math.comb(row['n'],2)*row['h'] and
                    row['collision'] == row['fallbacks'] == row['charged'] == 0, f'Audit {s} {name}')
            row.pop('latency')
            runs[s][name] = row
    if smoke:
        ready = [s for s,group in runs.items() if set(group) == set(arms)]
        require(ready, 'No seed has all three original rows yet')
        # Prefer a non-delayed, higher-volume task, independent of arm performance.
        s = min(ready, key=lambda key:(manifest[key]['delay'], -manifest[key]['released'], key))
        return arms, {s:manifest[s]}, {s:runs[s]}
    require(set(runs) == set(manifest) and all(set(v) == set(arms) for v in runs.values()),
            'Wait for all 768 original primary records before the full service audit')
    return arms, manifest, dict(runs)


def start_worker():
    for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(QUICK='1', Q_VAC='1')
    import batch
    batch.start()


def order_table(demand, network):
    """After execution, price every release with the public radius-one graph."""
    out = []
    for k, job in sorted(demand.descriptions.items()):
        if k % 2:
            continue
        require(k == job.key == 2*len(out) and job.drop is not None, 'Invalid order identity')
        x,y = job.point
        dist = network.distances_to(job.drop)
        h,w = network.mask.shape
        length = min(int(dist[v,u]) for u,v in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
                     if 0 <= u < w and 0 <= v < h and not network.mask[v,u])
        out.append(dict(key=k, release=job.release, pickup=job.point, drop=job.drop,
                        priority=job.priority, length=length))
    return out


def trace(demand, observed, quotas):
    """Follow two native TargetRecord keys, including unfinished assignments."""
    ledger = dict(demand.pool.active)
    for job in demand.pool.completed:
        require(job.target_id not in ledger, f'Duplicate target {job.target_id}')
        ledger[job.target_id] = job
    require(set(ledger) == set(demand.descriptions), 'Incomplete target ledger')
    assignments = []
    for k, target in sorted(ledger.items()):
        if k % 2:
            require(k-1 in ledger and ledger[k-1].completion_step is not None, f'Orphan drop {k}')
            continue
        if target.assignment_step is None:
            require(k not in observed and target.completion_step is None, f'Unassigned pickup {k}')
            continue
        tick, uav, eligible, length = observed[k]
        require(tick == target.assignment_step and uav == target.assigned_uav,
                f'Assignment identity {k}')
        delivery = ledger.get(k+1)
        pickup_at = target.completion_step
        require((delivery is not None) == (pickup_at is not None), f'Pickup transition {k}')
        if delivery is not None:
            require(delivery.assigned_uav == uav and delivery.assignment_step == pickup_at and
                    delivery.position == demand.descriptions[k].drop, f'Sticky delivery {k}')
        delivered_at = None if delivery is None else delivery.completion_step
        assignments.append(dict(key=k, uav=int(uav), assigned_at=tick, long_at_assignment=eligible,
                                pickup_at=pickup_at, delivered_at=delivered_at, length=length,
                                loaded_distance=None if delivered_at is None else float(delivery.path_length)))
    require(len(assignments) == len(observed), 'Unmatched assignment')
    return dict(assignments=assignments, quotas=quotas)


def replay_one(original):
    """Observe dispatch *after* the production method returns. No policy inputs are changed."""
    import batch
    from dispatch import FleetDemand
    original_dispatch = FleetDemand.dispatch
    captured = {}

    def observed_dispatch(demand, positions, tick):
        view = original_dispatch(demand, positions, tick)
        _, seen, quotas = captured.setdefault(id(demand), (demand, {}, []))
        fresh = []
        for agent, k in demand.assignments.items():
            if k % 2 == 0 and demand.pool.active[k].assignment_step == tick:
                require(k not in seen, f'Reassigned order {k}')
                job = demand.descriptions[k]
                allocator = demand.allocator
                length = int(allocator.work[job.point, job.drop])
                seen[k] = (tick, int(agent), k in allocator.eligible, length)
                fresh.append(k)
        if fresh:
            quotas.append([tick, int(demand.allocator.required)])
        return view

    args = original['base'], original['c'], original['j'], [original['arm']]
    with patch.object(FleetDemand, 'dispatch', observed_dispatch):
        row, = batch.task(args)
    row.pop('latency')
    if encode(row) != encode(original):
        diff = [k for k in set(row)|set(original)
                if k not in row or k not in original or encode(row[k]) != encode(original[k])]
        raise ValueError((original['seed'],original['arm'],'rerun mismatch',diff))
    require(len(captured) == 2, 'Expected one execution and one audit replay')
    live, replay = captured.values()
    detail = trace(*live)
    require(detail == trace(*replay), 'Assignment or delivery differs in independent replay')
    detail['run'] = row
    return live[0], detail


def replay_seed(task):
    import batch
    seed, names, group = task
    captures = [replay_one(group[name]) for name in names]
    # All arms and independent replays have terminated before these computations.
    network = batch.cr.Network(captures[0][0].inputs.net.mask)
    orders = order_table(captures[0][0], network)
    for demand, _ in captures[1:]:
        require(order_table(demand, network) == orders, f'Different releases {seed}')
    threshold = sorted(r['length'] for r in orders)[(3*len(orders)+3)//4 - 1]
    rec = dict(seed=seed, orders=orders, final_cutoff=threshold,
               arms={name:data for name,(_,data) in zip(names,captures)})
    rec['sha256'] = digest(rec)
    return rec


def verify_seed(rec, ref, group):
    s = ref['seed']
    require(rec['seed'] == s and set(rec['arms']) == set(group), f'Record keys {s}')
    require(digest({k:v for k,v in rec.items() if k != 'sha256'}) == rec['sha256'],
            f'Detail digest {s}')
    h, n = ref['h'], ref['n']
    orders = rec['orders']
    require(len(orders) == ref['released'], f'Order count {s}')
    waves = [[] for _ in range(h)]
    by_time = defaultdict(list)
    for i, o in enumerate(orders):
        tick = o['release']
        require(o['key'] == 2*i and 0 <= tick < h and o['priority'] in (1,2,3) and
                o['length'] > 0 and (not i or tick >= orders[i-1]['release']), f'Order index {s}')
        waves[tick].append([o['pickup'], o['drop'], o['priority']])
        by_time[tick].append(o['length'])
    require(digest(waves) == ref['orders_sha256'], f'Published order stream {s}')
    # The quota is computed from all releases to date, including ties. Its
    # rank may move in either direction between two assignment epochs.
    levels = []
    history = []
    for tick in range(h):
        if tick in by_time:
            history.extend(by_time[tick])
            history.sort()
            cutoff = history[(3*len(history)+3)//4 - 1]
            long = sum(d >= cutoff for d in history)
        levels.append((cutoff, len(history), long))
    require(cutoff == rec['final_cutoff'], f'Final threshold {s}')
    for name, data in rec['arms'].items():
        original = group[name]
        require(encode(data['run']) == encode(original), f'Original result differs {s} {name}')
        validate_arm(s, name, orders, data, original, levels, h, n)


def validate_arm(s, name, orders, data, original, levels, h, n):
    tag = f'{s} {name}'
    by_tick = defaultdict(list)
    seen = set()
    finished = []
    for a in data['assignments']:
        k, t = a['key'], a['assigned_at']
        require(k not in seen and k % 2 == 0 and 0 <= k//2 < len(orders), f'Assignment key {tag}')
        seen.add(k)
        o = orders[k//2]
        pick, end = a['pickup_at'], a['delivered_at']
        require(o['release'] <= t < h and o['length'] == a['length'] and 0 <= a['uav'] < n,
                f'Invalid assignment {tag} {k}')
        require(a['long_at_assignment'] is (o['length'] >= levels[t][0]), f'Long status {tag} {k}')
        require(pick is None or t < pick <= h, f'Pickup time {tag} {k}')
        if end is not None:
            require(pick is not None and pick < end <= h and a['loaded_distance'] > 0,
                    f'Delivery time {tag} {k}')
            finished.append((end, o['release'], o['priority'], a['loaded_distance']))
        else:
            require(a['loaded_distance'] is None, f'Unfinished delivery {tag} {k}')
        by_tick[t].append(a)
    # Recompute full assignment and each required quota using only commitments
    # already admitted and orders released by this tick, reclassified at today's cutoff.
    available = [0]*n
    assigned = Counter()
    quotas = []
    for t,(cut, released, population_long) in enumerate(levels):
        previous = sum(assigned.values())
        slots = min(sum(x <= t for x in available), released-previous)
        rows = by_tick.get(t, ())
        require(len(rows) == slots, f'Unfilled or excess assignment {tag} tick {t}')
        if not rows:
            continue
        already = sum(v for d,v in assigned.items() if d >= cut)
        target = math.floor((previous+slots)*(population_long/released)+.5)
        needed = max(0, min(slots, population_long-already, target-already))
        require(sum(a['long_at_assignment'] for a in rows) >= needed, f'Quota {tag} tick {t}')
        quotas.append([t,needed])
        for a in rows:
            i = a['uav']
            require(available[i] <= t, f'Overlapping assignments {tag} tick {t}')
            available[i] = a['delivered_at'] if a['delivered_at'] is not None else h+1
            assigned[a['length']] += 1
    allocations = data['assignments']
    alloc = [len(allocations), sum(a['long_at_assignment'] for a in allocations),
             sum(q for _,q in quotas), sum(len(v)>1 for v in by_tick.values()),
             sum(a['length'] for a in allocations)]
    require(data['quotas'] == quotas and alloc == original['alloc'] and len(quotas) == original['count'],
            f'Assignment totals {tag}')
    require(len(finished) == original['completed'] and len(finished)/h == original['throughput'] and
            sum(r >= h//2 for _,r,_,_ in finished) == original['late'] and
            sum(p for _,_,p,_ in finished) == original['weighted_service'] and
            sum(t-r for t,r,_,_ in finished) == original['response_sum'], f'Service totals {tag}')
    require(abs(math.fsum(d for _,_,_,d in finished)-original['task_distance_sum']) < 1e-8 and
            abs(math.fsum((1+.1*(p-1))*(1-.5*(t-r)/h) for t,r,p,_ in finished)
                - original['mission_return']) < 1e-8, f'Distance or reward {tag}')


def generate(path, arms, refs, runs, jobs):
    import goal_lock
    goal_lock.verify(ROUND)
    done = set()
    if path.exists():
        for rec in records(path):
            s = rec['seed']
            require(s in refs and s not in done, f'Existing duplicate or unexpected record {s}')
            verify_seed(rec, refs[s], runs[s])
            done.add(s)
    tasks = [(s, arms, runs[s]) for s in sorted(refs) if s not in done]
    if not tasks:
        return
    start = perf_counter()
    print('Service audit, remaining seeds', len(tasks), 'workers', min(len(tasks), jobs), flush=True)
    with path.open('ab') as out, ProcessPoolExecutor(max_workers=min(jobs,len(tasks)),
                                                       initializer=start_worker) as pool:
        futures = {pool.submit(replay_seed, task) for task in tasks}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                rec = future.result()
                futures.remove(future)
                s = rec['seed']
                verify_seed(rec, refs[s], runs[s])
                out.write(encode(rec)+b'\n')
                out.flush()
                if i == 1 or i % 8 == 0 or i == len(tasks):
                    print(i, '/', len(tasks), 'latest seed', s, 'seconds',
                          round(perf_counter()-start,1), flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    goal_lock.verify(ROUND)


def summarize(path, dest, arms, refs, runs):
    seen = set()
    denominator = Counter()
    served = {a:Counter() for a in arms}
    dynamic = {a:Counter() for a in arms}
    for rec in records(path):
        s = rec['seed']
        require(s in refs and s not in seen, f'Duplicate or unexpected stored seed {s}')
        verify_seed(rec, refs[s], runs[s])
        seen.add(s)
        lookup = {name:{a['key']:a for a in data['assignments']}
                  for name,data in rec['arms'].items()}
        mode = '片区集中' if refs[s]['mode']=='district' else '全城分散'
        for o in rec['orders']:
            category = '长单' if o['length'] >= rec['final_cutoff'] else '短单'
            labels = ('全部订单', category, f"优先级 {o['priority']}", mode+' · '+category)
            denominator.update(labels)
            for arm in arms:
                a = lookup[arm].get(o['key'])
                if a is None:
                    continue
                at_dispatch = '长单' if a['long_at_assignment'] else '短单'
                dynamic[arm][at_dispatch] += 1
                if a['delivered_at'] is not None:
                    served[arm].update(labels)
                    dynamic[arm][at_dispatch+'送达'] += 1
    require(seen == set(refs), f'Incomplete detail, {len(seen)}/{len(refs)} tasks')
    names = dict(zip(arms, [arms[0], 'ALNS-16', 'ALNS-64']))
    def share(a, b):
        return f'{a/b:.2%}' if b else '—'
    def cell(a, b):
        return f'{a:,}（{share(a,b)}）'
    doc = [f'# 第 {ROUND} 轮 · 长单和优先级服务审计', '',
           f"对 {len(seen)} 个城市任务的 {len(seen)*len(arms)} 条原始运行逐条复跑。"
           "除计时外，所有保存字段均与原结果一致。原执行与独立重放中的订单编号、派单资格及取送时间逐单相符。"
           "本页是服务构成的事后描述，不改变主实验判定。", '',
           '## 使用共同门槛的送达率', '',
           '每个任务独立汇总所有已发布订单，按名义载货步数由短到长排序。取第 ⌈0.75N⌉ 个值为门槛，'
           '长度达到或超过门槛的订单全部归为长单，包含并列。长度按取货服务区至送达服务区的最短合法步数计算。'
           '三种方法共用相同的订单和最终门槛。最终门槛在任务运行结束后计算，不进入派单。', '',
           '各列给出截止时已送达的订单量，括号内为占同组发布量的比例。分母包含未派和已派未送达订单。'
           '按订单数汇总，未对任务等权。优先级分组和部署分组与长短单分组有交叉。', '',
           '| 订单分组 | 发布量 | ' + ' | '.join(names.values()) + ' |', '|---|---:|---:|---:|---:|']
    for group in ('全部订单','长单','短单','优先级 1','优先级 2','优先级 3',
                  '片区集中 · 长单','片区集中 · 短单','全城分散 · 长单','全城分散 · 短单'):
        n = denominator[group]
        doc.append(f'| {group} | {n:,} | ' + ' | '.join(cell(served[a][group],n) for a in arms) + ' |')
    doc += ['', '## 派单当时的长单资格', '',
            '每次派单只看当时已经发布的订单。记录派单时的长单资格，并按当时的累计发布长度重新计算门槛及所需长单数。'
            '所有分派回合均满足满派和长单下限。后续门槛变化不会追溯修改表内标签。', '',
            '| 方法 | 已派订单 | 其中长单（占已派） | 已送达长单（占已派长单） | 长单占全部送达 | 已送达短单（占已派短单） |',
            '|---|---:|---:|---:|---:|---:|']
    for arm in arms:
        count = dynamic[arm]
        l, b, dl, db = (count[k] for k in ('长单','短单','长单送达','短单送达'))
        require(dl+db == served[arm]['全部订单'], f'Delivery reconciliation {arm}')
        doc.append(f'| {names[arm]} | {l+b:,} | {cell(l,l+b)} | {cell(dl,l)} | '
                   f'{share(dl,dl+db)} | {cell(db,b)} |')
    doc += ['', '长单下限约束的是派单。不同方法可能在不同时间接下同一笔订单，派单时的资格也可能不同。'
            '比较同一组发布订单的服务覆盖时，应使用第一张表。临近截止时发布的订单可用服务时间较短，'
            '这些比例不能单独证明服务公平性。', '',
            f'[逐单明细](results/{PREFIX}_service.jsonl)每行对应一个种子。订单主键为种子和偶数取货键，'
            '送达记录沿用同一订单的取货键加一。空送达时间表示截至任务终点尚未完成。', '']
    dest.write_text('\n'.join(doc), encoding='utf-8')
    print('Verified', len(seen), 'seeds,', len(seen)*len(arms), 'runs,',
          denominator['全部订单'], 'released orders per arm')
    print('Final long-order cohort', denominator['长单'], {a:served[a]['长单'] for a in arms})
    print('Long at assignment', {a:(dynamic[a]['长单'],dynamic[a]['长单送达']) for a in arms})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--jobs', type=int, default=10)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Offline verification and Markdown only')
    mode.add_argument('--smoke', action='store_true', help='One complete seed in a temporary directory')
    args = cli.parse_args()
    if args.jobs < 1 or (not args.check and not __debug__):
        cli.error('Use positive jobs and enable simulator assertions')
    arms, refs, runs = sources(args.smoke)
    if args.smoke:
        with TemporaryDirectory(prefix='service-audit-') as folder:
            path = Path(folder)/f'{PREFIX}_service.jsonl'
            generate(path, arms, refs, runs, 1)
            summarize(path, Path(folder)/f'service{ROUND}.md', arms, refs, runs)
        return
    path, dest = RESULTS/f'{PREFIX}_service.jsonl', ROOT/f'service{ROUND}.md'
    if not args.check:
        generate(path, arms, refs, runs, args.jobs)
    summarize(path, dest, arms, refs, runs)
    print(path, dest)


if __name__ == '__main__':
    main()
