"""核验 60×60 城市任务输入，支持任意多个相隔整百万的起始种子。

在本目录运行 py -3.10 -B gate_inputs.py --base 85000000 86000000 --dest results/train_inputs.jsonl
生成时复用 rebuild_inputs 的独立地图、订单和事件构造器，再逐项核对 city.work
所用的正式输入。脚本不读仿真结果，不调用派单、运动求解器或仿真。

报告端只需标准库。load_inputs(path) 返回按整数 seed 索引的完整清单。
verify_rows(rows, inputs) 核验已提供的结果行，可取部分任务或多个算法。
两参数均可传 JSONL 路径或记录序列。检查失败抛出 ValueError。算法集合、
输出指标及每个算法的样本覆盖率由调用方核验。

key 和 base 都是整百万起始种子。坐标为从零开始的 [x,y]。mask 为原图布尔
数组字节的 SHA-256。tape、inputs 保持正式构造器的两种 JSON 序列化格式。
orders_sha256、flags_sha256、link_sha256 独立记录逐步订单、执行标志和位置
报告送达时刻，使用键名升序、无额外空格的 JSON。record_sha256 覆盖除自身
外的全部清单字段，便于检测导出或转存中的意外更改。
"""
import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path


MATCH = ('seed', 'layout', 'c', 'j', 'n', 'h', 'planner', 'tape', 'mask', 'inputs', 'released')
OPTIONAL = ('base', 'degree', 'map_id', 'mode', 'pattern', 'regime', 'delay', 'loss',
            'candidate_count', 'starts', 'sites', 'orders_sha256', 'flags_sha256', 'link_sha256')


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _records(source):
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding='utf-8-sig') as f:
            for line in f:
                yield json.loads(line)
    elif isinstance(source, Mapping):
        if 'seed' in source:
            yield source
        else:
            yield from source.values()
    else:
        yield from source


def _base_ok(base):
    return type(base) is int and base % 1_000_000 == 0


def load_inputs(source):
    """Return {seed: record}. Each included base must contain all 128 inputs."""
    index = {}
    bases = set()
    maps = {}
    for f in _records(source):
        _require(isinstance(f, Mapping) and all(k in f for k in MATCH + OPTIONAL + ('key',)),
                 'Incomplete input record')
        seed, base, c, j = (f[k] for k in ('seed', 'base', 'c', 'j'))
        _require(_base_ok(base) and f['key'] == base and f['layout'] == 'city',
                 f'Invalid base or layout for {seed}')
        _require(all(type(x) is int for x in (seed, c, j)) and 0 <= c < 8 and 0 <= j < 16
                 and seed == base + 100*c + j, f'Invalid input index for {seed}')
        _require(seed not in index, f'Duplicate input {seed}')
        _require(_digest({k: v for k, v in f.items() if k != 'record_sha256'})
                 == f.get('record_sha256'), f'Changed input record {seed}')
        _require((f['n'], f['h']) == ((24, 120) if c < 4 else (32, 180))
                 and f['mode'] == ('district' if c % 4 < 2 else 'citywide')
                 and f['map_id'] == 9400 + j % 4, f'Invalid urban condition for {seed}')
        info = f['mask'], f['degree'], f['planner']
        _require(maps.setdefault(f['map_id'], info) == info, f'Inconsistent map for {seed}')
        index[seed] = f
        bases.add(base)
    _require(bool(bases) and len(index) == 128*len(bases), 'Expected 128 tasks per base')
    _require(len({mask for mask, _, _ in maps.values()}) == 4, 'Expected four distinct city maps')
    return index


def verify_rows(rows, inputs):
    """Verify a nonempty subset. A raw city.work row may omit batch.py's base."""
    index = load_inputs(inputs)
    seen = set()
    arms = Counter()
    for r in _records(rows):
        _require(isinstance(r, Mapping), 'Expected a flat result record')
        seed, arm = r.get('seed'), r.get('arm')
        _require(type(seed) is int and seed in index, f'No reference input for seed {seed}')
        _require(isinstance(arm, str) and bool(arm), f'No arm name for {seed}')
        _require((seed, arm) not in seen, f'Duplicate result for {seed}, {arm}')
        ref = index[seed]
        for field in MATCH + OPTIONAL:
            if field in OPTIONAL and field not in r:
                continue
            if field not in r or r[field] != ref[field]:
                raise ValueError(f'{seed} {arm} {field}: observed {r.get(field)!r}, '
                                 f'expected {ref[field]!r}')
        seen.add((seed, arm))
        arms[arm] += 1
    _require(bool(seen), 'No result rows supplied')
    seeds = {seed for seed, _ in seen}
    return dict(rows=len(seen), tasks=len(seeds), bases=sorted({index[s]['base'] for s in seeds}),
                arms=dict(sorted(arms.items())), masks=len({index[s]['mask'] for s in seeds}))


def _one(spec, base, c, j):
    import city
    import confirm_run as cr
    from select_policy import connectivity
    seed = base + 100*c + j
    d = spec.design(c, j, True)
    mid, n, h = d['map_id'], d['n'], d['steps']
    # Reconstruct from upstream map bytes, a flood fill and four independent
    # random streams. No call to the simulator enters these hashes.
    mask, whole, local = spec.city_data(mid)
    mode = 'district' if c % 4 < 2 else 'citywide'
    cells = local[:10*n] if mode == 'district' else whole
    starts, waves, arrivals = spec.sample_jobs(d, cells, seed)
    sites = waves['sites']
    flags, link = spec.events(d, seed)
    material = (d, starts, waves, arrivals, flags, link)
    tape = _digest((d, seed, (0, 0), cells, *material[1:]))
    inputs = sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    degree = spec.average_degree(mask)
    planner = 'rnom' if degree >= 6 else 'rni'
    assert mask.shape == (60, 60) and len(set(starts)) == n
    assert len(sites) == len(set(sites)) and set(starts + sites) <= set(cells)
    assert all(not mask[y, x] for x, y in starts + sites)
    assert len(arrivals) == len(flags) == len(link) == h
    assert all(len(v) == n for v in flags)
    # Check the production path used by city.work and confirm_run.work.
    with city.region(c, n):
        live_design = cr.p.s.design_case(n, h, c % 4, j)
        live = cr.p.s.MissionTape(live_design, seed)
        _, actual_cells, offset = cr.orders.district(mid, (3 if c % 4 < 2 else 10)*n, None)
    assert actual_cells == cells and live.offset == offset == (0, 0)
    assert live.net.mask.shape == mask.shape and live.net.mask.tobytes() == mask.tobytes()
    assert (asdict(live.d), live.starts, asdict(live.waves), live.arrivals,
            live.flags, live.link) == material and live.digest == tape
    assert connectivity(live.net.mask.shape, live.net.key) == degree
    assert cr.select(live.net)[0] == planner
    rec = dict(key=base, base=base, seed=seed, c=c, j=j, n=n, h=h, layout='city',
               map_id=mid, mode=mode, degree=degree, planner=planner,
               candidate_count=len(cells), pattern=d['pattern'], regime=d['regime'],
               rate=d['rate'], delay=d['delay'], loss=d['loss'], starts=starts, sites=sites,
               released=sum(map(len, arrivals)), tape=tape, inputs=inputs,
               mask=sha256(mask.tobytes()).hexdigest(), orders_sha256=_digest(arrivals),
               flags_sha256=_digest(flags), link_sha256=_digest(link))
    rec['record_sha256'] = _digest(rec)
    return rec


def generate(bases, dest):
    if not __debug__:
        raise RuntimeError('Input generation requires Python assertions.')
    bases = list(bases)
    _require(bool(bases) and all(map(_base_ok, bases)) and len(set(bases)) == len(bases),
             'Specify distinct integer multiples of one million')
    # Generation only. This import configures single-thread execution and the
    # upstream reference path. Offline reports have no simulator dependencies.
    import rebuild_inputs as spec
    rows = []
    for base in bases:
        rows.extend(_one(spec, base, c, j) for c in range(8) for j in range(16))
        print('Verified input construction for', base, '128 tasks', flush=True)
    load_inputs(rows)
    data = ''.join(json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n'
                   for r in rows).encode()
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(path, len(rows), 'tasks, SHA-256', sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Independently rebuild full-city task inputs.')
    parser.add_argument('--base', type=int, action='extend', nargs='+', required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    generate(args.base, args.dest)
