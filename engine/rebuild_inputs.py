"""独立核验六组任务的仿真输入。执行 py -3.10 -B rebuild_inputs.py。

脚本单进程运行，不调用分派、路径规划或仿真，不读取实验结果。用原始档案和
固定种子重新构造地图、抽样池、初始位置、服务点、订单、执行结果与消息时序，
再逐项对照正式输入构造器和地图选策规则。全部核验通过后才写 results/inputs.jsonl。

以 (key, seed, layout) 唯一定位任务。pc/pp 为论文两面板，ac/ap、bc/bp 为
确认 A、B 两批。district 和 citywide 分别在最大连通区离 (36,42) 最近的 10n
个空格或整个最大连通区抽样。两者都保留全部 60×60 建筑掩码，取样不会造墙。
paired 是独立的开放区与货架区对照，两张 12×18 布局共用空格交集中的前景输入。
此时 map_id 只保留实验条件编号，实际布局由 layout_seed 和 layout 确定。
starts 按无人机编号排列，sites 按抽样顺序排列，坐标均为从零开始的 [x,y]。

tape 包含设计、种子、偏移、候选格、起点、任务生成参数、订单、执行标志和
报告时刻。inputs 省去种子、偏移与候选格，mask 单独标识障碍图。每对布局须
满足 tape 和 inputs 相同且 mask 不同。degree 为全图空格的合法移动邻格均数。
planner 是地图规则选择的分支，不包含消融试验的强制覆盖。
"""
import hashlib
import json
import os
import random
import sys
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for name in ('NUMBA_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'OMP_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['NUMBA_DISABLE_JIT'] = '1'
os.environ.setdefault('RCSR_REFERENCE', str(next(
    (p / 'reference' for p in ROOT.parents if (p / 'reference/experiments/simulator').is_dir()),
    ROOT.parent / 'reference')))

import numpy as np
import experiment as exp
from reference import REFERENCE

BASE = dict(pc=72000000, pp=71000000, ac=77000000, ap=78000000, bc=79000000, bp=80000000)
LAWS = {
    'independent': ((8, 16, 24), 0, 0),
    'mixed': ((6, 12, 20), 30, 55),
    'front': ((24, 17, 29), 82, 94),
    'sector': ((30, 9, 19), 12, 84),
}


def rng(seed, channel):
    raw = hashlib.sha256(f'T4-V1/{seed}/{channel}'.encode()).hexdigest()
    return random.Random(int(raw[:32], 16))


def design(c, j, urban):
    n, steps = (24, 120) if urban and c < 4 else (32, 180)
    block, index = divmod(j % 16, 4)
    delay = int(index == (0, 3, 1, 2)[block])
    return dict(n=n, steps=steps, demand='delivery', density=('compact', 'wide')[c // 2 % 2],
                rate=(.09, .17)[(index + block // 2) % 2], regime=tuple(LAWS)[block ^ index],
                delay=delay, loss=.05 * delay, budget=200000, map_id=9400 + index,
                pattern=('distributed', 'rotating')[c % 2])


@lru_cache(4)
def city_data(mid):
    name = f'experiments/simulator/tapes/seed_{mid}/tape.json'
    raw = (REFERENCE / name).read_bytes().replace(b'\r\n', b'\n')
    manifest = json.loads((ROOT / 'src/reference_manifest.json').read_bytes())
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    assert manifest['blobs'][name] == blob
    state = json.loads(raw)['initial_state']
    walls = np.asarray(state['building_mask'], bool)
    assert walls.shape == (60, 60) and np.array_equal(np.array(state['building_heights']) > 0, walls)
    # Independent four-neighbour flood fill. city.py instead uses scipy.ndimage.label.
    unvisited = {(x, y) for x in range(60) for y in range(60) if not walls[y, x]}
    components = []
    while unvisited:
        cells = [unvisited.pop()]
        for x, y in cells:
            for v in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if v in unvisited:
                    unvisited.remove(v)
                    cells.append(v)
        components.append(cells)
    main = max(components, key=len)
    assert len(main) > sum(map(len, components)) / 2
    whole = tuple(sorted(main, key=lambda p: (p[1], p[0])))
    local = tuple(sorted(main, key=lambda p: ((p[0]-36)**2 + (p[1]-42)**2, p[1], p[0])))
    return walls, whole, local


def paired_data(layout_seed):
    r = random.Random(70500000 + layout_seed)
    top = [r.choice((1, 2, 2, 2, 3)) for _ in range(16)]
    # Transform four ordinary sorted columns into four non-adjacent columns.
    cols = r.choice(list(combinations(range(2, 13), 4)))
    racks = {x + i: r.choice((1, 2, 2, 3)) for i, x in enumerate(cols)}
    hallway = {(x, y) for x, first in enumerate(top, 1) for y in range(first, first+8)}
    shelves = {(x, y) for x in range(1, 17) for y in range(1, 11)
               if x not in racks or not racks[x] <= y < racks[x] + 8}
    shared = tuple(sorted(hallway & shelves, key=lambda p: (p[1], p[0])))
    assert len(hallway) == len(shelves) == 128 and len(shared) >= 96
    masks = {name: np.array([[(x, y) not in free for x in range(18)] for y in range(12)])
             for name, free in [('open', hallway), ('aisles', shelves)]}
    return masks, shared


def average_degree(mask):
    free = ~mask
    edges = (free[:-1] & free[1:]).sum() + (free[:, :-1] & free[:, 1:]).sum()
    boxes = (free[:-1, :-1] & free[:-1, 1:] & free[1:, :-1] & free[1:, 1:]).sum()
    return float((2 * edges + 4 * boxes) / free.sum())


def sample_jobs(d, cells, seed):
    r = rng(seed, 'r17-district')
    n = d['n']
    starts = tuple(r.sample(cells, n))
    pool = tuple(r.sample(cells, 2 * n))
    xy = np.array(pool)
    distance = np.abs(xy[:, None] - xy[None, :]).max(axis=2)
    keep = distance.max(axis=1) >= 6
    dist = distance[keep][:, keep]
    sites = tuple(pool[i] for i in np.flatnonzero(keep))
    assert len(sites) >= 4
    destinations = tuple(tuple(sites[k] for k in np.flatnonzero(row >= 6)) for row in dist)
    anchors = [0]
    for _ in range(3):
        anchors.append(int(dist[anchors].min(axis=0).argmax()))
    hubs = tuple(tuple(map(int, np.argsort(dist[k], kind='stable')[:4])) for k in anchors)
    period = 7 if d['rate'] == .09 else 5
    batch = round(n * d['rate'] * period)
    waves = dict(sites=sites, destinations=destinations, period=period, batch=batch,
                 hubs=hubs, pattern=d['pattern'])
    r = rng(seed, 'r17-orders')
    arrivals = [()] * d['steps']
    for t in range(0, len(arrivals), period):
        orders = []
        for _ in range(n if t == 0 else batch):
            focus = r.random()
            nearby = r.choice(hubs[t // period % 4])
            index = r.randrange(len(sites))
            if d['pattern'] == 'rotating' and focus < .75:
                index = nearby
            orders.append((sites[index], r.choice(destinations[index]), r.randint(1, 3)))
        arrivals[t] = tuple(orders)
    return starts, waves, tuple(arrivals)


def events(d, seed):
    r = rng(seed, 'execution')
    hold, shared, sector_end = LAWS[d['regime']]
    flags = []
    for _ in range(d['steps']):
        u = r.randrange(100)
        size = 1 if u < shared else 2 if u < sector_end else d['n']
        ranks = [r.randrange(100) for _ in range(size)]
        flags.append(tuple(int(ranks[i % size] >= hold[i % 3]) for i in range(d['n'])))
    r = rng(seed, 'messages')
    link = tuple(None if r.random() < d['loss'] else t + d['delay']
                 for t in range(1, d['steps'] + 1))
    return tuple(flags), link


def rebuild(key, c, j):
    urban = key.endswith('c')
    seed = BASE[key] + 100*c + j
    d = design(c, j, urban)
    n, h, mid = d['n'], d['steps'], d['map_id']
    live_design = exp.p.s.design_case(n, h, c % 4, j % 16)
    assert d == asdict(live_design)
    layout_seed = None
    if urban:
        walls, whole, local = city_data(mid)
        mode = 'district' if c % 4 < 2 else 'citywide'
        cells = local[:10*n] if mode == 'district' else whole
        masks = {'city': walls}
        with exp.region(c, n):
            net, candidates, offset = exp.orders.district(mid, 3*n if mode == 'district' else 10*n, None)
            assert candidates == cells and offset == (0, 0) and np.array_equal(net.mask, walls)
    else:
        mode = 'paired'
        layout_seed = 1000 + 100*c + j if key == 'pp' else seed
        masks, cells = paired_data(layout_seed)
        live_maps, live_cells = (exp.layouts if key == 'pp' else exp.cr.layouts)(layout_seed)
        assert cells == live_cells and set(masks) == set(live_maps)
        assert all(np.array_equal(masks[k], live_maps[k]) for k in masks)
    starts, waves, arrivals = sample_jobs(d, cells, seed)
    flags, link = events(d, seed)
    material = (d, starts, waves, arrivals, flags, link)
    full = (d, seed, (0, 0), cells, *material[1:])
    tape = hashlib.sha256(json.dumps(full, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    inputs = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    rows = []
    for layout, mask in masks.items():
        if urban:
            context = exp.region(c, n)
        else:
            context = patch.object(exp.orders, 'district',
                                   lambda *_: (exp.Network(live_maps[layout]), live_cells, (0, 0)))
        with context:
            live = exp.p.s.MissionTape(live_design, seed)
        assert np.array_equal(live.net.mask, mask) and live.offset == (0, 0)
        assert len(set(starts)) == n and all(not mask[y, x] for x, y in starts + waves['sites'])
        assert (asdict(live.d), live.starts, asdict(live.waves), live.arrivals,
                live.flags, live.link) == material and live.digest == tape
        degree = average_degree(mask)
        planner = 'rnom' if degree >= 6 else 'rni'
        assert exp.connectivity(live.net.mask.shape, live.net.key) == degree
        assert exp.select(live.net)[0] == planner
        rows.append(dict(key=key, seed=seed, layout=layout, c=c, j=j, n=n, h=h,
                         planner=planner, tape=tape, mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                         inputs=inputs, released=sum(map(len, arrivals)), map_id=mid, degree=degree,
                         mode=mode, starts=starts, sites=waves['sites'], layout_seed=layout_seed,
                         candidate_count=len(cells), pattern=d['pattern'], regime=d['regime'],
                         rate=d['rate'], delay=d['delay'], loss=d['loss']))
    if not urban:
        assert len(rows) == 2 and rows[0]['mask'] != rows[1]['mask']
        for field in ('tape', 'inputs', 'starts', 'sites', 'released'):
            assert rows[0][field] == rows[1][field]
    return rows


def main():
    if not __debug__:
        raise RuntimeError('Enable Python assertions to check inputs.')
    assert BASE == exp.BASE
    rows = []
    for key in BASE:
        urban = key.endswith('c')
        group = [row for c in range(8 if urban else 2) for j in range(16 if urban else 32)
                 for row in rebuild(key, c, j)]
        assert len(group) == 128
        assert Counter(r['layout'] for r in group) == (
            {'city': 128} if urban else {'open': 64, 'aisles': 64})
        print(key, len(group), dict(Counter((r['mode'], r['planner']) for r in group)), flush=True)
        rows.extend(group)
    assert len(rows) == len({(r['key'], r['seed'], r['layout']) for r in rows}) == 768
    assert len({r['seed'] for r in rows}) == 576
    assert len({r['mask'] for r in rows if r['layout'] == 'city'}) == 4
    path = ROOT / 'results' / 'inputs.jsonl'
    path.parent.mkdir(exist_ok=True)
    data = ''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in rows).encode()
    path.write_bytes(data)
    print('Verified 768 tasks. inputs.jsonl SHA-256', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
