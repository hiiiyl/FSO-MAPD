"""Public wave law and paired, exogenous pickup-and-delivery missions."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
from workload import Demand, Design, MAPS, Network, View, map_mask, stream


@dataclass(frozen=True)
class Waves:
    sites: tuple
    destinations: tuple
    period: int
    batch: int

    def job(self, wave, rng):
        # Announced rotating pickup hubs also receive dispersed traffic.
        if rng.random() < .55:
            origin = (3 * wave + rng.randrange(4)) % len(self.sites)
        else:
            origin = rng.randrange(len(self.sites))
        return self.sites[origin], rng.choice(self.destinations[origin]), rng.randint(1, 3)


@dataclass(frozen=True)
class WaveView(View):
    waves: Waves


class ServiceDemand(Demand):
    def dispatch(self, positions, tick):
        view = super().dispatch(positions, tick)
        return WaveView(**vars(view), waves=self.inputs.waves)


def district(map_id, area, rng):
    walls = map_mask(map_id)
    free = np.argwhere(~walls)
    for _ in range(200):
        y, x = map(int, free[rng.randrange(len(free))])
        frontier = deque([(x, y)])
        seen = {(x, y)}
        cells = []
        while frontier and len(cells) < area:
            x, y = frontier.popleft()
            cells.append((x, y))
            neighbors = [(x+1, y), (x-1, y), (x, y+1), (x, y-1)]
            rng.shuffle(neighbors)
            for qx, qy in neighbors:
                if (0 <= qy < walls.shape[0] and 0 <= qx < walls.shape[1]
                        and not walls[qy, qx] and (qx, qy) not in seen):
                    seen.add((qx, qy))
                    frontier.append((qx, qy))
        if len(cells) != area:
            continue
        x0, y0 = min(x for x, _ in cells)-1, min(y for _, y in cells)-1
        local = tuple((x-x0, y-y0) for x, y in cells)
        mask = np.ones((max(y for _, y in local)+2, max(x for x, _ in local)+2), bool)
        for x, y in local:
            mask[y, x] = False
        mask.flags.writeable = False
        return Network(mask), local, (x0, y0)
    raise ValueError("insufficient connected free cells")


class WaveTape:
    def __init__(self, d, seed):
        self.d, self.case = d, d.case(seed)
        self.map_id = MAPS[seed % len(MAPS)]
        rng = stream(seed, "r16-district")
        area = {"dense": 5, "packed": 3}[d.density] * d.n
        self.net, cells, self.offset = district(self.map_id, area, rng)
        self.starts = tuple(rng.sample(cells, d.n))
        sample = rng.sample(cells, min(len(cells), d.n * 2))
        def far(p, q):
            return max(abs(p[0]-q[0]), abs(p[1]-q[1])) >= 6
        sites = tuple(p for p in sample if any(far(p, q) for q in sample))
        if len(sites) < 4:
            raise ValueError("district lacks distant endpoints")
        destinations = tuple(tuple(q for q in sites if far(p, q)) for p in sites)
        period = 5 if d.rate > .12 else 7
        self.waves = Waves(sites, destinations, period, max(1, round(d.n * d.rate * period)))
        jobs = stream(seed, "r16-orders")
        self.arrivals = tuple(tuple(self.waves.job(t // period, jobs)
                        for _ in range(d.n if t == 0 else self.waves.batch))
                        if t % period == 0 else () for t in range(d.steps))
        execution, messages = stream(seed, "execution"), stream(seed, "messages")
        self.flags = tuple(self.case.truth.draw(d.n, execution) for _ in range(d.steps))
        self.link = tuple(None if messages.random() < d.loss else t + d.delay
                          for t in range(1, d.steps+1))
        body = (self.map_id, self.offset, cells, self.starts, self.waves.sites, period,
                self.waves.batch, self.arrivals, self.flags, self.link)
        self.digest = hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def design(n, steps, index):
    # Four consecutive seeds cover every archived mask; the law rotates by block.
    laws = ("independent", "mixed", "front", "sector")
    block, mask_index = divmod(index, 4)
    field_double = (0, 2, 3, 1)
    workload = mask_index ^ field_double[block]
    law = laws[mask_index ^ block]
    delayed = mask_index == field_double[field_double[block]]
    return Design(n, steps, "delivery", "packed" if workload & 1 else "dense",
                  (.09, .17)[workload >> 1], law, int(delayed), .05 if delayed else 0.)
