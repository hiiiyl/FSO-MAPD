"""Crossed operating density and spatial demand for exogenous multi-wave service."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
from district import Design, MAPS, ServiceDemand, Waves, district, stream


CELLS = (("compact", "distributed"), ("compact", "rotating"),
         ("wide", "distributed"), ("wide", "rotating"))
AREA_PER_UAV = {"compact": 3, "wide": 10}
LAWS = ("independent", "mixed", "front", "sector")


@dataclass(frozen=True)
class MissionDesign(Design):
    n: int = 24
    steps: int = 120
    demand: str = "delivery"
    density: str = "compact"
    map_id: int = MAPS[0]
    pattern: str = "distributed"


def design_case(n, steps, cell, index):
    """16 identities per cell cross each archived map with each disturbance law."""
    if index < 0:
        raise ValueError("negative design index")
    if isinstance(cell, int):
        if not 0 <= cell < len(CELLS):
            raise ValueError("invalid cell")
        cell = CELLS[cell]
    density, pattern = cell
    if (density, pattern) not in CELLS:
        raise ValueError("unknown cell")
    block, map_index = divmod(index % 16, 4)
    double = (0, 2, 3, 1)  # Multiplication by x in GF(4).
    rate_group = map_index ^ double[block]
    delayed = map_index == double[double[block]]
    return MissionDesign(n=n, steps=steps, demand="delivery", density=density,
                    rate=(.09, .17)[rate_group & 1], regime=LAWS[map_index ^ block],
                    delay=int(delayed), loss=.05 if delayed else 0.,
                    map_id=MAPS[map_index], pattern=pattern)


def chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def spatial_hubs(sites):
    """Four separated anchor sites and their four geographically nearest pickup sites."""
    anchors = [0]
    while len(anchors) < 4:
        anchors.append(max((j for j in range(len(sites)) if j not in anchors),
                           key=lambda j: min(chebyshev(sites[j], sites[k]) for k in anchors)))
    return tuple(tuple(sorted(range(len(sites)), key=lambda j:
                       (chebyshev(sites[j], sites[k]), j))[:4]) for k in anchors)


@dataclass(frozen=True)
class SpatialWaves(Waves):
    hubs: tuple
    pattern: str

    def job(self, wave, rng):
        # Draw all components even in the distributed cell, coupling the underlying
        # random choices if a caller elects to pair both demand laws by seed.
        focus = rng.random()
        hotspot = rng.choice(self.hubs[wave % len(self.hubs)])
        dispersed = rng.randrange(len(self.sites))
        origin = hotspot if self.pattern == "rotating" and focus < .75 else dispersed
        return self.sites[origin], rng.choice(self.destinations[origin]), rng.randint(1, 3)


class MissionTape:
    def __init__(self, d, seed):
        self.d, self.case = d, d.case(seed)
        if d.map_id not in MAPS or (d.density, d.pattern) not in CELLS:
            raise ValueError("unknown urban mask or service cell")
        self.map_id = d.map_id
        rng = stream(seed, "r17-district")
        self.net, cells, self.offset = district(self.map_id, AREA_PER_UAV[d.density] * d.n, rng)
        self.starts = tuple(rng.sample(cells, d.n))
        pool = rng.sample(cells, min(2*d.n, len(cells)))
        sites = tuple(p for p in pool if any(chebyshev(p,q) >= 6 for q in pool))
        if len(sites) < 4:
            raise ValueError("insufficient distant service endpoints")
        destinations = tuple(tuple(q for q in sites if chebyshev(p,q) >= 6) for p in sites)
        period = 5 if d.rate > .12 else 7
        self.waves = SpatialWaves(sites, destinations, period, max(1, round(d.n*d.rate*period)),
                                  spatial_hubs(sites), d.pattern)
        orders = stream(seed, "r17-orders")
        self.arrivals = tuple(tuple(self.waves.job(t//period, orders)
                        for _ in range(d.n if t==0 else self.waves.batch))
                        if t % period == 0 else () for t in range(d.steps))
        flags, links = stream(seed, "execution"), stream(seed, "messages")
        self.flags = tuple(self.case.truth.draw(d.n, flags) for _ in range(d.steps))
        self.link = tuple(None if links.random() < d.loss else t+d.delay
                          for t in range(1,d.steps+1))
        material = (asdict(d), seed, self.offset, cells, self.starts, asdict(self.waves),
                    self.arrivals, self.flags, self.link)
        self.digest = hashlib.sha256(json.dumps(material, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()
