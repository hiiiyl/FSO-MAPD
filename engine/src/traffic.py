"""Paired city demand, task allocation and exogenous mission tapes."""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import random

import numpy as np

from model import LAWS, NATIVE, SHIFT
from reference import city, FixedAllocator, Network, PublicTargetPool, MAP_IDS


def stream(seed, name):
    digest = hashlib.sha256(f"T4-V1/{seed}/{name}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


@dataclass(frozen=True)
class Case:
    seed: int
    n: int
    steps: int = 12
    density: str = "dense"
    regime: str = "balanced"
    delay: int = 0
    loss: float = 0.
    blockage: bool = False
    priorities: bool = True
    budget: int = 200_000
    window: int = 4

    def __post_init__(self):
        if self.n < 2 or not 1 <= self.steps <= 1000 or not 1 <= self.window <= 8:
            raise ValueError("unsupported fleet or planning horizon")
        if self.delay < 0 or not 0 <= self.loss <= 1 or not 0 <= self.budget <= 1_000_000:
            raise ValueError("invalid communication or mission risk settings")

    @property
    def truth(self):
        if self.regime == NATIVE.name:
            return NATIVE
        if self.regime == "shift":
            return SHIFT
        if self.regime == "balanced":
            return LAWS[stream(self.seed, "weather").randrange(len(LAWS))]
        return next(law for law in LAWS if law.name == self.regime)


class Tape:
    def __init__(self, case):
        self.case = case
        self.map_id = MAP_IDS[case.seed % len(MAP_IDS)]
        self.network = Network(city(self.map_id))
        rng = stream(case.seed, "demand")
        free = np.argwhere(~self.network.mask)
        count = max(45, 3 * case.n + 4) if case.density == "dense" else max(180, 10 * case.n)
        if case.density not in ("sparse", "dense"):
            raise ValueError("unknown density")
        # Breadth-first neighborhoods include only connected, legal free cells.
        for _ in range(200):
            y, x = free[rng.randrange(len(free))]
            first = (int(x), int(y))
            queue, region, seen = deque([first]), [], {first}
            while queue and len(region) < count:
                p = queue.popleft()
                region.append(p)
                adj = list(self.network.successors(p))
                rng.shuffle(adj)
                for q in adj:
                    if q not in seen:
                        seen.add(q)
                        queue.append(q)
            if len(region) == count:
                break
        else:
            raise RuntimeError("no connected demand region")
        points = rng.sample(region, 3 * case.n)
        self.starts, first_targets = tuple(points[:case.n]), points[case.n:]
        self.tasks = tuple(first_targets + [rng.choice(region) for _ in range(case.n * case.steps)])
        self.closed = rng.choice(region)
        exec_rng, link_rng = stream(case.seed, "execution"), stream(case.seed, "messages")
        self.flags = tuple(case.truth.draw(case.n, exec_rng) for _ in range(case.steps))
        # One timestamped fleet snapshot per broadcast. Dropped broadcasts never arrive.
        self.delivery = tuple(None if link_rng.random() < case.loss else t + case.delay
                              for t in range(1, case.steps + 1))
        body = (case.n, self.map_id, self.starts, self.tasks, self.flags, self.delivery,
                self.closed if case.blockage else None, case.window, case.steps, case.priorities)
        self.digest = hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()

    @cached_property
    def calibration_corridors(self):
        # An independent archived fleet flight attempts one legal edge per UAV.
        # Spacing of three cells prevents interference even when any subset holds.
        edges = []
        height, width = self.network.mask.shape
        for y in range(0, height, 3):
            for x in range(0, width-1, 3):
                a, b = (x,y), (x+1,y)
                if b in self.network.successors(a):
                    edges.append((a,b))
                    if len(edges) == self.case.n:
                        return tuple(edges)
        raise RuntimeError("insufficient separated probe corridors")

    def calibration_block(self, index):
        bits = self.case.truth.draw(self.case.n, stream(self.case.seed, f"history/{index}"))
        block = [(a, b, b if advance else a)
                 for (a,b), advance in zip(self.calibration_corridors,bits)]
        return tuple(int(reached == issued) for _, issued, reached in block)


class Traffic:
    def __init__(self, tape):
        self.targets = iter(tape.tasks)
        self.pool = PublicTargetPool(2*tape.case.n, np.random.default_rng(0), allow_coincident_targets=True)
        self.pool.initialize(self.sample, set(tape.starts))
        self.allocator = FixedAllocator()
        self.assignments = {}

    def sample(self, _excluded):
        return next(self.targets)

    def goals(self, network, positions, tick):
        pending = {k: self.pool.active[k].position for k in self.pool.pending_ids()}
        idle = [i for i in range(len(positions)) if i not in self.assignments]
        if idle:
            allocation = self.allocator.allocate(network.mask, positions, idle, pending)
            for i, k in allocation:
                self.assignments[i] = k
                self.pool.assign(k, i, tick)
        return [self.pool.active[self.assignments[i]] for i in range(len(positions))]

    def advance(self, starts, ends, tick):
        for i, (a, b) in enumerate(zip(starts, ends)):
            key = self.assignments.get(i)
            if key is None:
                continue
            self.pool.add_path_length(key, ((a[0]-b[0])**2 + (a[1]-b[1])**2)**.5)
            goal = self.pool.active[key].position
            if (b[0]-goal[0])**2 + (b[1]-goal[1])**2 <= 1:
                self.pool.complete(key, tick, self.sample, set(ends))
                del self.assignments[i]
