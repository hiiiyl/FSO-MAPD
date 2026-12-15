"""Exact synchronized linear sweep predicates on the frozen integer motion graph."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import sqrt

Point = tuple[int, int]


@dataclass(frozen=True)
class Candidate:
    path: tuple[Point, ...]
    utility: int

    @property
    def end(self):
        return self.path[1]


def min_squared(a, b, c, d):
    """Numerator and denominator of minimum squared distance, t in [0,1]."""
    x, y = a[0] - c[0], a[1] - c[1]
    vx, vy = b[0] - d[0] - x, b[1] - d[1] - y
    v2 = vx * vx + vy * vy
    along = -(x * vx + y * vy)
    if along <= 0:
        return x * x + y * y, 1
    if along >= v2:
        return (x + vx) ** 2 + (y + vy) ** 2, 1
    return (x * x + y * y) * v2 - along * along, v2


@lru_cache(maxsize=16384)
def relative_interaction(start, move_i, move_j):
    a, c = (0, 0), start
    d = c[0] + move_j[0], c[1] + move_j[1]
    mask = 0
    for k, (b1, b2) in enumerate(product((0, 1), repeat=2)):
        num, den = min_squared(a, move_i if b1 else a, c, d if b2 else c)
        if 16 * num < 9 * den:  # strict separation violation at 3/4 of a cell
            mask |= 1 << k
    # All zero-distance synchronized nominal crossings, including swaps/vertices.
    hard = min_squared(a, move_i, c, d)[0] == 0
    return hard, mask


def interaction(a, b, c, d):
    return relative_interaction((c[0]-a[0], c[1]-a[1]), (b[0]-a[0], b[1]-a[1]),
                                (d[0]-c[0], d[1]-c[1]))


def actual_sweep(starts, ends):
    minimum = float("inf")
    contacts, near = [], []
    for i, j in combinations(range(len(starts)), 2):
        num, den = min_squared(starts[i], ends[i], starts[j], ends[j])
        minimum = min(minimum, num / den)
        if 16 * num < 9 * den:
            contacts.append((i, j))
        elif 16 * num < 25 * den:  # disjoint near misses below 1.25 cells
            near.append((i, j))
    return sqrt(minimum), contacts, near


class ConflictGraph:
    def __init__(self, menus):
        self.menus = tuple(tuple(row) for row in menus)
        if not menus or any(not row for row in menus):
            raise ValueError("one non-empty menu is required per vehicle")
        starts = [row[0].path[0] for row in menus]
        if len(set(starts)) != len(starts):
            raise ValueError("unsafe launch or already absorbed mission")
        buckets = defaultdict(set)
        for i, row in enumerate(menus):
            a = starts[i]
            if any(c.path[0] != a for c in row) or any(p != a for p in row[0].path):
                raise ValueError("each menu must begin with an explicit hover")
            for c in row:
                b = c.end
                for x in range(min(a[0], b[0]), max(a[0], b[0]) + 1):
                    for y in range(min(a[1], b[1]), max(a[1], b[1]) + 1):
                        buckets[x, y].add(i)
        # Integer AABB limits and radius below one imply overlap on both axes.
        pairs = {pair for agents in buckets.values() for pair in combinations(sorted(agents), 2)}
        self.edges = {}
        self.neighbors = [set() for _ in menus]
        for i, j in sorted(pairs):
            table = tuple(tuple(interaction(starts[i], u.end, starts[j], v.end)
                                for v in menus[j]) for u in menus[i])
            if any(hard or mask for row in table for hard, mask in row):
                self.edges[i, j] = table
                self.neighbors[i].add(j)
                self.neighbors[j].add(i)
        self.components = []
        pending = set(range(len(menus)))
        while pending:
            todo = [min(pending)]
            group = set(todo)
            while todo:
                for j in self.neighbors[todo.pop()] - group:
                    group.add(j)
                    todo.append(j)
            pending -= group
            self.components.append(tuple(sorted(group)))

    def debits(self, picks, laws, *, enforce=True):
        entries = {}
        for (i, j), table in self.edges.items():
            hard, mask = table[picks[i]][picks[j]]
            if hard and enforce:
                raise ValueError("incompatible nominal reservations")
            if mask:
                entries[i, j] = max(law.debit(i, j, mask) for law in laws)
        return {key: value for key, value in entries.items() if value}
