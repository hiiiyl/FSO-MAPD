"""Finite fleet actuator laws. A flag of one means advance, zero means hold."""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

SCALE = 1_000_000


@dataclass(frozen=True)
class Law:
    name: str
    hold: tuple[int, ...]       # Percent by vehicle type, also its common-factor loading.
    shared: int                # Percent of ticks driven by one fleet-wide rank.
    sector: int                # Percent driven by independent ranks per radio sector.

    def __post_init__(self):
        if not self.hold or any(not 0 < p < 100 for p in self.hold):
            raise ValueError("hold thresholds must be between zero and one hundred")
        if min(self.shared, self.sector) < 0 or self.shared + self.sector > 100:
            raise ValueError("invalid mixture weights")

    def threshold(self, i):
        return self.hold[i % len(self.hold)]

    def draw(self, n, rng):
        mode = rng.randrange(100)
        if mode < self.shared:
            ranks = [rng.randrange(100)] * n
        elif mode < self.shared + self.sector:
            sectors = [rng.randrange(100), rng.randrange(100)]
            ranks = [sectors[i % 2] for i in range(n)]
        else:
            ranks = [rng.randrange(100) for _ in range(n)]
        return tuple(int(rank >= self.threshold(i)) for i, rank in enumerate(ranks))

    def mass(self, flags):
        """Probability of a complete fleet-level observation, for calibration."""
        thresholds = [self.threshold(i) for i in range(len(flags))]
        independent = prod((100 - p if bit else p) / 100 for p, bit in zip(thresholds, flags))

        def rank_mass(indices):
            lower, upper = 0, 100
            for i in indices:
                if flags[i]:
                    lower = max(lower, thresholds[i])
                else:
                    upper = min(upper, thresholds[i])
            return max(0, upper - lower) / 100

        fleet = rank_mass(range(len(flags)))
        local = prod(rank_mass(range(k, len(flags), 2)) for k in range(2))
        return ((100 - self.shared - self.sector) * independent +
                self.shared * fleet + self.sector * local) / 100

    @lru_cache(maxsize=8192)
    def masses(self, i, j):
        """Integer probabilities in order HH, HA, AH, AA. No sampling."""
        p, q = self.threshold(i), self.threshold(j)
        common = self.shared + (self.sector if i % 2 == j % 2 else 0)
        hh = (100 - common) * p * q + 100 * common * min(p, q)
        return hh, p * 10_000 - hh, q * 10_000 - hh, SCALE - (p + q) * 10_000 + hh

    @lru_cache(maxsize=32768)
    def debit(self, i, j, mask):
        return sum(m for k, m in enumerate(self.masses(i, j)) if mask & (1 << k))


LAWS = (
    Law("independent", (8, 16, 24), 0, 0),
    Law("mixed", (6, 12, 20), 30, 25),
    Law("front", (24, 17, 29), 82, 12),
    Law("sector", (30, 9, 19), 12, 72),
)
SHIFT = Law("outside-family", (42, 6, 36), 4, 12)
NATIVE = Law("native-iid25", (25,), 0, 0)
