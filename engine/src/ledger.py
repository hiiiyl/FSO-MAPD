"""Atomic non-replenishing mission risk account. One tick per commit."""
from dataclasses import dataclass, field

from model import SCALE


@dataclass
class Ledger:
    cap: int
    n: int
    spent: int = field(default=0, init=False)
    records: list = field(default_factory=list, init=False)
    by_pair: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        if type(self.cap) is not int or not 0 <= self.cap <= SCALE or self.n < 2:
            raise ValueError("invalid mission account")

    @property
    def remaining(self):
        return self.cap - self.spent

    def commit(self, start, end, command, debits):
        if type(start) is not int or type(end) is not int or end != start + 1 or start < 0:
            raise ValueError("expected an absolute unit interval")
        if len(command) != self.n:
            raise ValueError("one command per UAV")
        entries = []
        for (i, j), debit in sorted(debits.items()):
            if not (0 <= i < j < self.n) or type(debit) is not int or debit <= 0:
                raise ValueError("invalid collision-event debit")
            entries.append((i, j, debit))
        record = (start, end, tuple(command), tuple(entries))
        if start < len(self.records) and self.records[start] == record:
            return  # Exact replay of the already issued command.
        cost = sum(v for _, _, v in entries)
        if start != len(self.records) or cost > self.remaining:
            raise ValueError("changed commitment, time gap, or exhausted mission budget")
        self.records.append(record)
        for i, j, debit in entries:
            self.by_pair[i, j] = self.by_pair.get((i, j), 0) + debit
        self.spent += cost
