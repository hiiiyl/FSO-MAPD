from dataclasses import dataclass
from itertools import combinations
from forecast import cheb
from geometry import interaction

@dataclass
class Decision:
    command: tuple
    debits: dict
    value: float
    shadow: float
    evaluated: int
    proposals: int
    margin: int
    fallback: bool = False
    reason: str | None = None


def exact_price(starts,command,network,law):
    """Final independent all-pair repricer, also checks motion validity."""
    if len(starts)!=len(command) or len(set(starts))!=len(starts):
        raise ValueError("invalid fleet commitment")
    ends=tuple(a if q is None else q for a,q in zip(starts,command))
    for a,b in zip(starts,ends):
        if a!=b and b not in network.successors(a):
            raise ValueError("illegal committed motion")
    debits={}
    for i,j in combinations(range(len(starts)),2):
        if cheb(starts[i],starts[j])>2:
            continue
        hard,mask=interaction(starts[i],ends[i],starts[j],ends[j])
        if hard:
            raise ValueError("incompatible nominal commitment")
        if mask:
            amount=law.debit(i,j,mask)
            if amount:
                debits[i,j]=amount
    return debits
