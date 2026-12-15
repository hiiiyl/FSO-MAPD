"""Joint first dispatch for nearby sites, renewal valuation for dispersed sites."""
import frontier
from initial import NFirst

class Fleet(NFirst):
    launch=True
    def match(self,cost,p,d,keys):
        if self.launch and not self.long_range:
            return super().match(cost,p,d,keys)
        return frontier.Fleet.match(self,cost,p,d,keys)

class FLaunch(Fleet):
    """Disable the short-span correlated launch matching only."""
    launch=False

class FRenew(Fleet):
    """Use the short-span one-successor rule for long-span mandatory dispatches."""
    renewal=False

class FIndependent(Fleet):
    """Independent best successor after excluding the dispatched order, no competing bids."""
    competition=False

class FStatic(Fleet):
    """Always use the pre-withdrawal prices."""
    condition=False

class FCurrent(Fleet):
    """Only the hard quota remains. No proactive admission credit."""
    proactive=False

class FRegion(Fleet):
    """No regional balance adjustment."""
    rent=0.

class FTransfer(Fleet):
    """Same matching and score followed by single-epoch ALNS-16."""
    more_search=True

class FNow(Fleet):
    """Remove all successor and regional values. Retain time and quota controls."""
    def __init__(self,owner):
        super().__init__(owner)
        self.market=self.continuation=self.rent=0.
        self.competition=False


class FDeadline(Fleet):
    """Remove both terminal renewal and deadline corrections."""
    launch=False
    renewal=False
    startup=0.
    end=0.

class FGuard(Fleet):
    """Use the current admission threshold alone for the voluntary bonus."""
    mix=0.

class FLocal(FNow):
    """Present-service routing and hard quota without optional downstream terms."""
    proactive=False
    launch=False
    renewal=False
    startup=0.
    end=0.
