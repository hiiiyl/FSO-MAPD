"""Treatment switches for the second confirmation. All inherit one solver and execution path."""
from .riskprice import PriceGoal

class Dispatch(PriceGoal):
    pass

# Preserve prices, current admissibility, estimated returns and service objective.
class Drop(Dispatch):service='local'
class Duplicate(Dispatch):service='independent'

# Isolate time, service price and their interaction.
class Unpriced(Dispatch):shadow='none'
class Untimed(Dispatch):time_weight='equal'
class UniformFree(Unpriced):time_weight='equal'

# Priority service response surface, including the two pure channels.
class NoQuality(Dispatch):weight_urgent=0.;urgency=False
class FloorOnly(Dispatch):weight_urgent=0.
class BonusOnly(Dispatch):urgency=False
class StrongCare(Dispatch):weight_urgent=.40

class NoLoad(Dispatch):fixed=0.
# Setting the combined floor to the present lower bound also reprices the relaxation.
class MyopicTarget(Dispatch):use_total=False
class Alternative(Dispatch):shadow='rank'

# Companion operational variant from D04. Keep every channel in that code path.
from . import capacity
from .cohort import separate
from unittest.mock import patch
import numpy as np

class SlotControl(capacity.SlotWide):
    mode='local'
    def finish(self,c,a,j):
        original=capacity.seats
        def allocate(cost,n,long,r,urgent,h,total):
            overlap=int((long&urgent).sum())
            h=min(int(urgent.sum()),n,h,n-r+overlap)
            k=max(r,min(total,int(long.sum()),len(cost)-max(h-overlap,0)))
            floor_now=max(r,k-(len(cost)-n))
            if self.mode=='local':
                x,y,_,_,tests=original(cost[:n],n,long,floor_now,urgent,h,floor_now)
            else:
                x,y=separate(cost[:n],cost[n:],long,urgent,r,h,k)
                tests=0
            # Suppress downstream logs of prospective matches which neither control makes.
            return x,y,h,k,tests
        with patch.object(capacity,'seats',allocate):
            result=super().finish(c,a,j)
        if not c['full']:
            for name in ('future_jobs','future_rows','future_long','planned_long'):
                self.extra.pop(name,None)
        return result

class SlotOwn(SlotControl):mode='independent'
class SlotNow(SlotControl):pass
class SlotFlat(capacity.SlotWide):discount=False
class SlotPlain(capacity.SlotWide):drift=False
