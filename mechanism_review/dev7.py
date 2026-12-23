from .common import *
from .panels import tapes
def setup(key):
    assert key=='D07'
    arms=[n+'@Gate' for n in ('Forecast Stable Half FirstWave FourWaves Floating FutureRank FixedRank NoHedge NoCohort OwnCohort Even '
             'NoTarget Relaxed Protected RightPrice RankPrice PriceCare PriceGoal RankCare HedgeCare PriceStep PriorityStep '
             'SlotWide Ponly Budget64 FLocal').split()]
    arms+=['Budget64@J','FLocal@J']
    return dict(ns='DEV-R2-D07',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['riskprice','capacity'],custom='lanes',
          other=['lanes','cohort','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
          objective='last development panel. Exact wave threshold uncertainty versus deterministic cohort pricing, direct comparisons with the price of priority protection.')
