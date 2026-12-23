from .common import *
from .panels import tapes
def setup(key):
    assert key=='D06'
    arms=[n+'@Gate' for n in ('Cohort LeftPrice RightPrice RankPrice NoPrice NoAccessCost Work Intensive NoLater OwnOffer '
            'NoAheadFloor CurrentQuality EqualTime RootTime NoUrgent FastCare SlotWide Ponly On Budget64 FLocal').split()]
    arms+=['Cohort@I','Budget64@J','FLocal@J']
    return dict(ns='DEV-R2-D06',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['cohort','capacity'],custom='lanes',
          other=['lanes','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
          objective='derive a cohort-specific supporting long-service price from the constrained value function, then test time discount, priority and coordination')
