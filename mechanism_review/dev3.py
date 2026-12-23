from .common import *
from .panels import tapes
def setup(key):
    assert key=='D03'
    arms=[n+'@Gate' for n in 'Calendar Known Risk Balance Cycle NoPlan Independent Additive LegacyLoss OpenClass Expedite Ponly On Budget64 FLocal'.split()]
    arms+='Calendar@I Calendar@Hand Calendar@Dock Ponly@Dock Budget64@Dock FLocal@Dock'.split()
    return dict(ns='DEV-R2-D03',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['assignment'],custom='handoff',
            other=['handoff','lanes','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
            objective='simultaneous commitment and prospective matching, with same point-of-delivery scoring for all arms')
