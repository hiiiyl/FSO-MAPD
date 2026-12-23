from .common import *
from .panels import tapes
def setup(key):
    assert key=='D04'
    arms=[n+'@Gate' for n in 'Seats EqualSeats PaidSeats DeferredSeats FarSeats QuickSeats SlotHedge SlotHedgeOff SlotStrong SlotWide SlotEqual SlotFree SlotLocal Balance Ponly Budget64 FLocal'.split()]
    return dict(ns='DEV-R2-D04',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['capacity','assignment'],custom='lanes',
            other=['lanes','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
            objective='exact current and total admission constraints on ordered return groups versus current-only and speculative matching')
