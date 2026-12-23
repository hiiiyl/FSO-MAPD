from .common import *
from .panels import tapes
def setup(key):
    assert key=='D05'
    arms=[n+'@Gate' for n in 'Exposure WaveRisk WaveLog QueueLog Constant NoDelayCost NoFuture NoGlobal Equity NoEquity Uniform ShortWeight Exposure90 Unpaid SlotWide FarSeats Ponly Budget64 FLocal'.split()]
    arms+=['Budget64@J','FLocal@J','Exposure@I']
    return dict(ns='DEV-R2-D05',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['workload_value','capacity'],custom='lanes',
          other=['lanes','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
          objective='queue externality of unproductive flight, forward capacity credit and time weighting, original J and matched controls')
