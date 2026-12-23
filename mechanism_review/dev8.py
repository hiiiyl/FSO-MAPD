from .common import *
from .panels import tapes
from .trial_plan import setup as prior
def setup(key):
    assert key=='D08'
    a=prior('T01')
    return dict(ns='DEV-R2-D08',arms=['SlotWide@'+s for s in 'Gate Chain Align Both Exit Split Link Exact Far HalfChain'.split()]+
        ['Dispatch@'+s for s in 'Gate Chain Align Both Link'.split()]+['Budget64@Gate','Budget64@J','FLocal@J'],
        maps=MAPS,levels=LOADS,reps=2,plugins=a['plugins'],custom='integrate',other=a['other']+['integrate','trial_plan'],
        primary=[],attachments=a['attachments'],objective='Separate development after D07, uses no T or transfer outputs. End-to-end service progress in motion planning and the first contact point of a service disk. Preserve all gates and final checks.')
