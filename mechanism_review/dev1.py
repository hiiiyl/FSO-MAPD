from .common import *
from .panels import tapes
def setup(key):
    assert key=='D01'
    return dict(ns='DEV-R2-D01',arms=[a+'@I' for a in 'Area AreaFree AreaLoss Area30 AreaStatic AreaOff AreaIndep AreaSingle AreaSoft On PoolBase PoolJoint Ponly Budget64 FLocal'.split()],
           maps=MAPS,levels=LOADS,reps=2,plugins=['temporal'],other=['batchvalue','survive','panels'],
           primary=[],objective='same search joint correction, survival, service trade-off and common time intervals',
           attachments=['protocols/survival.json'])
