from .common import *
from .panels import tapes
def setup(key):
    assert key=='B02'
    return dict(ns='DEV-R2-B02',arms=['On@I','Rolling@I','FlowQuota@I'],maps=MAPS,levels=LOADS,reps=1,
          plugins=['rolling'],other=['panels'],objective='independent recourse baseline feasibility and timing',primary=[])
