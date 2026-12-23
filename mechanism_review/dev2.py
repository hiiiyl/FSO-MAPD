from .common import *
from .panels import tapes
def setup(key):
    assert key=='D02'
    arms=[n+'@Gate' for n in 'Reserve NoReserve Unshared Separate Inherited Access NoTime RiskAll FreeService StrongService On Ponly Budget64 FLocal'.split()]
    arms+='Reserve@I Ponly@I Budget64@I FLocal@I'.split()
    return dict(ns='DEV-R2-D02',arms=arms,maps=MAPS,levels=LOADS,reps=3,plugins=['reserve'],custom='lanes',
           other=['lanes','temporal','batchvalue','survive','panels'],primary=[],attachments=['protocols/survival.json'],
           objective='test temporal withdrawal valuation and directional single-track access, crossed with unmodified individual motion')
