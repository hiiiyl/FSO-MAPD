from .common import *
from trc.design import cases

CORE='On@I Indep@I Off@I Static@I Budget64@I FlowQuota@I Fleet@J'.split()
DEV=CORE+' Ponly@I Gonly@I OnNoVol@I OffNoVol@I NoBonus@I NoCredit@I NoLaunch@I NoEnd@I NoStart@I NoRenew@I NoRent@I NoAccess@I FlowFree@I FLocal@I'.split()
def setup(key):
    if key=='B01':
        return dict(ns='DEV-R2-'+key,arms=DEV,reps=4,extra='FlowNative@I for each map, rep 0, load 1.20',maps=MAPS,
            levels=LOADS,primary=[],objective='exploratory channels, motion choice, external adaptation and MDE')
    raise KeyError(key)

def tapes(p):
    for rep in range(p['reps']):
        for m in p['maps']:
            rows=cases(p['ns'],'E1',m,rep,STAR)
            for key in p['levels']:
                arms=p['arms']+(['FlowNative@I'] if p.get('extra') and not rep and key=='1.20' else [])
                yield rows[key],arms
