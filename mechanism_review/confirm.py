"""The seven required cells plus an independent two-stage benchmark in a separate, exploratory contrast."""
from .common import *
from .panels import tapes,CORE
def setup(key):
    assert key=='C01'
    arms=CORE+['Rolling@I']
    return dict(ns='CONF-R2-C01',arms=arms,maps=MAPS,levels=LOADS,reps=16,plugins=['rolling'],other=['panels'],
          primary=[['On@I',a+'@I'] for a in ['Indep','Off','FlowQuota']],
          secondary=[['On@I',a] for a in ['Static@I','Budget64@I','Fleet@J','Rolling@I']]+[['Rolling@I','FlowQuota@I']],
          design='C standard seven arms, plus two-stage baseline (one extra arm per tape). No new tuning, common I for all but the historic bridge.',
          precision='Pilot SD by map uses four B01 replications. Fixed 16 per map. Effects smaller than the estimated MDE may be unresolved. No equivalence claim.',
          attachments=['protocols/C01_decision.md','protocols/B01_power.csv'],
          objective='isolate competition, both opportunity terms, and quota-adapted Flow. Secondary: exact pricing, reference allocator, original motion and independent reoptimization.')
