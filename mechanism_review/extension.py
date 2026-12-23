"""Additional sealed application study after D08. No outcome from T01 or any transfer panel is used."""
from .common import *
from . import trial_plan
from .external import environment_maps
from .integrate import context as integrated
from contextlib import contextmanager
from unittest.mock import patch
from . import external

FOCUS='SlotWide@Chain'
refs=['SlotNow@Chain','SlotOwn@Chain','SlotWide@Gate','FlowQuota@Chain','Budget64@J','FLocal@J']
def setup(key):
    assert key in ('T02','X02','S02','L02')
    p=trial_plan.setup(key[:-1]+'1')
    p['ns']=('CONF-' if key=='T02' else 'STRESS-')+'R2-'+key
    p.update(focus=FOCUS,custom='extension',primary=[],secondary=[],interactions=[])
    p['other']+=['integrate','trial_plan']
    p['attachments']+=['protocols/application.md','protocols/T02_power.csv']
    if key=='T02':
        p.update(arms=[FOCUS]+refs+['SlotPlain@Chain','SlotFlat@Chain','Ponly@Chain','Dispatch@Gate','Dispatch@Chain',
                  'Budget64@Chain','Budget64@Gate','FLocal@Chain','FLocal@Gate'],
            primary=[[FOCUS,b] for b in refs],
            secondary=[['Dispatch@Chain','Dispatch@Gate'],['Budget64@Chain','Budget64@Gate'],['FLocal@Chain','FLocal@Gate'],
                  ['SlotWide@Gate','Dispatch@Gate'],['SlotWide@Gate','Budget64@Gate'],['SlotWide@Gate','FLocal@Gate']],
            interactions=[[FOCUS,b+'@Chain','SlotWide@Gate',b+'@Gate'] for b in ('Dispatch','Budget64','FLocal')],
            objective='Application confirmation, six simultaneous comparisons on B within T02. Chain changes only the immediate approach potential under Gate. The scheduler is the D04 operational version with legacy long credits. No joint claim across T01 and T02.')
    else:
        p.update(reps=6 if key=='X02' else 4,arms=[FOCUS,'SlotWide@Gate','Budget64@Chain','SlotOwn@Chain'],
              objective='Supplementary operating tests of the application policy. '+p['objective'])
    return p

def tapes(p):
    s=dict(p,key=p['key'][:-1]+'1')
    yield from trial_plan.tapes(s)

@contextmanager
def context(r):
    with environment_maps():
        if r['steps']>1000:
            with patch.object(external.orders.MissionDesign,'case',external.long_case),integrated(r):yield
        else:
            with integrated(r):yield

def pilot():
    from .statistics import Results
    z=NormalDist().inv_cdf(1-.025/len(refs))+NormalDist().inv_cdf(.8)
    rows=[]
    for (key,a),pairs in [
        (('D06','Cohort@Gate'),['NoLater@Gate','OwnOffer@Gate']),
        (('D08',FOCUS),['SlotWide@Gate']),
        (('C01','On@I'),['FlowQuota@I']),
        (('D08',FOCUS),['Budget64@J','FLocal@J'])]:
        s=Results(key)
        for b in pairs:
            d=s.series(b)-s.series(a)
            sd=d.std(1,ddof=1)
            se=np.linalg.norm(sd)/16.
            rows.append(dict(source=key,target=refs[len(rows)],pilot=a,proxy=b,rep=d.shape[1],proposed=16,
               family=len(refs),coefficient=z,**dict(zip(s.maps,sd)),se=se,mde=z*se))
    table(BASE/'protocols/T02_power.csv',rows)
    return rows
if __name__=='__main__':print([r['mde'] for r in pilot()])
