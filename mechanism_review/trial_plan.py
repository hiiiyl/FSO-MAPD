"""Fixed second confirmation and out-of-domain designs. Specify all before running."""
from .common import *
from . import external,panels

MAIN='Drop@Gate Duplicate@Gate Unpriced@Gate FlowQuota@Gate Budget64@J FLocal@J'.split()
CORE='Dispatch@Gate'
def setup(key):
    q=dict(focus=CORE,plugins=['finalpolicy','riskprice','capacity','temporal','rolling'],
        other=['panels','lanes','handoff','cohort','batchvalue','survive','external'],custom='lanes',
        attachments=['protocols/survival.json','protocols/final_decision.md','protocols/T01_power.csv'],
        primary=[],H=720)
    if key=='T01':
        a=[n+'@Gate' for n in ('Dispatch Drop Duplicate Unpriced Untimed UniformFree NoQuality FloorOnly BonusOnly StrongCare '
                'NoLoad MyopicTarget Alternative SlotWide SlotOwn SlotNow SlotFlat SlotPlain Ponly On Off Indep FlowQuota Rolling Budget64 FLocal').split()]
        a+=['Dispatch@I','Dispatch@M','Dispatch@J','Dispatch@no_next','Dispatch@GateJ','Budget64@J','FLocal@J','Fleet@J',
            'Budget64@I','FLocal@I','PoolBase@I','PoolJoint@I']
        q.update(ns='CONF-R2-T01',maps=MAPS,levels=LOADS,reps=16,arms=a,primary=[[CORE,b] for b in MAIN],
           secondary=[['SlotWide@Gate',v+'@Gate'] for v in ('SlotOwn','SlotNow','SlotFlat','SlotPlain','Ponly','Budget64','FlowQuota')]+[['PoolJoint@I','PoolBase@I'],['Dispatch@I','Dispatch@no_next'],['Dispatch@M','Dispatch@I'],
             ['Dispatch@J','Dispatch@M'],['Dispatch@GateJ','Dispatch@J'],['Dispatch@I','Budget64@I'],
             ['Dispatch@I','FLocal@I'],['Dispatch@J','Budget64@J'],['Dispatch@J','FLocal@J'],['On@Gate','Off@Gate'],
             ['On@Gate','Indep@Gate'],['On@Gate','Ponly@Gate'],['Budget64@Gate','Budget64@I'],['FLocal@Gate','FLocal@I']],
           interactions=[[CORE,b+'@Gate','Dispatch@I',b+'@I'] for b in ('Budget64','FLocal')]
                      +[[CORE,'Unpriced@Gate','Untimed@Gate','UniformFree@Gate'],
                        [CORE,'BonusOnly@Gate','FloorOnly@Gate','NoQuality@Gate'],
                        [CORE,'Dispatch@I','Dispatch@GateJ','Dispatch@J']],
           objective='Simultaneous family on B only. Compare no allocation to the return cohort, independent first-order pricing, no long-trip price, matched Flow, and original ALNS-64 and FLocal with J. Other tests are secondary.')
    elif key=='X01':
        q.update(ns='TRANSFER-R2-X01',maps=external.MNEW,levels=['0.80','1.00','1.40','small','large','tidal','hub','burst'],reps=8,
            arms=[CORE,'Drop@Gate','Duplicate@Gate','Budget64@Gate','FlowQuota@Gate','Dispatch@I','FLocal@Gate','Ponly@Gate','SlotWide@Gate'],
            custom='external',objective='Exploratory only. Report by condition. The three new maps have different connectivity. Nominal demand in small, large, tidal, hub and burst equals 1.00. Fleet changes keep 24 starting orders. No target on a cross-condition mean.')
    elif key=='L01':
        q.update(ns='LONG-R2-L01',maps=MAPS,levels=LOADS,reps=5,H=2160,arms=[CORE,'Drop@Gate','Duplicate@Gate','Budget64@Gate','FlowQuota@Gate','Ponly@Gate','SlotWide@Gate'],
            custom='external',objective='Exploratory finite 2160-step congestion. The primary window is [540,1620). No extrapolation to stability.')
    elif key=='S01':
        q.update(ns='STATIONS-R2-S01',maps=MAPS,levels=['original','limited'],reps=6,
           arms=[CORE,'Drop@Gate','Duplicate@Gate','Budget64@Gate','FlowQuota@Gate','FLocal@Gate'],
           custom='external',objective='Service capacity sensitivity at 0.8 of the reference. Pair FCFS and original within inputs. Report both and their difference, never a pooled claim.')
    else:raise KeyError(key)
    assert len(set(q['arms']))==len(q['arms'])
    return q

def tapes(p):
    if p['key']=='T01':yield from panels.tapes(p)
    elif p['key']=='S01':
        for rep in range(p['reps']):
            for m in p['maps']:
                r=panels.cases(p['ns'],'E1',m,rep,STAR)['0.80']
                for name in p['levels']:
                    yield external.modify(r,name),p['arms']
    else:yield from external.tapes(p)

def pilot():
    from .statistics import Results
    z=NormalDist().inv_cdf(1-.025/len(MAIN))+NormalDist().inv_cdf(.8)
    rows=[]
    for (key,a),pairs in [
        (('D06','Cohort@Gate'),['NoLater@Gate','OwnOffer@Gate','NoPrice@Gate']),
        (('C01','On@I'),['FlowQuota@I']),
        (('D07','PriceGoal@Gate'),['Budget64@J','FLocal@J'])]:
        s=Results(key)
        for b in pairs:
            d=s.series(b)-s.series(a)
            sd=d.std(1,ddof=1)
            se=np.linalg.norm(sd)/16.
            rows.append(dict(source=key,target=MAIN[len(rows)],pilot=a,proxy=b,rep=d.shape[1],proposed=16,
               family=len(MAIN),coefficient=z,**dict(zip(s.maps,sd)),se=se,mde=z*se))
    table(BASE/'protocols/T01_power.csv',rows)
    return rows
if __name__=='__main__':print(pilot())
