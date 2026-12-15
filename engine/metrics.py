"""Evaluation of a locked full-grid policy. No simulation imports for offline analysis."""
import json,math,statistics,csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
from gate_inputs import load_inputs,verify_rows
from goal_lock import verify,R,H

def read(k,parts):
    return [r for part in parts for r in map(json.loads,(R/f'round{k}_{part}.jsonl').read_bytes().splitlines())]
def check(k,context=False):
    plan=verify(k)
    inputs=load_inputs(R/f'round{k}_inputs.jsonl')
    if context:
        parts=['ablation','literature']
        arms=[plan['policy'],*plan['mechanism'],*plan['controls']]
        bases=plan['starts'][2:]
    else:
        parts=['a','b']
        arms=plan['primary']
        bases=plan['starts'][:2]
    rows=read(k,parts)
    audit=verify_rows(rows,inputs)
    assert len(rows)==len(bases)*128*len(arms)
    assert len(inputs)==384 and set(audit['arms'])==set(arms) and audit['bases']==bases
    g=defaultdict(dict)
    for r in rows:
        s=r['seed'];n=r['n'];h=r['h']
        assert r['checks']==n*(n-1)//2*h
        assert not any(r[x] for x in ('collision','charged','fallbacks'))
        assert 0<=r['late']<=r['completed']<=r['released']
        assert abs(r['throughput']-r['completed']/h)<1.e-12
        assert len(bytes.fromhex(r['cmd']))==32
        assert r['planner']=='rnom'
        if r['arm'] not in plan['controls']:
            a=r['alloc']
            assert a[0]>=r['completed'] and a[1]>=a[2] and r['count']>=a[3]
        else:
            expected={'no_search':'flat','I':'rni','no_next':'rnf','pibt':'pibt','hindrance':'hindrance'}
            assert r['use']==expected.get(r['arm'],'rnom')
        g[s][r['arm']]=r
    assert set(g)=={b+100*c+j for b in bases for c in range(8) for j in range(16)}
    assert all(set(d)==set(arms) for d in g.values())
    audit['checks']=sum(r['checks'] for r in rows)
    return {k:g[k] for k in sorted(g)},audit

def compare(g,arm,alt,alpha=.05,family=2,metric='throughput',ratio=1.,subset=None):
    units=defaultdict(list)
    for k,arms in g.items():
        row=arms[arm]
        if subset and not subset(row):continue
        units[row['base'],row['c']].append([row[metric],arms[alt][metric]])
    assert len({len(u) for u in units.values()})==1 and len(next(iter(units.values())))>1
    data=np.array(list(units.values()),float)
    raw=data[:,:,0]-data[:,:,1]
    d=data[:,:,0]-ratio*data[:,:,1]
    l,n=d.shape
    v=d.var(axis=1,ddof=1)/n
    df=float(v.sum()**2/(v@v/(n-1))) if v.sum() else np.inf
    half=float(t.ppf(1.-alpha/(2*family),df)*np.sqrt(v.sum())/l)
    z=float(d.mean());left,right=data.mean((0,1))
    return dict(arm=arm,other=alt,N=l*n,rate=float(left),base_rate=float(right),
        percent=float(100*(left/right-1)),change=z,lo=z-half,hi=z+half,
        win=int((raw>1e-12).sum()),tie=int((abs(raw)<=1e-12).sum()),loss=int((raw< -1e-12).sum()),
        metric=metric,ratio=ratio,alpha=alpha,family=family)
def totals(g,arm):
    rows=[d[arm] for d in g.values()]
    t={f:sum(r[f] for r in rows) for f in ['released','completed','late','weighted_service','response_sum','task_distance_sum','checks']}
    n=t['completed']
    t.update(zero=sum(r['completed']==0 for r in rows),response=t['response_sum']/n,
             priority_average=t['weighted_service']/n)
    if 'alloc' in rows[0]:
        a=np.sum([r['alloc'] for r in rows],axis=0)
        t.update(admitted=int(a[0]),long=int(a[1]),required=int(a[2]),share=float(a[1]/a[0]))
    return t

def evaluate(k,context=False):
    plan=verify(k)
    g,audit=check(k,context)
    arm=plan['policy']
    alpha=plan['alpha']
    out={'audit':audit,'totals':{a:totals(g,a) for a in next(iter(g.values()))}}
    if context:
        others=plan['controls']+plan['mechanism']
        out['comparisons']={o:compare(g,arm,o,.05,len(others)) for o in others}
        return out
    primary={}
    for alt in plan['primary'][1:]:
        z=compare(g,arm,alt,alpha)
        threshold=compare(g,arm,alt,alpha,ratio=1.+plan['minimum'])
        batches=[compare(g,arm,alt,alpha,4,subset=lambda r:r['base']==b) for b in plan['starts'][:2]]
        primary[alt]=dict(combined=z,threshold=threshold,batches=batches,
           groups={label:compare(g,arm,alt,alpha,4,subset=lambda r:(r['c']%4>=2)==bool(t)) for t,label in enumerate(('district','citywide'))},
           maps={str(9400+j):compare(g,arm,alt,alpha,8,subset=lambda r:r['j']%4==j) for j in range(4)},
           priority=compare(g,arm,alt,alpha,metric='weighted_service'),
           min_drop_map=min(compare(g,arm,alt,alpha,subset=lambda r:r['j']%4!=j)['percent'] for j in range(4)),
           passing=bool(z['percent']>=100*plan['minimum'] and z['lo']>0 and min(w['change'] for w in batches)>0))
    out.update(primary=primary,passed=all(v['passing'] for v in primary.values()))
    best={s:dict(d,oracle=max((d['ALNS'],d['Budget64']),key=lambda r:r['completed'])) for s,d in g.items()}
    out['oracle']=compare(best,arm,'oracle',alpha,1)
    return out

if __name__=='__main__':
    k=int(sys.argv[1])
    context='--context' in sys.argv
    out=evaluate(k,context)
    (R/f"round{k}_{'context' if context else 'verdict'}.json").write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(out['audit'])
    if context:
        for a,z in out['comparisons'].items():print(a,z['percent'],z['lo'],z['hi'])
    else:
        for a,v in out['primary'].items():
            print(a,v['combined'],[z['percent'] for z in v['batches']],v['threshold']['lo'])
        print('Passed:',out['passed'])
