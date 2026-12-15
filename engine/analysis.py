"""Verify locked inputs, common tapes, quota outcomes and stratified paired throughput."""
from pathlib import Path
import numpy as np
from scipy.stats import t
import csv,sys,json,hashlib
ROOT=Path(__file__).resolve().parent
P=ROOT/'results'
BASE={'ac':77000000,'ap':78000000,'bc':79000000,'bp':80000000}
def verify():
    for rec in csv.DictReader((ROOT/'lock.csv').read_text(encoding='utf-8-sig').splitlines()):
        assert hashlib.sha256((ROOT/rec['File'].replace(chr(92),'/')).read_bytes()).hexdigest().upper()==rec['Hash']
    def txt(f):return (ROOT/f).read_text(encoding='utf-8-sig').strip()
    assert txt('src/alns.py').replace('range(16 if m>1','range(64 if m>1')==txt('alns64.py')
    assert hashlib.sha256((ROOT/'src/alns.py').read_bytes()).hexdigest()=='110a1629cc74ff7a3da4a34cc0d0e2e84f8b7383540fea9836ed99f4da791c5b'
def read(name):
    d={}
    for r in map(json.loads,(P/(name+'.jsonl')).read_bytes().splitlines()):
        key=r['seed'],r['layout']
        g=d.setdefault(key,{})
        assert r['arm'] not in g
        g[r['arm']]=r
    return dict(sorted(d.items()))
def checked(name):
    d=read(name)
    city=name[1]=='c'
    expected={'ALNS','Budget64','LHistory'}|({'SameCost'} if name[0]=='a' else set())
    layouts=['city'] if city else ['open','aisles']
    assert len(d)==128
    for c in range(8 if city else 2):
        for j in range(16 if city else 32):
            s=BASE[name]+100*c+j
            group=[d[s,l] for l in layouts]
            for g in group:
                assert set(g)==expected
                assert len({(r['tape'],r['mask'],r['planner'],r['released'],r['n'],r['h']) for r in g.values()})==1
                for r in g.values():
                    assert (c,j)==(r['c'],r['j'])
                    assert (r['n'],r['h'])==((24,120) if city and c<4 else (32,180))
                    assert r['checks']==r['n']*(r['n']-1)//2*r['h'] and not(r['charged'] or r['fallbacks'] or r['collision'])
                    assert r['alloc'][1]>=r['alloc'][2] and r['alloc'][0]>=r['completed']
                    assert abs(r['throughput']-r['completed']/r['h'])<1.e-12
            assert len({g['ALNS']['inputs'] for g in group})==1
            assert len({g['ALNS']['mask'] for g in group})==len(layouts)
    return d

def comparison(records,alt='ALNS',ours='LHistory',family=4,subgroup='all',key='throughput'):
    units={};by={k:[] for k in (alt,ours)}
    for (s,l),g in records.items():
        if subgroup!='all' and subgroup!=l and not(l=='city' and ('district' if g[ours]['c']%4<2 else 'citywide')==subgroup):continue
        for a in dict.fromkeys((alt,ours)):by[a].append(g[a])
        cell=(s//1000000,g[ours]['c'])
        units.setdefault(cell,{}).setdefault(s,[]).append((g[ours][key],g[alt][key]))
    arrays=[np.array([np.mean(v,axis=0) for v in group.values()]) for group in units.values()]
    pairs=np.vstack(arrays)
    diff=pairs[:,0]-pairs[:,1]
    assert len(set(len(v) for v in arrays))==1
    v=np.array([np.var(z[:,0]-z[:,1],ddof=1)/len(z) for z in arrays])
    df=v.sum()**2/sum(q*q/(len(z)-1) for q,z in zip(v,arrays)) if v.sum() else np.inf
    hw=t.ppf(1-.025/family,df)*np.sqrt(v.sum())/len(arrays)
    m=diff.mean()
    return dict(arm=ours,other=alt,units=len(diff),missions=len(by[ours]),rate=pairs[:,0].mean(),base=pairs[:,1].mean(),
            change=m,lo=m-hw,hi=m+hw,percent=m/pairs[:,1].mean()*100,
            win=int((diff>1e-10).sum()),tie=int((np.abs(diff)<=1e-10).sum()),loss=int((diff< -1e-10).sum()),
            completed=sum(r['completed'] for r in by[ours]),compared=sum(r['completed'] for r in by[alt]))
def totals(rows):
    out={}
    for arm in next(iter(rows.values())):
        g=[v[arm] for v in rows.values() if arm in v]
        a={key:sum(r[key] for r in g) for key in ('completed','released','weighted_service','checks','late','count','task_distance_sum','response_sum')}
        a.update(alloc=np.sum([r['alloc'] for r in g],0).tolist(),missions=len(g))
        out[arm]=a
    return out
def report():
    verify()
    raw={k:checked(k) for k in BASE}
    out={}
    for code,groups in [('c',['district','citywide']),('p',['open','aisles'])]:
        a,b=raw['a'+code],raw['b'+code]
        assert not (set(a)&set(b))
        allrows=a|b
        results={}
        for alt in ['ALNS','Budget64']:
            combined=comparison(allrows,alt)
            batches=[comparison(x,alt) for x in [a,b]]
            combined.update(stable=bool(combined['lo']>0 and all(x['change']>0 for x in batches)))
            results[alt]=dict(combined=combined,batches=batches,groups={k:comparison(allrows,alt,subgroup=k,family=8) for k in groups},
                    priority=comparison(allrows,alt,key='weighted_service'))
        results['transfer']=comparison(a,'SameCost',family=2)
        results['totals']=totals(allrows)
        out[code]=results
    (P/'report.json').write_text(json.dumps(out,indent=2))
    for code,v in out.items():
        for alt in ['ALNS','Budget64']:print(code,alt,v[alt]['combined'])
        print(code,'mechanism',v['transfer'])
    return out
if __name__=='__main__':report()
