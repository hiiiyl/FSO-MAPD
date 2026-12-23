"""Freeze before simulation. A new key is required when protocol, input or code changes."""
from .execute import *
from trc.design import sim_sources
import traceback,argparse
from datetime import datetime
def files(p):
    names=('__init__','common','run','execute','flowpolicy','switch','verify',p['plan'],*p.get('plugins',[]),*p.get('other',[]))
    return {**sim_sources(),**digest_tree([BASE/(k+'.py') for k in names]+[ROOT/'trc/verify.py']+[BASE/k for k in p.get('attachments',[])])}

def check(p):
    live=files(p)
    if live!=p['code']:raise ValueError([k for k in live if live[k]!=p['code'].get(k)])
    assert __debug__

def freeze(key,plan):
    dest=OUT/key
    assert not (dest/'protocol.json').exists()
    spec=module(plan)
    p=spec.setup(key)
    p.update(key=key,plan=plan,star=STAR,original=OLD.name,parent='fd179ec',
           primary_window='[H/4,3H/4) after all step events',init_n=24,original_H=720,
           inference='Two loads averaged before paired, map-stratified resampling. Equal map weight. Bonferroni percentile family. Positive = lower backlog of focus policy.',
           draws=20000,random_seed=SEED,stop='fixed panel, require all cells, no outcome-based extension or removals',
           response='All observable releases through H-30, observed inclusive at 30. Also terminal service on all released.',
           safety='zero debit, separation >=0.75 including independent move/hover combinations',
           software=environment(),created=datetime.now().astimezone().isoformat())
    p['code']=files(p)
    manifest=[]
    seeds=[]
    new={}
    for r,arms in spec.tapes(p):
        token='_'.join([r['map'],str(r['rep']),r['condition']])
        h=put(dest/'inputs'/(token+'.json.gz'),r)
        for s,v in r['seeds'].items():
            assert new.setdefault(v,(r['map'],r['rep'],s))==(r['map'],r['rep'],s)
        seeds.append(dict(input_id=token,sha=h,ns=r['ns'],**r['seeds'],**{'hash_'+a:b for a,b in r['digests'].items()}))
        for arm in arms:
            manifest.append(dict(id=token+'_'+arm,arm=arm,input_id=token,input_sha=h,
                           **{k:r[k] for k in ('map','rep','condition','steps','n','rate','mask','seed')}))
    for f in OUT.glob('*/seeds.csv'):
        if f.parent!=dest:
            for row in read(f):
                assert not set(new).intersection(int(row[k]) for k in r['seeds'])
    assert len(set(x['id'] for x in manifest))==len(manifest)
    assert len(set(x['input_id'] for x in seeds))==len(seeds)
    table(dest/'manifest.csv',manifest)
    table(dest/'seeds.csv',seeds)
    p.update(inputs=len(seeds),total=len(manifest),manifest=hashfile(dest/'manifest.csv'),seeds=hashfile(dest/'seeds.csv'))
    put(dest/'protocol.json',p)
    md(dest/'protocol.sha256',sha(enc(p)))
    print('Frozen',p['key'],p['total'],sha(enc(p)),flush=True)
    return p

def load(key):
    dest=OUT/key
    p=get(dest/'protocol.json')
    assert sha(enc(p))==(dest/'protocol.sha256').read_text().strip()
    check(p)
    rows=read(dest/'manifest.csv')
    assert p['manifest']==hashfile(dest/'manifest.csv') and len(rows)==p['total']
    assert p['seeds']==hashfile(dest/'seeds.csv')
    for r in read(dest/'seeds.csv'):
        assert hashfile(dest/'inputs'/(r['input_id']+'.json.gz'))==r['sha']
    return p,rows

def one(args):
    key,code,plugins,custom,row,redo=args
    dest=OUT/key
    path=dest/'episodes'/row['id']
    raw=path/'raw.json.gz'
    done=path/'done.json'
    result=None
    if done.exists():
        result=get(done)
        assert result['frozen']==code and result['raw']==hashfile(raw)
        assert all(result[k]==v for k,v in row.items())
        if not redo:return result
    r=get(dest/'inputs'/(row['input_id']+'.json.gz'))
    with module(custom).context(r) if custom else nullcontext():
        if result is None:
            z=simulate(r,row['arm'],plugins)
            digest=put(raw,z)
        elif redo=='replay':
            z=simulate(r,row['arm'],plugins)
            prior=get(raw)
            assert z['cmd']==prior['cmd'] and enc(z['orders'])==enc(prior['orders'])
            assert enc([s['assigned'] for s in z['steps']])==enc([s['assigned'] for s in prior['steps']])
        out=score(r,get(raw),row['arm'])
    if result is not None:
        assert enc(out)==enc({k:result[k] for k in out})
        return result
    obj=dict(**row,**out,raw=digest,frozen=code)
    put(done,obj)
    return obj

def main(key,plan='panels',workers=14,redo='',only=False):
    dest=OUT/key
    if not (dest/'protocol.json').exists():freeze(key,plan)
    p,rows=load(key)
    if only:return
    tag=sha(enc(p))
    n=len(rows)
    t=time.perf_counter()
    out={}
    resume=f'python -B -m mechanism_review.run {key} -w {workers}'
    with ProcessPoolExecutor(workers,initializer=engine.start) as pool:
        tasks={pool.submit(one,(key,tag,p.get('plugins',[]),p.get('custom'),row,redo)):row for row in rows}
        fails=[]
        for i,f in enumerate(as_completed(tasks),1):
            row=tasks[f]
            try:out[row['id']]=f.result()
            except Exception:
                fails.append(row['id'])
                with (dest/'exceptions.jsonl').open('ab') as fp:
                    fp.write(enc(dict(when=time.time(),row=row,error=traceback.format_exc()))+b'\n')
                if len(fails)>=3:
                    for job in tasks:job.cancel()
                    raise
            if i%16==0 or i==n or len(fails) and i==1:
                progress(dest,redo or 'simulate',len(out),n,fails,(time.perf_counter()-t)*(n-i)/i,resume)
        if fails:raise RuntimeError(fails)
    check(p)
    assert len(out)==n
    table(dest/'per_episode.csv',[out[r['id']] for r in rows])
    table(dest/'raw_index.csv',[dict(id=r['id'],raw='episodes/'+r['id']+'/raw.json.gz',sha=out[r['id']]['raw']) for r in rows])
    now=time.time_ns()
    log=dict(frozen=tag,complete=True,episodes=n,wall_s=time.perf_counter()-t,phase=redo or 'execute',
             workers=workers,finished=datetime.now().astimezone().isoformat(),table=hashfile(dest/'per_episode.csv'))
    put(dest/f'pass_{now}.json',log)
    print(log,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('key')
    ap.add_argument('-p','--plan',default='panels')
    ap.add_argument('-w','--workers',type=int,default=14)
    ap.add_argument('--redo',choices=['verify','replay'],default='')
    ap.add_argument('--only',action='store_true')
    main(**vars(ap.parse_args()))
