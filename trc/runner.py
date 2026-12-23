"""Immutable input validation, one episode per atomic directory, independent failure ledger."""
from .io import *
from .design import *
from .engine import run as simulate,start
from .metrics import summary
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback,shutil
from collections import Counter,defaultdict
from itertools import groupby

CMD='python -m trc run --suite E1,E2,E3,E4 --resume'
def current():
    return RUNS/(RUNS/'CURRENT').read_text().strip()

def check_manifest(rows):
    keys=set()
    pairs=defaultdict(list)
    base=defaultdict(set)
    per=Counter()
    assert len(rows)==2672
    for row in rows:
        s,m,i,c,a=row['suite'],row['map'],int(row['rep']),row['condition'],row['arm']
        key=s,m,i,c,row['policy'],row['motion']
        assert key not in keys and row['id']=='_'.join([s,m,str(i),c,a])
        keys.add(key)
        assert s in CELLS and i in range(REPS[s]) and c in CELLS[s] and m in ('M0','M1','M2','M3')
        assert (row['policy'],row['motion'])==split(a)
        assert row['namespace'].startswith('CONF') and int(row['seed'])==number(row['namespace'],s,m,i)
        assert int(row['seed']) not in (number('DEV',s,m,i),number('STRESS',s,m,i))
        assert int(row['n'])==N and int(row['H'])==H
        pairs[s,m,i,c].append(row)
        base[s,m,i].add((row['streams'],row['seed']))
        if row['panel']=='standard':per[s]+=1
        assert (row['panel']=='diagnostic')==(a=='FDeadline')
    for (s,m,i,c),rs in pairs.items():
        assert {x['arm'] for x in rs}==set(arms(s))
        assert len({(x['input_id'],x['input_sha'],x['lambda']) for x in rs})==1
    assert len({v for g in base.values() for v in g})==len(base) and all(len(v)==1 for v in base.values())
    assert len(pairs)==4*(16*5+10*3+10*2+8*2)
    assert dict(per)==dict(E1=1280,E2=600,E3=480,E4=192)

def frozen():
    out=current()
    p=get(out/'protocol.json')
    assert out.name==sha(enc(p))
    assert p['sources']==sim_sources(),'source drift'
    env=get(out/'environment.json')
    assert env['packages']==environment()['packages'] and env['python']==sys.version
    for name,digest in p['artifacts'].items():assert sha((out/name).read_bytes())==digest,name
    rows=read(out/'manifest.csv')
    check_manifest(rows)
    return out,p,rows

def episode_path(out,row):
    return out/'episodes'/row['suite']/row['id']

def inputs(out,row):
    path=out/'inputs'/row['input_id']
    b=path.read_bytes()
    assert sha(b)==row['input_sha']
    r=json.loads(gzip.decompress(b))
    assert int(row['seed'])==r['seed'] and sha(enc(r['digests']))==row['streams']
    assert r['ns']==row['namespace'] and r['rate']==float(row['lambda'])
    assert r['suite']==row['suite'] and r['rep']==int(row['rep']) and r['map']==row['map']
    assert r['condition']==('paired' if r['suite']=='E4' else row['condition'])
    return r

def validate(out,row):
    target=episode_path(out,row)
    inputs(out,row)
    info=get(target/'done.json')
    assert info['protocol']==out.name and info['row']==sha(enc(row))
    for key in ('raw.json.gz','summary.json'):
        assert sha((target/key).read_bytes())==info[key],row['id']
    return get(target/'summary.json')

def execute(task):
    out,row=task
    target=episode_path(out,row)
    now=time.perf_counter()
    r=inputs(out,row)
    tmp=target.with_name('.'+target.name+'-'+str(time.time_ns()))
    tmp.mkdir(parents=True)
    try:
        z=simulate(r,row['policy'],row['motion'],row['condition']=='limited')
        assert len(z['steps'])==int(row['H'])
        res={**row,**summary(z,r)}
        dig=put(tmp/'raw.json.gz',z)
        res.update(written_bytes=(tmp/'raw.json.gz').stat().st_size,elapsed_s=time.perf_counter()-now)
        head=put(tmp/'summary.json',res)
        put(tmp/'done.json',{'protocol':out.name,'row':sha(enc(row)),'raw.json.gz':dig,'summary.json':head})
        tmp.rename(target)
        checked=validate(out,row)
        return checked['id']
    except BaseException:
        put(tmp/'exception.json',dict(row=row,trace=traceback.format_exc()))
        raise

def run(suites,jobs,resume):
    out,p,rows=frozen()
    assert set(suites)<=set(CELLS)
    todo=[]
    errors=[]
    jobs=jobs or p['workers']
    assert jobs>=1
    for r in rows:
        if r['suite'] not in suites:continue
        if episode_path(out,r).exists():
            if not resume:raise RuntimeError('Existing data. Use --resume to verify.')
            validate(out,r)
        else:todo.append(r)
    if not todo:
        print('All requested episodes validated.')
        return
    t0=time.perf_counter()
    n=0
    with ProcessPoolExecutor(jobs,initializer=start) as pool:
        for panel,group in groupby(todo,key=lambda x:(x['suite'],x['panel'])):
            tasks=list(group)
            pending={pool.submit(execute,(out,row)):row for row in tasks}
            for i,f in enumerate(as_completed(pending),1):
                r=pending[f]
                try:
                    assert f.result()==r['id']
                except Exception as e:
                    failure=dict(id=r['id'],error=repr(e),detail=traceback.format_exc(),time=time.time())
                    errors.append(r['id'])
                    with (out/'exceptions.jsonl').open('ab') as stream:stream.write(enc(failure)+b'\n')
                    if isinstance(e,AssertionError):
                        for q in pending:q.cancel()
                        put(out/'STOP.json',failure)
                        raise
                n+=1
                if i==1 or i%16==0 or i==len(tasks):
                    eta=round((time.perf_counter()-t0)*(len(todo)-n)/n,1)
                    progress(out,'/'.join(panel),len(rows)-len(todo)+n-len(errors),len(rows),errors,eta,CMD)
    assert not errors,errors
