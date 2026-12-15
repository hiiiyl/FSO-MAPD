import json,gzip,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from policy import evaluate,s

def work(args):
    c,j,seed,arm,folder=args
    n,h=(24,120) if c<4 else (32,180)
    tape=s.MissionTape(s.design_case(n,h,c%4,j%16),seed)
    r=evaluate(tape,seed,arm)
    assert r['checks']==n*(n-1)//2*h and not r['charged'] and not r['collision']
    filename=Path(folder)/f'{seed}-{arm}.json.gz'
    with gzip.open(filename,'wt') as f: json.dump(r,f)
    out={k:r[k] for k in 'policy seed tape completed throughput weighted_service task_distance_sum released checks fallbacks charged collision'.split()}
    stats=r['search_stats']
    return dict(out,c=c,j=j,h=h,calls=len(stats),solved=sum(int(x[1]) for x in stats),novel=sum(int(x[2]) for x in stats))

if __name__=='__main__':
    folder='confirm'
    Path(folder).mkdir()
    tasks=[(c,j,49900000+100*c+j,a,folder) for j in range(32) for c in range(8) for a in ('base','memory','opt')]
    with ProcessPoolExecutor(10) as pool,open('confirm.jsonl','x') as f:
        for row in pool.map(work,tasks): print(json.dumps(row),file=f,flush=True)
