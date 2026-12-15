"""Full-city matched batches. Each row is an independently replayed simulation."""
import confirm_run as cr
import argparse,os,sys,json,time,importlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path
import city,analysis
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
def start():
    import fast_distance,fast_routes
    fast_distance.install()
    fast_routes.install()
    if os.getenv('QUICK','1')!='0':
        import quick_bell
        quick_bell.install()
        if os.getenv('Q_VAC')=='1':
            import quick_motion
            quick_motion.install()
def alloc(name):
    if name.startswith('F'):return getattr(importlib.import_module('city_policy'),name)
    return original(name)
original=cr.variant
def task(q):
    base,c,j,arms=q
    rows=[]
    for arm in arms:
        name,sep,motion=arm.partition('@')
        with ExitStack() as st:
            st.enter_context(patch.object(cr,'variant',alloc))
            if motion:
                raise ValueError('Use the registered motion arms in context_arms.py')
            row,=city.work(('city',base,c,j,[name]))
            row.update(arm=arm,base=base)
            rows.append(row)
    return rows
def main():
    analysis.verify()
    ap=argparse.ArgumentParser()
    ap.add_argument('out');ap.add_argument('arms',nargs='+')
    ap.add_argument('--jobs',type=int,default=8)
    ap.add_argument('--base',type=int,default=85000000)
    ap.add_argument('--j',default=','.join(map(str,range(16))))
    ap.add_argument('--c',default='0,1,2,3,4,5,6,7')
    ap.add_argument('--serial',action='store_true')
    a=ap.parse_args()
    path=R/(a.out+'.jsonl')
    done=set()
    if path.exists():
        for row in map(json.loads,path.read_bytes().splitlines()):
            key=row['seed'],row['arm']
            assert key not in done
            done.add(key)
    tasks=[]
    for j in map(int,a.j.split(',')):
        for c in map(int,a.c.split(',')):
            assert 0<=j<16 and 0<=c<8
            names=[name for name in a.arms if (a.base+c*100+j,name) not in done]
            if names:tasks.append((a.base,c,j,names))
    print(a.out,len(tasks),a.arms,flush=True)
    if not tasks:return
    t=time.perf_counter()
    with ExitStack() as st:
        f=st.enter_context(path.open('a'))
        if a.serial:
            start()
            it=map(task,tasks)
        else:
            pool=st.enter_context(ProcessPoolExecutor(a.jobs,initializer=start))
            futures=[pool.submit(task,q) for q in tasks]
            it=(fu.result() for fu in as_completed(futures))
        for i,rows in enumerate(it,1):
            f.write(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows));f.flush()
            if i<=2 or i%8==0 or i==len(tasks):print(a.out,i,len(tasks),round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':main()
