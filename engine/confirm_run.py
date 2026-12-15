"""Strictly paired comparison with an unchanged single-epoch ALNS."""
from pathlib import Path
import sys,os,time,hashlib,json,argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('RCSR_REFERENCE',str(next((q/'reference' for q in ROOT.parents if (q/'reference/experiments/simulator').exists()),ROOT.parent/'reference')))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
import policy as p
from alns import ALNS
import orders,trial,renew
from maps import layouts,Network
from select_policy import select
def variant(name):
    if name=='ALNS':return ALNS
    if name=='Budget64':
        from alns64 import ALNS as Budget
        return Budget
    if name=='SameCost':
        from control import Transfer
        return Transfer
    if name=='Traffic':
        from traffic_choice import Traffic
        return Traffic
    if name.startswith('L'):
        import local
        return getattr(local,name)
    import value
    return getattr(value,name)
def work(args):
    study,number,c,j,names=args
    city=study=='city'
    seed=number+c*100+j
    n,h=(24,120) if city and c<4 else (32,180)
    cases=['city'] if city else ['open','aisles']
    if not city:masks,cells=layouts(number+100*c+j)
    result=[]
    for layout in cases:
        for name in names:
            with ExitStack() as ctx:
                if not city:
                    ctx.enter_context(patch.object(orders,'district',lambda *args:(Network(masks[layout]),cells,(0,0))))
                tape=p.s.MissionTape(p.s.design_case(n,h,c%4,j%16),seed)
                arm,improve=select(tape.net)
                def plan(*x,**kw):
                    kw['depth']=2
                    return trial.plan(*x,**kw,arm=arm,log=[])
                ctx.enter_context(patch.object(p.pl,'plan',plan))
                ctx.enter_context(patch.object(renew,'improve',improve))
                allocation=variant(name)
                events=[]
                class Checked(allocation):
                    def allocate(self,buildings,positions,idle,pending):
                        eligible,quota=self.quota(idle,pending) if idle and pending else ({},0)
                        picks=super().allocate(buildings,positions,idle,pending)
                        if picks:
                            assert len(picks)==min(len(idle),len(pending))
                            assert len(set(i for i,k in picks))==len(picks)==len(set(k for i,k in picks))
                            assert all(i in idle and k in pending for i,k in picks)
                            long=sum(k in eligible for i,k in picks)
                            assert long>=quota
                            events.append([len(picks),long,quota,int(len(picks)>1),sum(self.length(k) for i,k in picks)])
                        else:assert not idle or not pending
                        return picks
                ctx.enter_context(patch.object(p.d,'JointAllocator',Checked))
                r=p.s.simulate(tape,seed,'fleet')
                before=len(events)
                r['checks'],_=p.s.audit_row(r,tape)
                assert events[:before]==events[before:]
            assert not (r['fallbacks'] or r['collision'] or r['charged']) and r['checks']==n*(n-1)//2*h
            row={k:r[k] for k in 'tape completed throughput weighted_service task_distance_sum released checks fallbacks charged collision response_sum mission_return'.split()}
            row.update(arm=name,layout=layout,n=n,h=h,c=c,j=j,seed=seed,planner=arm,alloc=np.sum(events[:before],0).tolist(),
                        cmd=hashlib.sha256(np.array(r['commands'],dtype='<i4').tobytes()).hexdigest(),
                        latency=np.percentile(r['latency_ms'],[50,95,100]).tolist())
            from dataclasses import asdict
            material=(asdict(tape.d),tape.starts,asdict(tape.waves),tape.arrivals,tape.flags,tape.link)
            row.update(mask=hashlib.sha256(tape.net.mask.tobytes()).hexdigest(),
                inputs=hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest(),
                count=before,late=sum(f[1]>=h//2 for f in r['finishes']))
            result.append(row)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name');a.add_argument('study',choices=['city','paired']);a.add_argument('seed',type=int)
    a.add_argument('indices');a.add_argument('arms',nargs='+');a.add_argument('--jobs',type=int,default=10)
    z=a.parse_args()
    path=ROOT/'results'/(z.name+'.jsonl');path.parent.mkdir(exist_ok=True)
    done={(r['seed'],r['arm']) for r in map(json.loads,path.read_bytes().splitlines())} if path.exists() else set()
    indices=[int(j) for j in z.indices.split(',')] if ',' in z.indices else list(range(int(z.indices)))
    tasks=[]
    for j in indices:
        for c in range(8 if z.study=='city' else 2):
            arms=[b for b in z.arms if (z.seed+100*c+j,b) not in done]
            if arms:tasks.append((z.study,z.seed,c,j,arms))
    start=time.perf_counter()
    with path.open('a') as f,ProcessPoolExecutor(z.jobs) as pool:
        for i,rows in enumerate(pool.map(work,tasks),1):
            f.write(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows));f.flush()
            if i==1 or i%8==0 or i==len(tasks):print(i,len(tasks),round(time.perf_counter()-start,2),flush=True)

