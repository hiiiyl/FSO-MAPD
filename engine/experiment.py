"""Regenerate matched literature and ablation panels with one common full method."""
import confirm_run as cr
from city import region
from confirm_run import ROOT,patch,ExitStack,p,trial,renew,Network,orders,layouts,np
from select_policy import select,connectivity,option_improve,fast_improve
from dataclasses import asdict
from contextlib import nullcontext
from importlib import import_module
from concurrent.futures import ProcessPoolExecutor,as_completed
from analysis import verify
import time,sys,json,argparse,hashlib,os
import local,paper_motion
from workload import map_mask
NAMES=['LHistory','ALNS','Budget64','LRoute','LFlat','I','J','no_next','no_search','pibt','hindrance','flow','mca']
BASE={'ac':77000000,'bc':79000000,'pc':72000000,'pp':71000000,'ap':78000000,'bp':80000000}
def sha(data):return hashlib.sha256(data).hexdigest()
def initialize():
    if os.environ.get('CACHE_DIST')=='1':
        import fast_distance
        fast_distance.install()
    if os.environ.get('CACHE_MCA')=='1':
        import fast_mca
        fast_mca.install()
def execute(tape,seed,name):
    selected,imp=select(tape.net)
    use={'I':'rni','J':'rnom','no_search':'flat','no_next':'rnf'}.get(name,selected)
    method={'rni':option_improve,'rnom':fast_improve}.get(use,renew.improve)
    def plan(*args,**kw):
        kw['depth']=2
        if name in ('pibt','hindrance'):return paper_motion.plan(*args,**kw,arm=name)
        return trial.plan(*args,**kw,arm=use,log=[])
    with ExitStack() as ctx:
        if name in ['flow','mca']:
            service=import_module(name).Demand
            ctx.enter_context(patch.object(p.s,'demand_for',lambda _:service))
        else:
            alloc=cr.variant(name) if name in ['LHistory','LRoute','LFlat','ALNS','Budget64','SameCost'] else local.LHistory
            ctx.enter_context(patch.object(p.d,'JointAllocator',alloc))
        ctx.enter_context(patch.object(p.pl,'plan',plan))
        ctx.enter_context(patch.object(renew,'improve',method))
        r=p.s.simulate(tape,seed,'fleet')
        r['checks'],_=p.s.audit_row(r,tape)
    return r,selected,use
def work(task):
    key,c,j,names=task
    city=key.endswith('c');base=BASE[key];seed=base+100*c+j
    n,h=(24,120) if city and c<4 else (32,180)
    if key in ('ac','bc','ap','bp'):
        import city as sim
        return sim.work(('city' if city else 'paired',base,c,j,names))
    if not city:masks,cells=layouts(1000+100*c+j)
    rows=[]
    for layout in (['city'] if city else ['open','aisles']):
        for arm in names:
            with region(c,n) if city else patch.object(orders,'district',lambda *args:(Network(masks[layout]),cells,(0,0))):
                tape=p.s.MissionTape(p.s.design_case(n,h,c%4,j%16),seed)
                if city:assert np.array_equal(tape.net.mask,map_mask(tape.d.map_id))
                r,selected,use=execute(tape,seed,arm)
            assert not (r['charged'] or r['collision'] or r['fallbacks']) and r['checks']==n*(n-1)//2*h
            row={k:r[k] for k in 'tape completed throughput weighted_service released checks fallbacks charged collision task_distance_sum response_sum mission_return'.split()}
            material=(asdict(tape.d),tape.starts,asdict(tape.waves),tape.arrivals,tape.flags,tape.link)
            row.update(c=c,j=j,n=n,h=h,arm=arm,layout=layout,seed=seed,planner=selected,
                use=arm if arm in ('hindrance','pibt') else use,degree=connectivity(tape.net.mask.shape,tape.net.key),
                cmd=sha(np.array(r['commands'],dtype='<i4').tobytes()),inputs=sha(json.dumps(material,sort_keys=True).encode()),
                mask=sha(tape.net.mask.tobytes()),late=sum(f[1]>=h//2 for f in r['finishes']))
            rows.append(row)
    return rows
def tasks(key,names,dest):
    city=key[-1]=='c'
    complete=set()
    if dest.exists():
        for raw in dest.read_bytes().splitlines():
            r=json.loads(raw)
            k=(r['seed'],r['layout'],r['arm'])
            assert k not in complete
            complete.add(k)
    for mid in range(4):
        for j in range(mid,16 if city else 32,4):
            for c in range(8 if city else 2):
                s=BASE[key]+100*c+j
                todo=[arm for arm in names if (s,'city' if city else 'open',arm) not in complete]
                if todo:yield (key,c,j,todo)
def main():
    verify()
    cli=argparse.ArgumentParser()
    cli.add_argument('key',choices=list(BASE))
    cli.add_argument('dest')
    cli.add_argument('arms',nargs='+',choices=NAMES+['SameCost'])
    cli.add_argument('--jobs',type=int,default=10)
    cli.add_argument('--only',type=int,default=0)
    args=cli.parse_args()
    dest=ROOT/'results'/(args.dest+'.jsonl')
    remaining=list(tasks(args.key,args.arms,dest))
    if args.only:remaining=remaining[:args.only]
    ts=time.perf_counter()
    print(args.key,args.dest,args.arms,'tasks',len(remaining),'workers',args.jobs,flush=True)
    if not remaining:return
    with dest.open('a') as f,ProcessPoolExecutor(args.jobs,initializer=initialize) as pool:
        pending={pool.submit(work,k):k for k in remaining}
        for i,fut in enumerate(as_completed(pending),1):
            rows=fut.result()
            f.write(''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows));f.flush()
            if i<=2 or i%8==0 or i==len(remaining):
                print(args.dest,i,len(remaining),round(time.perf_counter()-ts,2),flush=True)
if __name__=='__main__':main()
