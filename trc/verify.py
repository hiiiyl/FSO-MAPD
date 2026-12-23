"""Independent replay of the event ledger, executed geometry and all possible hover outcomes."""
from .runner import *
from .metrics import window
from .scenarios import zone
from .io import *
from numba import njit
from math import floor
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from scipy.spatial.distance import cdist

@njit(cache=True)
def separation(pts,wants,end,mask):
    # Recalculate with clamped Euclidean projection in relative velocity coordinates.
    # For each pair the current separation is checked as well as both single holds.
    h,n=end.shape
    minima=np.full(h,1.e6)
    robust=1.e6
    for t in range(h):
        for i in range(n):
            p=pts[t,i]
            q=wants[t,i]
            a,b=p%60,p//60
            u,v=q%60-a,q//60-b
            assert 0<=p<3600 and 0<=q<3600 and abs(u)<=1 and abs(v)<=1
            assert not mask[b,a] and not mask[b+v,a+u] and not mask[b,a+u] and not mask[b+v,a]
            for j in range(i):
                r=pts[t,j]
                x,y=a-r%60,b-r//60
                vi=(end[t,i]%60-a)-(end[t,j]%60-r%60)
                vj=(end[t,i]//60-b)-(end[t,j]//60-r//60)
                d=vi*vi+vj*vj
                s=0. if d==0 else min(1.,max(0.,-(x*vi+y*vj)/d))
                minima[t]=min(minima[t],(x+s*vi)**2+(y+s*vj)**2)
                if max(abs(x),abs(y))<=2:
                    for m in (0,1):
                        for k in (0,1):
                            dx=m*u-k*(wants[t,j]%60-r%60)
                            dy=m*v-k*(wants[t,j]//60-r//60)
                            den=dx*dx+dy*dy
                            z=0. if den==0 else min(1.,max(0.,-(x*dx+y*dy)/den))
                            dist2=(x+z*dx)**2+(y+z*dy)**2
                            robust=min(robust,dist2)
                            assert dist2>=.5625
    return np.sqrt(minima),np.sqrt(robust)

def validate_episode(args):
    out,row=args
    try:
        meta=validate(out,row)
        r=inputs(out,row)
        z=get(episode_path(out,row)/'raw.json.gz')
        steps,orders=z['steps'],z['orders']
        assert len(steps)==H and [x['t'] for x in steps]==list(range(H))
        assert len(r['requests'])==len(set(x['id'] for x in orders))==len(orders)
        cmd=np.array([x['cmd'] for x in steps],dtype='<i4')
        assert sha(cmd.tobytes())==meta['command']==z['cmd']
        ends=np.array([x['ends'] for x in steps],dtype=np.int64)
        starts=np.vstack(([x+60*y for x,y in r['starts']],ends[:-1]))
        desired=np.where(cmd<0,starts,cmd)
        assert np.array_equal(ends,np.where(r['flags'],desired,starts))
        mins,robust=separation(starts,desired,ends,workload.map_mask(r['mid']))
        assert mins.min()>=.75 and np.allclose(mins,[s['min_distance'] for s in steps],rtol=0,atol=1e-12)
        assert [s['command_sha'] for s in steps]==[sha(c.tobytes()) for c in cmd]
        assert meta['min_distance']==min(mins)
        assert len(z['snapshots'])>=36 and set(range(0,H,20))<={s['t'] for s in z['snapshots']}
        hist=np.zeros((4,H+1),np.int64)
        occupied=np.zeros((N,H),bool)
        picked=defaultdict(list)
        visits=defaultdict(list)
        limited=row['condition']=='limited'
        for ix,(o,x) in enumerate(zip(orders,r['requests'],strict=True)):
            uid,t,i,j,pr,d,l=x[:7]
            assert [o[k] for k in ['id','release','pickup','drop','priority','dist','length']]==[uid,t,r['sites'][i],r['sites'][j],pr,d,l]
            hist[0,t]+=1
            a,b,c,agent=o['assigned'],o['picked'],o['delivered'],o['uav']
            if a is None:
                assert b is c is agent is None and o['end']=='waiting'
                continue
            assert t<=a<H and 0<=agent<N and not occupied[agent,a:c].any()
            occupied[agent,a:c]=True
            hist[1,a]+=1
            picked[a].append((agent,2*ix))
            if b is not None:
                assert a<b<=H
                hist[2,b-1]+=1
            if c is not None:
                assert b is not None and b<c<=H and o['end']=='delivered'
                hist[3,c-1]+=1
            for phase,(begin,end,pt) in enumerate(((a,b,o['pickup']),(b,c,o['drop']))):
                if begin is None:continue
                pts=ends[begin:end,agent]
                near=(pts%60-pt[0])**2+(pts//60-pt[1])**2<=1
                if not limited:
                    assert near.any()==(end is not None)
                    if end is not None:assert near[-1] and not near[:-1].any()
                elif near.any():
                    arr=begin+int(near.argmax())+1
                    visits[tuple(pt)].append((arr,agent,2*ix+phase,end))
                    assert (pts[near.argmax():]==pts[near.argmax()]).all()
                else:assert end is None
        accum=hist.cumsum(axis=1)
        for j,keys in enumerate([('requests','accepted'),('assigned',),('pickups',),('deliveries',)]):
            for k in keys:
                if k=='assigned':
                    for t,s in enumerate(steps):
                        assert sorted(map(tuple,s[k]))==sorted(picked[t])
                else:assert np.array_equal(hist[j,:H],[s[k] for s in steps])
        for k,i,j in [('pending',0,1),('empty',1,2),('loaded',2,3),('Q',0,3)]:
            assert np.array_equal(accum[i,:H]-accum[j,:H],[s[k] for s in steps])
        assert np.array_equal((starts!=ends).sum(axis=1),[s['flight'] for s in steps])
        assert all(s['flight']+s['hover']==N for s in steps)
        assert all(s['decision'].get('long_admitted',0)>=s['decision'].get('quota',0) for s in steps)
        # Independent FCFS replay. Service begins at arrival, first added dwell interval is the next tick.
        expected=[]
        used=[set() for _ in range(H)]
        queued=np.zeros(H,dtype=int)
        for pt,v in visits.items():
            free=0
            for arr,i,k,end in sorted(v):
                begin=max(free,arr)
                free=begin+SERVICE
                queued[arr:begin]+=1
                assert end==(free if free<=H else None)
                if begin<=H:expected.append([k,i,list(pt),arr,begin,free])
                for t in range(begin,min(free,H)):used[t].add((pt,i))
        assert sorted(expected)==sorted(z['service'])
        assert all(used[t]=={(tuple(p),i) for p,i in s['occupancy']} and queued[t]==s['station_wait'] for t,s in enumerate(steps))
        assert meta['checks']==N*(N-1)//2*H
        Q=accum[0,:H]-accum[3,:H]
        assert abs(Q[180:540].mean()-meta['B'])<1e-12
        assert abs(sum((o['delivered'] or H+1)-o['release']-1 for o in orders)-Q.sum())==0
        assert meta['n_delivered']==len(z['finished']) and meta['n_orders']==len(orders)
        if row['suite']=='E3' and row['arm']=='Fleet':
            assert len(z['motion'])==H-1
            assert all(x['sum_J']<=x['sum_M']+1e-7<=x['sum_I']+2e-7 and 2*x['sum_J']+1e-7>=x['sum_M'] for x in z['motion'])
        if row['suite']=='E2':
            assert len(z['space'])==H//5
            assert all(x['D'] is None or 0<=x['D']<=1.0000000001 for x in z['space'])
            if row['arm']=='Fleet':assert all(x['error']<1e-8 for x in z['markets'])
        return dict(**meta,min_robust=min(robust,1.) if robust==1.e3 else robust,verified=1)
    except Exception as e:
        return dict(id=row['id'],error=str(e),detail=traceback.format_exc(),verified=0)

def main():
    out,p,rows=frozen()
    assert not (out/'STOP.json').exists()
    assert sha(enc(p))==out.name
    for line in (out/'inputs.sha256').read_text().splitlines():
        v,f=line.split('  ')
        assert sha((out/f).read_bytes())==v
    start_at=time.perf_counter()
    good=[]
    bad=[]
    with ProcessPoolExecutor(min(10,p['workers'])) as pool:
        for i,x in enumerate(pool.map(validate_episode,[(out,r) for r in rows],chunksize=4),1):
            if x['verified']:good.append(x)
            else:bad.append(x)
            if i%256==0 or i==len(rows):
                progress(out,'verify',i-len(bad),len(rows),[x['id'] for x in bad][:10],
                         round((time.perf_counter()-start_at)*(len(rows)-i)/i,1),'python -m trc verify')
    table(out/'failures.csv',bad,['id','error','detail','verified'])
    table(out/'per_episode.csv',good)
    checks=dict(complete=len(good)==len(rows),planned=len(rows),verified=len(good),failures=len(bad),
                exceptions=len((out/'exceptions.jsonl').read_bytes().splitlines()) if (out/'exceptions.jsonl').exists() else 0,
                standard=Counter(x['suite'] for x in good if x['panel']=='standard'),extra=Counter(x['arm'] for x in good if x['panel']!='standard'),
                inputs=len(get(out/'streams.json')),source_sha=sha(enc(p['sources'])),protocol_hash=out.name,
                per_episode_sha=sha((out/'per_episode.csv').read_bytes()))
    for name,rs in [('all',good),('primary_matrix',[x for x in good if x['panel']=='standard'])]:
        if rs:checks[name]=dict(steps=len(rs)*H,orders=sum(x['n_orders'] for x in rs),
           checks=sum(x['checks'] for x in rs),minimum=min(x['min_distance'] for x in rs),
           fallbacks=sum(x['fallbacks'] for x in rs),violations=sum(x['violations'] for x in rs),
           last_quarter_no_completions=sum(x['last_done']==0 for x in rs),
           min_robust=min(x['min_robust'] for x in rs),storage=sum(x['written_bytes'] for x in rs))
    put(out/'checks.json',checks)
    print(checks)
    assert not bad and not checks['exceptions'],bad[:1]
