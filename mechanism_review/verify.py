"""Check event reconstruction (trc.verify extended to variable n, H and independent quota counts)."""
from .common import *
from trc.verify import separation,workload,SERVICE
from math import floor

def verify(r,z,meta,hard=True):
    H,N=r['steps'],r['n']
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
    assert len(z['snapshots'])>=H//20 and set(range(0,H,20))<={s['t'] for s in z['snapshots']}
    hist=np.zeros((4,H+1),np.int64)
    occupied=np.zeros((N,H),bool)
    picked=defaultdict(list)
    visits=defaultdict(list)
    limited=r['condition']=='limited'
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
    assert abs(Q[H//4:3*H//4].mean()-meta['B'])<1e-12
    assert abs(sum((o['delivered'] or H+1)-o['release']-1 for o in orders)-Q.sum())==0
    assert meta['n_delivered']==len(z['finished']) and meta['n_orders']==len(orders)

    released=Counter()
    taken=Counter()
    pending=Counter()
    long_unmet=0
    required=0
    admitted=0
    cursor=0
    for t,x in enumerate(steps):
        for _ in range(x['requests']):
            o=orders[cursor]
            assert o['release']==t
            released[o['length']]+=1
            pending[o['length']]+=1
            cursor+=1
        past=accum[1,t-1]-accum[3,t-1] if t else 0
        slots=min(N-past,sum(pending.values()))
        assert len(picked[t])==slots
        if not slots:continue
        rank=(3*cursor+3)//4
        for q,num in sorted(released.items()):
            rank-=num
            if rank<=0:break
        upper=lambda counts:sum(v for k,v in counts.items() if k>=q)
        need=max(0,min(slots,upper(pending),floor((sum(taken.values())+slots)*(upper(released)/cursor)+.5)-upper(taken)))
        actual=0
        for i,u in picked[t]:
            v=orders[u//2]['length']
            taken[v]+=1
            pending[v]-=1
            actual+=v>=q
        required+=need
        admitted+=actual
        long_unmet+=max(0,need-actual)
        if hard:
            assert actual>=need and actual==x['decision']['long_admitted']
            assert x['decision'].get('quota',need)==need
    return dict(min_robust=robust if robust<1.e5 else 1.,verified=1,quota_unmet=long_unmet,
                long_required=required,long_admitted=admitted)
