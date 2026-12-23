"""CRN wave design. Materialise only exogenous data. Never pass this dictionary to a planner."""
from .io import *
from functools import lru_cache
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import city, orders, workload
from dispatch_rollout import graph_arrays
from reference import Network
from recourse import district_fields

N,H,W,PERIOD,LOOK,SERVICE = 24,720,30,7,15,2
MIDS=tuple(sorted(workload.MAPS))
PREFIX='TRC-FSO-20261222'
STREAMS=('init','arrivals','marks','od','exec','communication','search')
def number(*parts):
    return int(sha('/'.join(map(str,(PREFIX,*parts))).encode())[:15],16)

def settings():
    old=list(archive('round3_inputs'))
    assert max(x['h'] for x in old)*4==H and min(x['h'] for x in old)//4==W
    rates={}
    for m,mid in enumerate(MIDS):
        num=den=0
        for r in old:
            if r['map_id']!=mid:continue
            h,n=r['h'],r['n']
            p=5 if r['rate']>.12 else 7
            b=round(n*p*r['rate'])
            assert n+b*((h-1)//p)==r['released']
            num+=b*sum(t%p==0 for t in range(h//4,h))
            den+=h-h//4
        rates[f'M{m}']=num/den
    return rates

@lru_cache(None)
def centre(mid):
    """Sampled shortest path traffic count on the entire major component. OD-independent."""
    mask=workload.map_mask(mid)
    adj,_=graph_arrays(mask.shape,mask.tobytes())
    r,k=np.where(adj[:,1:]>=0)
    graph=csr_matrix((np.ones(len(r)),(r,adj[r,k+1])),shape=(len(adj),)*2)
    cells=np.array([y*60+x for x,y in city.candidates(mid)[0]])
    sources=cells[::max(1,len(cells)//256)]
    dd,pred=shortest_path(graph,method='D',indices=sources,unweighted=True,return_predecessors=True)
    count=np.zeros(len(adj))
    for src,d,p in zip(sources,dd,pred):
        # One tie-broken shortest path per ordered pair. Aggregate by reverse discovery.
        z=np.ones(len(adj))
        for q in cells[d[cells].argsort()[::-1]]:
            if q!=src:
                z[p[q]]+=z[q]
                count[q]+=z[q]-1
    node=int(count.argmax())
    return (node%60,node//60),int(count[node]),len(sources)

def zone(pt,median):
    return int(pt[0]>median[0])+2*int(pt[1]>median[1])

def at(arr,u):
    return arr[min(len(arr)-1,int(u*len(arr)))]

def draw(cdf,u):
    return min(len(cdf)-1,int(np.searchsorted(cdf,u,side='right')))

def make(ns,suite,m,rep,levels,steps=H):
    """levels maps conditions to absolute rates. Includes identical external primitives across cells."""
    mid=MIDS[int(m[1:])]
    seeds={k:number(ns,suite,m,rep,k) for k in STREAMS}
    def generator(k):
        return np.random.default_rng(seeds[k])
    assert ns.split('-')[0] in ('DEV','CONF','STRESS')
    import random
    rng=random.Random(seeds['init'])
    cells=city.candidates(mid)[0]
    starts=rng.sample(cells,N)
    pool=rng.sample(cells,2*N)
    sites=tuple(p for p in pool if any(orders.chebyshev(p,q)>=6 for q in pool))
    assert len(sites)==2*N
    xy=np.asarray(sites)
    median=np.median(xy,axis=0)
    zones=np.array([zone(p,median) for p in sites])
    counts=np.bincount(zones,minlength=4)
    assert min(counts)>0
    means=np.array([xy[zones==z].mean(0) for z in range(4)])
    hot=rep%4
    far=int(np.sum((means-means[hot])**2,1).argmax())
    mask=workload.map_mask(mid)
    _,_,disk,grid,loc=district_fields(mask.shape,mask.tobytes(),sites)
    distance=grid[:,loc]
    entrances=[[(x+dx)+60*(y+dy) for dx,dy in ((0,0),(0,1),(0,-1),(1,0),(-1,0))
                if 0<=x+dx<60 and 0<=y+dy<60 and not mask[y+dy,x+dx]] for x,y in sites]
    walk=np.array([disk[:,a].min(1) for a in entrances])
    legal=np.abs(xy[:,None,:]-xy).max(2)>=6
    thresholds=np.quantile(distance[legal],[.25,.50,.75])
    layers=np.searchsorted(thresholds,distance)
    poolq=[np.flatnonzero(row) for row in legal]
    # Condition on the U distance draw. Balance admissible (origin, bin) pairs so
    # that the marginal pickup mass remains exactly the assigned hotspot law.
    by_layer=[[np.flatnonzero(legal[i]&(layers[i]==q)) for q in range(4)] for i in range(len(sites))]
    by_hot={}
    if suite=='E2':
        support=np.array([[len(x) for x in row] for row in by_layer],float)
        support/=support.sum(1)[:,None]
        target=support.mean(0)
        for z in (hot,far):
            prob=np.where(zones==z,.60/counts[z],.40/(len(sites)-counts[z]))
            joint=support.copy()
            for _ in range(1000):
                joint*=prob[:,None]/joint.sum(1)[:,None]
                joint*=target/joint.sum(0)
                if abs(joint.sum(1)-prob).max()<1e-12:break
            assert np.all(target>0) and abs(joint.sum(1)-prob).max()<1e-10
            by_hot[z]=(joint/target).cumsum(0)
    crossing=None
    if suite=='E3':
        c,score,n_src=centre(mid)
        tests=[(xy[:,a,None]-c[a])*(xy[None,:,a]-c[a])<0 for a in [0,1]]
        cross=max(tests,key=lambda x:np.sum(x&legal))
        axis=next(i for i,v in enumerate(tests) if v is cross)
        crossing=dict(point=c,axis=axis,score=score,n_src=n_src,radius=3)
        strata={(flag,q):np.argwhere((cross==flag)&legal&(layers==q)) for flag in [False,True] for q in range(4)}
        assert cross[legal].any() and not cross[legal].all()
    # Draw full arrays by time, vehicle and event. No draw depends on a policy.
    exe=generator('exec')
    rank=exe.integers(0,100,(steps,N+4))
    mode=rank[:,0,None]
    common=rank[:,1,None]
    sector=rank[:,2+np.arange(N)%2]
    flags=(np.where(mode<82,common,np.where(mode<94,sector,rank[:,4:]))>=np.resize([24,17,29],N)).astype(int)
    uni=generator('communication').random(steps)
    link=[t+1 if u>=0. else None for t,u in enumerate(uni)]
    search=generator('search').integers(1,2147483646,size=(steps,2))
    # Independent wave counts are nearest adjacent integers with E[b] = rate*period.
    # Per-wave random permutation gives uniform without-replacement subsets of the maximum.
    # Independent array keys separate waves even when the upper rate changes.
    times=np.arange(0,steps,PERIOD)
    u=generator('arrivals').random(len(times))
    sizes={k:np.floor(v*PERIOD+u).astype(int) for k,v in levels.items()}
    for b in sizes.values(): b[0]=N
    top=np.max(list(sizes.values()),axis=0)
    marks=[np.random.default_rng([seeds['marks'],int(t)]).random(int(b)) for t,b in zip(times,top)]
    draws=[np.random.default_rng([seeds['od'],int(t)]).random((int(b),5)) for t,b in zip(times,top)]
    digests={k:sha(enc(v)) for k,v in zip(STREAMS,[(starts,sites),u,marks,draws,rank,uni,search])}
    for key,rate in levels.items():
        requests=[]
        for t,z,b,mark in zip(times,draws,sizes[key],marks):
            for j in sorted(np.argsort(mark)[:b]):
                a,v,pr,tag,pair=z[j]
                i=at(range(len(sites)),a)
                l=at(poolq[i],v)
                layer=int(layers[i,l])
                if suite=='E2' and key!='U':
                    active=far if key=='D' and t>=steps//2 else hot
                    i=draw(by_hot[active][:,layer],tag)
                    l=at(by_layer[i][layer],pair)
                if suite=='E3' and key=='cross':
                    flag=tag<.60
                    q=min((q for q in range(4) if len(strata[flag,q])),key=lambda q:abs(q-layer))
                    i,l=at(strata[flag,q],pair)
                requests.append([f'{t}.{j}',int(t),int(i),int(l),1+int(3*pr),int(distance[i,l]),int(walk[i,l]),
                                 layer,int(layers[i,l]),int(cross[i,l]) if crossing else None])
        row=dict(ns=ns,suite=suite,map=m,mid=mid,rep=rep,rate=rate,condition=key if suite!='E4' else 'paired',
                 steps=steps,n=N,period=PERIOD,batch=max(1,round(rate*PERIOD)),seed=number(ns,suite,m,rep),
                 seeds=seeds,digests=digests,starts=starts,sites=sites,median=median,hot=hot,far=far,
                 flags=flags,link=link,search=search,requests=requests,thresholds=thresholds,crossing=crossing,
                 regime='front',delay=0,loss=0.,mask=sha(mask.tobytes()))
        yield key,json.loads(enc(row))

def build(r):
    mid=r['mid']
    d=orders.MissionDesign(n=r['n'],steps=r['steps'],rate=r['rate']/r['n'],regime=r['regime'],
               density='wide',map_id=mid,delay=r['delay'],loss=r['loss'],pattern='distributed')
    sites=tuple(map(tuple,r['sites']))
    dest=tuple(tuple(q for q in sites if orders.chebyshev(p,q)>=6) for p in sites)
    waves=orders.SpatialWaves(sites,dest,r['period'],r['batch'],orders.spatial_hubs(sites),d.pattern)
    net=Network(workload.map_mask(mid))
    assert sha(net.mask.tobytes())==r['mask']
    arrivals=[[] for _ in range(d.steps)]
    for _,t,i,j,p,*_ in r['requests']:
        assert sites[j] in dest[i]
        arrivals[t].append((sites[i],sites[j],p))
    return SimpleNamespace(d=d,net=net,case=d.case(r['seed']),starts=tuple(map(tuple,r['starts'])),
             map_id=mid,waves=waves,arrivals=arrivals,flags=r['flags'],link=r['link'],digest=sha(enc(r)))
