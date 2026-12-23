"""Held-out map and demand tests. Inputs may be inspected only after the final policy is frozen."""
from .common import *
from trc import scenarios as sc
from trc.design import levels
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from . import handoff
from types import SimpleNamespace
from functools import lru_cache
from dispatch_rollout import graph_arrays
import workload,city,orders
MID=(25104,25105,25106)
MNEW=['M4','M5','M6']
original=workload.map_mask
@lru_cache(None)
def layout(mid):
    if mid not in MID:return original(mid)
    x,y=np.meshgrid(np.arange(60),np.arange(60))
    # Street blocks with through aisles, two river-bank openings, and a ring with radial gates.
    if mid==MID[0]:
        mask=(x%10>=3)&(x%10<=7)&(y%12>=4)&(y%12<=9)
    if mid==MID[1]:
        mask=((x>=27)&(x<=32)&~((y==14)|((y>=43)&(y<=45))))
        mask|=((x%12>=4)&(x%12<=7)&(y%10>=3)&(y%10<=6)&(np.abs(x-29.5)>7))
    if mid==MID[2]:
        ring=np.maximum(abs(x-30),abs(y-30))
        mask=((ring>=13)&(ring<=17)&(abs(x-30)>1)&(abs(y-30)>1))
        mask|=((ring>=23)&(ring<=25)&(abs(x-y)>2)&(abs(x+y-60)>2))
        mask|=(ring<=4)
    mask=mask.astype(bool)
    mask.flags.writeable=False
    return mask

@contextmanager
def environment_maps():
    with patch.object(sc,'MIDS',sc.MIDS+MID),patch.object(workload,'map_mask',layout),patch.object(city,'map_mask',layout):
        yield

def long_case(self,seed):
    # Case limits archived tapes to 1000 steps. Here truth is the same stationary per-vehicle law.
    # All 2160 decisions use d.steps, explicit waves and flags. No inherited tape generator is used.
    from traffic import Case
    reference=Case(seed,self.n,steps=720,density=self.density,regime=self.regime,
                   delay=self.delay,loss=self.loss,budget=self.budget)
    assert self.regime=='front' and not self.delay and self.loss==0.
    return SimpleNamespace(seed=seed,n=self.n,steps=self.steps,truth=reference.truth)

@contextmanager
def context(r):
    with ExitStack() as stack:
        stack.enter_context(environment_maps())
        if r['steps']>1000:stack.enter_context(patch.object(orders.MissionDesign,'case',long_case))
        stack.enter_context(handoff.context(r))
        yield

def modify(r,key):
    import copy
    r=copy.deepcopy(r)
    r['condition']=key
    sites=np.array(r['sites'])
    seed=r['seeds']['init']
    if key in ('small','large'):
        n=16 if key=='small' else 32
        cells=city.candidates(r['mid'])[0]
        starts=r['starts']
        if n==32:
            occupied=set(map(tuple,starts))
            extra=[p for p in cells if p not in occupied]
            k=np.random.default_rng([seed,313]).choice(len(extra),8,replace=False)
            starts+= [list(extra[i]) for i in k]
        r['n']=n
        r['starts']=starts[:n]
        # Recover the original common and sector uniforms exactly. Append independent idiosyncratic draws.
        u=np.random.default_rng(r['seeds']['exec']).integers(0,100,(r['steps'],28))
        v=np.random.default_rng([r['seeds']['exec'],351]).integers(0,100,(r['steps'],8))
        rank=np.column_stack([u,v])
        mode=rank[:,0,None]
        x=np.where(mode<82,rank[:,1,None],np.where(mode<94,rank[:,2+np.arange(32)%2],rank[:,4:]))
        flags=(x>=np.resize([24,17,29],32)).astype(int)
        assert np.array_equal(r['flags'],flags[:,:24])
        r['flags']=flags[:,:n].tolist()
    if key=='burst':
        # Aggregate three consecutive seven-step waves at the last event in their group.
        end=((r['steps']-1)//7)*7
        for row in r['requests']:
            if row[1]:row[1]=min(end,((row[1]//7+2)//3)*21)
    if key in ('tidal','hub'):
        net=layout(r['mid'])
        _,_,disk,grid,cells=sc.district_fields(net.shape,net.tobytes(),tuple(map(tuple,sites.tolist())))
        from service_cost import service_fields
        _,entry,_=service_fields(net.shape,net.tobytes(),tuple(map(tuple,sites.tolist())))
        walk=disk[:,entry].min(2).T
        legal=np.abs(sites[:,None]-sites).max(2)>=6
        order=np.argsort(sites[:,0],kind='stable')
        central=np.argsort(np.linalg.norm(sites-np.median(sites,0),axis=1))[:4]
        uni=np.random.default_rng([r['seeds']['od'],915]).random((len(r['requests']),3))
        for row,(u,v,w) in zip(r['requests'],uni):
            if row[1]==0 or u>=.8:continue
            if key=='tidal':
                left,right=order[:16],order[-16:]
                if (row[1]//84)%2:left,right=right,left
            else:left,right=central,np.arange(len(sites))
            i=sc.at(left,v)
            valid=right[legal[i,right]]
            if not len(valid):valid=np.flatnonzero(legal[i])
            j=sc.at(valid,w)
            length=int(grid[i,cells[j]])
            row[2],row[3],row[5],row[6],row[8]=int(i),int(j),length,int(walk[i,j]),int(np.searchsorted(r['thresholds'],length))
    r['derived']={k:sha(enc(r[k])) for k in ['requests','starts','flags']}
    return r

def tapes(p):
    for rep in range(p['reps']):
        for m in p['maps']:
            with environment_maps():
                base=dict(sc.make(p['ns'],'E1',m,rep,levels('E1',STAR),steps=p['H']))
                for name in p['levels']:
                    r=modify(base[name if name in LOADS+['0.60','0.80','1.40'] else '1.00'],name)
                    yield r,p['arms']

def describe():
    cells=[]
    with environment_maps():
        for m,mid in zip(MAPS+MNEW,sc.MIDS):
            mask=layout(mid)
            adj,_=graph_arrays(mask.shape,mask.tobytes())
            deg=(adj[:,1:]>=0).sum(1)
            free=np.flatnonzero(~mask.ravel())
            lanes=handoff.lanes.lanes(mask.shape,mask.tobytes())
            cells.append(dict(map=m,mid=mid,sha=sha(mask.tobytes()),free=len(free),largest=len(city.candidates(mid)[0]),
                       mean_degree=mean(deg[free]),narrow=int((deg[free]<=2).sum()),tracks=len(lanes),
                       max_track=max([len(v)-2 for v in lanes]+[0])))
            put(OUT/'Maps'/(m+'.json'),dict(mask=mask.astype(int),lanes=lanes))
    table(OUT/'Maps'/'networks.csv',cells)
if __name__=='__main__':describe()
