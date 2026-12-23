"""Same safe first-action proposals. Add the observed cost at the actual point of delivery."""
from .common import *
from . import lanes
from trc import engine
from contextlib import contextmanager
from unittest.mock import patch
from service_cost import service_fields
from recourse import district_fields

def value(dom,pos,adj,dist,view,network,goal):
    if not view.pending:return dom
    loaded=np.flatnonzero((goal>=0)&(dist[goal,pos]<=1))
    if not len(loaded):return dom
    sites=view.waves.sites
    index={s:i for i,s in enumerate(sites)}
    p=np.array([index[s.point] for s in view.pending])
    d=np.array([index[s.drop] for s in view.pending])
    pr=np.array([s.priority for s in view.pending])
    _,entry,_=service_fields(network.mask.shape,network.key,sites)
    ride=dist[d[:,None],entry[p]].min(1)
    # A public one-order continuation. The physical entrance is selected by the motion search.
    task=ride-(pr-2)*.56
    dom=dom.copy()
    for i in loaded:
        cells=adj[pos[i]]
        ok=np.flatnonzero((cells>=0)&(dist[goal[i],cells]==0))
        if len(ok)<2:continue
        access=np.maximum(1.,dist[p[:,None],cells[ok]])
        best=(1.32*access+task[:,None]).min(0)
        dom[i,ok]+=.43*(best.max()-best)/1.32
    return dom

@contextmanager
def context(r):
    prior=engine.run
    def run(x,name,motion,*args,**kw):
        if motion not in ('Hand','Dock'):
            with patch.object(engine,'run',prior),lanes.context(x):return engine.run(x,name,motion,*args,**kw)
        improve=engine.option_improve
        original=engine.trial.plan
        normal=engine.CHOOSE
        snapshot={}
        def plan(net,pos,view,*a,**k):
            snapshot.update(net=net,view=view)
            return original(net,pos,view,*a,**k)
        def choose(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick):
            snapshot['g']=np.where(pickup<0,target,-1)
            return normal(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick)
        def adjust(act,pos,adj,codes,width,dist,flags,prob,immediate,*extra):
            changed=value(immediate,pos,adj,dist,snapshot['view'],snapshot['net'],snapshot['g'])
            return improve(act,pos,adj,codes,width,dist,flags,prob,changed,*extra)
        with patch.object(engine,'option_improve',adjust),patch.object(engine,'CHOOSE',choose),patch.object(engine.trial,'plan',plan):
            if motion=='Hand':return prior(x,name,'I',*args,**kw)
            with patch.object(engine,'run',prior),lanes.context(x):
                return engine.run(x,name,'Gate',*args,**kw)
    with patch.object(engine,'run',run):yield
