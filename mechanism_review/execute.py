"""Panel-independent executor, channels are written only after a choice is sealed."""
from .common import *
from . import switch as sw,flowpolicy as flow
from .verify import verify
from trc import engine,metrics
from contextlib import nullcontext
from unittest.mock import patch
from importlib import import_module

def module(s):return import_module('.'+s,__package__)
def policy(name,plugins=()):
    for m in [sw,flow]+[module(s) for s in plugins]:
        if hasattr(m,name):return getattr(m,name)
    return engine.batch.alloc(name)

def instrument(cls,state,spatial):
    parent=original(cls,state,False)
    class Logged(parent):
        def allocate(self,*args):
            self.extra={}
            result=super().allocate(*args)
            if result and hasattr(self,'eligible'):self.extra['quota']=int(self.required)
            state['decision'].update(self.extra)
            return result
        def finish(self,c,a,j):
            if not c['full']:
                self.extra.update(P=float(c['P'][a,j].sum()),G=float(c['G'][a,j].sum()),
                              bonus=float(c['bonus'][j].sum()),termP=int(self.keep_price),termG=int(self.keep_gain))
                if 'correction' in c:
                    raw=((1.-self.mix)*c['credit']*c['mask']+self.mix*c['correction'])*np.clip(c['eff']/(c['typical']*self.ttl),.15,1.)
                    self.extra['voluntary']=float(raw[j].sum())
            return super().finish(c,a,j)
    return Logged
original=engine.instrument

def simulate(r,arm,plugins=(),observe=True):
    name,motion=arm.split('@')
    cls=policy(name,plugins)
    with patch.object(engine.batch,'alloc',lambda _:cls),patch.object(engine,'instrument',instrument if observe else original):
        return engine.run(r,name,motion,r['condition']=='limited',observe=False)

def score(r,z,arm):
    summ=metrics.summary(z,r)
    summ.update(verify(r,z,summ,arm.split('@')[0] not in ('FlowNative','FlowFree')))
    h=r['steps']
    for label in (1,2,3):
        orders=[o for o in z['orders'] if o['priority']==label]
        track=[o for o in orders if o['release']+30<=h]
        delays=np.array([(o['delivered'] or h+1)-o['release'] for o in track])
        tst=[o for o in orders if o['release']+90<=h]
        lag90=[min(90,(o['delivered'] or h+1)-o['release']) for o in tst]
        assign=[min(30,(h if o['assigned'] is None else o['assigned'])-o['release']) for o in track]
        delivered=sum(o['delivered'] is not None for o in orders)
        perf=dict(n=len(orders),observed=len(delays),done=delivered,rate=prop(delivered,len(orders)),
            w=mean(delays<=30),cap=mean(np.minimum(30,delays)),cap90=mean(lag90),assign30=mean(assign),
            exposure=sum((o['delivered'] or h+1)-o['release']-1 for o in orders)/h)
        summ.update({'p%d_'%label+k:v for k,v in perf.items()})
    summ['weighted_B']=sum(k*summ['p%d_exposure'%k] for k in [1,2,3])
    assert abs(summ['all_B']-sum(summ['p%d_exposure'%k] for k in [1,2,3]))<1.e-8
    dm=[s['decision'] for s in z['steps'] if s['assigned']]
    summ.update(total_dispatch=len(dm),assigned_orders=sum(len(s['assigned']) for s in z['steps']))
    for k in ['flow_repair','flow_before','flow_loss','flow_changed','bonus','voluntary','P','G','end','renewal','startup','launch','conditional','full']:
        summ['sum_'+k]=sum(x.get(k,0) for x in dm)
    summ['native_error']=max((x.get('closure_error',0.) for x in dm),default=0.)
    for k in ('dispatch_ms','move_ms'):
        for pct in (50,95,99):summ['p%d_'%pct+k]=np.percentile([x['decision'][k] for x in z['steps']],pct)
    return summ
