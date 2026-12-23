"""Versioned interventions without modifying the archived engine or evaluation modules."""
from mechanism_review import execute, cohort, capacity, riskprice, workload_value, verify, temporal, switch
from mechanism_review.common import *
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from scipy.optimize import linear_sum_assignment
from opportunity import OpportunityAllocator
import inspect, textwrap

def half(t,L,N):
    return (2*int(t)*int(L)+int(N))//(2*int(N))

def count(obj,t,q):
    L=sum(v for l,v in obj.released.items() if l>=q)
    return half(t,L,sum(obj.released.values()))

# Only the rounding expressions differ. Source anchored at 1a0d652 and checked at startup.
CHANGES=[
 (OpportunityAllocator,'quota','floor((active+slots)*share+.5)','q1count(self,active+slots,threshold)'),
 (capacity.Seats,'finish',"floor((sum(self.assigned.values())+n+b)*c['share']+.5)","q1count(self,sum(self.assigned.values())+n+b,c['threshold'])"),
 (workload_value.Exposure,'finish',"int(np.floor((sum(self.assigned.values())+n+b)*c['share']+.5))","q1count(self,sum(self.assigned.values())+n+b,c['threshold'])"),
 (cohort.Cohort,'match','floor((pop-m+n+b)*share+.5)','q1count(self,pop-m+n+b,threshold)'),
 (riskprice.Forecast,'match','floor((pop-m+n+b)*share+.5)','q1count(self,pop-m+n+b,threshold)'),
 (riskprice,'insurance','floor((sum(self.assigned.values())+len(all_cost))*share+.5)','(floor((sum(self.assigned.values())+len(all_cost))*share+.5) if wave else q1count(self,sum(self.assigned.values())+len(all_cost),q))'),
 (execute,'verify','floor((sum(taken.values())+slots)*(upper(released)/cursor)+.5)','q1half(sum(taken.values())+slots,upper(released),cursor)')]
@lru_cache(None)
def versions():
    out=[]
    for obj,key,old,new in CHANGES:
        original=getattr(obj,key)
        src=textwrap.dedent(inspect.getsource(original))
        assert src.count(old)==1
        ns=original.__globals__
        ns.update(q1count=count,q1half=half)
        compiled={}
        # A temporary class keeps the zero-argument super() cell. Rebind to the actual owner.
        s=src.replace(old,new)
        if 'super()' in s:
            name='q1class'+obj.__name__
            ns[name]=obj
            s=s.replace('super()',f'super({name},self)')
        exec(compile(s,'Q1/'+key,'exec'),ns,compiled)
        out.append((obj,key,original,compiled[original.__name__]))
    return out

@contextmanager
def arithmetic(exact):
    with ExitStack() as st:
        for obj,key,old,new in versions():
            st.enter_context(patch.object(obj,key,new if exact else old))
        yield

class PickupJoint(capacity.SlotWide):
    """Same rows, joint quotas, postassignment exchange and compulsory batch as SlotWide."""
    def finish(self,c,a,j):
        if c['full']:
            return super().finish(c,a,j)
        n=len(a)
        urgent,need=temporal.protect(self,c,len(j))
        mask=c['mask']
        end,tau,speed=temporal.return_state(self,c)
        p=np.argsort(tau,kind='stable')
        pick=p[tau[p]<=min(self.clock_cap,c['h']-1)][:len(mask)-n]
        b=len(pick)
        now=np.maximum(1.,c['dist'][c['p'][:,None],c['starts']].T)/c['speeds'][:,None]
        later=tau[pick,None]+np.maximum(1.,c['walk'][end[pick,None],c['p']])/speed[pick,None]
        nseen=sum(self.assigned.values())
        q=c['threshold']
        raw=count(self,nseen+n+b,q) if self.exact else int(np.floor((nseen+n+b)*c['share']+.5))
        due=raw-sum(v for l,v in self.assigned.items() if l>=q)
        x,y,u,k,tests=capacity.seats(np.vstack([now,later]),n,mask,self.required,urgent,need,max(self.required,due))
        self.extra.update(near=b,planned_quota=k,planned_long=int(mask[y].sum()),future_long=int(mask[y[n:]].sum()),
             forecast_need=due,need3=need,attainable=u,high=int(urgent[y[:n]].sum()),trials=tests,
             future_rows=[int(c['active'][i][0]) for i in pick],future_jobs=[int(c['keys'][i]) for i in y[n:]],
             delay_sum=float(tau[pick].sum()),pickup_cost=float(now[x[:n],y[:n]].sum()+later[x[n:]-n,y[n:]].sum()))
        x,y=x[:n],y[:n]
        if n>1:y=switch.exchange(x,y,now,c['paths'],c['codes'],c['w'])
        return x,y

@contextmanager
def model(proto,tape,exact):
    with ExitStack() as st:
        if proto.get('custom'):st.enter_context(execute.module(proto['custom']).context(tape))
        st.enter_context(arithmetic(exact))
        st.enter_context(patch.object(PickupJoint,'exact',exact,create=True))
        st.enter_context(patch.object(execute.sw,'PickupJoint',PickupJoint,create=True))
        yield
