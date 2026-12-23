"""DEV v5. Rolling exposure of waiting work to avoidable flight, including returning slots."""
from .common import *
from . import switch as sw
from .temporal import protect,positive_slack,return_state
from .capacity import seats
from scipy.optimize import linear_sum_assignment

class Exposure(sw.Off):
    rent=0.
    guard=True
    urgent=.12
    cap=60
    protection='ordered'
    predictor='fixed'
    levy='dynamic'
    downstream=1.
    scale=1.
    forecast=True
    global_quota=True
    def finish(self,c,a,j):
        urgent,need=protect(self,c,len(j))
        if not self.guard:need=0
        eta=c['eta']
        h=min(90,c['h'])
        priority=self.urgent*positive_slack(h+1.-eta,np.sqrt(1.+.45*eta))*urgent
        if c['full']:
            base=c['service']-priority
            x,y=linear_sum_assignment(base)
        else:
            m=len(c['p'])
            n=len(a)
            fleet=len(c['pos'])
            maxwait=min(self.cap,c['h']-1)
            long=c['mask']
            # Fluid workload exposure. A unit of nonproductive effort delays each
            # outstanding follow-on request by 1/fleet in a saturated fluid queue.
            load=(m-n)/fleet
            cycle=fleet*c['tape'].waves.period/c['tape'].waves.batch
            if self.levy=='dynamic':kappa=min(load,c['h']/cycle)
            if self.levy=='saturating':kappa=np.log1p(min(load,c['h']/cycle))
            if self.levy=='constant':kappa=1.
            if self.levy=='off':kappa=0.
            kappa*=self.scale
            empty=np.maximum(0.,eta-c['ride']/c['speeds'][:,None])
            # Duration, queue area, and useful loaded work have a common step unit.
            base=c['duration']+kappa*empty-priority
            if 'prob' in c:base+=self.end*min(30.,c['threshold'])*(1.-c['prob'])
            end,tau,v=return_state(self,c)
            u=np.argsort(tau,kind='stable')
            near=u[tau[u]<=maxwait][:m-n] if self.forecast else u[:0]
            b=len(near)
            access=c['walk'][end[near,None],c['p']]+.85
            speed=v[near,None]
            lag=tau[near,None]
            future=((1.32+kappa)*access+c['ride'])/speed
            subsidy=0.
            if self.predictor=='fixed':
                subsidy=min(float(c['threshold']),c['price'])*long
                base-=subsidy
                future-=subsidy
            elif self.predictor=='wave':
                subsidy=((1.-self.mix)*c['credit']*long+self.mix*c['correction'])*np.clip(c['eff']/(c['typical']*self.ttl),.15,1.)
                base-=subsidy
                future-=c['bonus']
            if self.protection=='ordered':
                future*=(self.cap+1-lag)/(self.cap+1)
            elif self.protection=='cumulative':
                future*=np.exp(-lag/cycle)
            future*=self.downstream
            due=int(np.floor((sum(self.assigned.values())+n+b)*c['share']+.5))-sum(v for q,v in self.assigned.items() if q>=c['threshold'])
            total=max(self.required,due) if self.global_quota else self.required
            x,y,target,want,trials=seats(np.vstack((base,future)),n,long,self.required,urgent,need,total)
            self.extra.update(shadow=kappa,near=b,forecast=want,planned=int(long[y].sum()),target3=target,need3=need,
                high=int(urgent[y[:n]].sum()),trials=trials,delay=float(empty[x[:n],y[:n]].sum()))
            x,y=x[:n],y[:n]
        if len(x)>1:y=sw.exchange(x,y,base,c['paths'],c['codes'],c['w'])
        return x,y

class WaveRisk(Exposure):predictor='wave'
class WaveLog(WaveRisk):levy='saturating'
class QueueLog(Exposure):levy='saturating'
class Constant(Exposure):levy='constant'
class NoDelayCost(Exposure):levy='off'
class NoFuture(Exposure):forecast=False
class NoGlobal(Exposure):global_quota=False
class Equity(Exposure):urgent=.22
class NoEquity(Exposure):guard=False;urgent=0.
class Uniform(Exposure):protection='flat'
class ShortWeight(Exposure):downstream=1.6
class Exposure90(Exposure):cap=90
class Unpaid(Exposure):predictor='none'
