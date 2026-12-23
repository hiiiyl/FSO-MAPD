"""Directional admission on single-track links, with the original four-outcome safety check."""
from .common import *
from trc import engine
from contextlib import contextmanager
from unittest.mock import patch
from dispatch_rollout import graph_arrays
import workload

@lru_cache(None)
def lanes(shape,key):
    adj,_=graph_arrays(shape,key)
    cells=set(np.flatnonzero((adj[:,1:]>=0).sum(1)==2).tolist())
    out=[]
    while cells:
        u=min(cells);cells.remove(u)
        path=[u]
        for _ in range(2):
            while True:
                nxt=[int(v) for v in adj[path[-1],1:] if v in cells]
                if not nxt:break
                path.append(nxt[0]);cells.remove(nxt[0])
            path.reverse()
        if len(path)<2:continue
        ends=[[int(u) for u in adj[x,1:] if u>=0 and u not in path] for x in (path[0],path[-1])]
        if min(map(len,ends))==1 and ends[0]!=ends[1]:
            out.append(tuple([ends[0][0]]+path+[ends[1][0]]))
    return tuple(out)

class Control:
    def __init__(self,links):
        self.links=links
        self.state={}
        self.last={}
        self.counts=[]
    def prepare(self,pos,adj,dist,goals,age,t):
        where={int(x):i for i,x in enumerate(pos)}
        blocked=set()
        impulse=np.zeros((len(pos),9))
        active=denied=0
        status=[]
        for k,path in enumerate(self.links):
            occupied=[(u,where[x]) for u,x in enumerate(path[1:-1],1) if x in where]
            if not occupied and path[0] not in where and path[-1] not in where:
                self.state.pop(k,None)
                continue
            ends=[(path[0],path[1],1),(path[-1],path[-2],-1)]
            requests=[]
            for site,near,d in ends:
                if site not in where:continue
                u=where[site];g=goals[u]
                if g>=0 and dist[g,near]<dist[g,site]:requests.append((int(age[u]),-u,d))
            if occupied and k in self.state:
                d,start=self.state[k]
            elif occupied:
                # Initialization may put several carriers inside. Resolve once using exit distances.
                net=sum(int(dist[goals[i],path[0]])-int(dist[goals[i],path[-1]]) for _,i in occupied if goals[i]>=0)
                d=1 if net>=0 else -1
                start=t
            else:
                self.state.pop(k,None)
                if not requests:
                    for site,near,d in ends:
                        if site in where:blocked.add((where[site],near))
                    continue
                d=max(requests)[2];start=t
            self.state[k]=d,start
            active+=1
            opposing=any(r[2]!=d for r in requests)
            flush=bool(occupied and t-start>=2*len(path) and opposing)
            denied+=opposing
            for site,near,sign in ends:
                if site in where and (sign!=d or flush):blocked.add((where[site],near))
            exit_cell=path[-1] if d>0 else path[0]
            if occupied:
                for u,i in occupied:
                    # Queue members may advance one cell or hold. The last member may vacate the lane.
                    blocked.add((i,path[u-d]))
                    impulse[i,adj[pos[i]]==path[u+d]]+=6.
                # Clear the exit before the head arrives. A resident can always hold safely.
                for i in np.flatnonzero(np.any(adj[pos]==exit_cell,axis=1)):
                    if pos[i]==path[-2 if d>0 else 1]:continue
                    impulse[i,adj[pos[i]]==exit_cell]-=5.
            status.append((k,d,len(occupied),int(flush)))
        for i,q in blocked:impulse[i,adj[pos[i]]==q]-=1000.
        self.banned=blocked
        self.impulse=impulse
        self.counts=[active,denied,sum(x[-1] for x in status),sum(x[2] for x in status)]

@contextmanager
def context(r):
    prior_run=engine.run
    def run(x,name,motion,*a,**kw):
        if motion not in ('Gate','GateJ'):return prior_run(x,name,motion,*a,**kw)
        mask=workload.map_mask(x['mid'])
        policy=Control(lanes(mask.shape,mask.tobytes()))
        chosen='I' if motion=='Gate' else 'J'
        routine='option_improve' if motion=='Gate' else 'fast_improve'
        original=getattr(engine,routine)
        normal=engine.CHOOSE
        def adjust(act,pos,adj,codes,width,dist,flags,prob,immediate,*extra):
            return original(act,pos,adj,codes,width,dist,flags,prob,immediate+policy.impulse,*extra)
        def choose(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick):
            policy.prepare(pos,adj,dist,goals,age,tick)
            cmd,meta=normal(arm,scores,before,pos,adj,codes,width,dist,goals,age,flags,prob,remaining,pickup,speeds,credit,target,visits,route,tick)
            filtered=tuple(np.int32(0 if (i,int(adj[pos[i],m])) in policy.banned else m) for i,m in enumerate(cmd))
            if filtered not in scores:scores[filtered]=credit(filtered,0).sum()
            return filtered,meta+policy.counts+[sum(a!=b for a,b in zip(cmd,filtered))]
        with patch.object(engine,routine,adjust),patch.object(engine,'CHOOSE',choose):
            return prior_run(x,name,chosen,*a,**kw)
    with patch.object(engine,'run',run):yield
