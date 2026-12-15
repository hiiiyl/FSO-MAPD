"""Public idle-vehicle matching for complete pickup-to-drop service."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from district import ServiceDemand
from dispatch_rollout import graph_arrays


@lru_cache(maxsize=4)
def service_fields(shape,key,sites):
    """A static travel-time proxy penalizes narrow approaches; both service disks are physical."""
    adj,_=graph_arrays(shape,key)
    width=shape[1]
    starts,actions=np.nonzero(adj[:,1:]>=0)
    ends=adj[starts,actions+1]
    degree=(adj[:,1:]>=0).sum(axis=1)
    delay=1+1.5*(1/np.sqrt(degree[starts])+1/np.sqrt(degree[ends])-2/np.sqrt(8))
    distance=shortest_path(csr_matrix((delay,(starts,ends)),shape=(len(adj),len(adj))),
                           method="D",directed=False)
    service=[]
    for x,y in sites:
        cells=[(a,b) for a,b in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
               if 0<=a<width and 0<=b<shape[0] and adj[b*width+a,0]>=0]
        ids=[b*width+a for a,b in cells]
        service.append(ids+[ids[0]]*(5-len(ids)))
    access=np.array(service)
    to_disk=distance[:,access].min(axis=2).T
    return distance,access,to_disk


def select_orders(cost, pickup, drop, overlap):
    """Compare the minimum-time matching with a congestion-adjusted rematch."""
    agents,jobs=linear_sum_assignment(cost)
    if len(agents)<2 or len(jobs)==cost.shape[1]:
        return agents,jobs
    def contention(selected):
        p,q=pickup[selected],drop[selected]
        return overlap[p[:,None],p]+overlap[q[:,None],q]
    def objective(a,j):
        return cost[a,j].sum()+np.triu(contention(j),1).sum()
    first=objective(agents,jobs)
    penalty=(overlap[pickup[:,None],pickup[jobs]]+overlap[drop[:,None],drop[jobs]]).sum(axis=1)
    penalty[jobs]-=2*np.diag(overlap)[pickup[jobs]]
    candidates,orders=linear_sum_assignment(cost+penalty)
    if objective(candidates,orders)<first:
        return candidates,orders
    return agents,jobs


class CompletionAllocator:
    def __init__(self, owner):
        self.owner=owner
        self.clock=0
        self.sites=owner.inputs.waves.sites
        self.index={p:i for i,p in enumerate(self.sites)}
        xy=np.asarray(self.sites)
        separation=np.abs(xy[:,None]-xy).sum(axis=2)
        self.overlap=np.maximum(0,3-separation)*.85

    def match(self,cost,p,d,keys):
        return select_orders(cost,p,d,self.overlap)

    def allocate(self, buildings, positions, idle, pending):
        if not idle or not pending:
            return []
        net=self.owner.inputs.net
        width=net.mask.shape[1]
        distance,access,to_disk=service_fields(net.mask.shape,net.key,self.sites)
        keys=sorted(pending)
        orders=[self.owner.descriptions[k] for k in keys]
        p=np.array([self.index[o.point] for o in orders])
        d=np.array([self.index[o.drop] for o in orders])
        vehicle=np.array([positions[i][1]*width+positions[i][0] for i in idle])
        entries=access[p]
        approach=distance[vehicle[:,None,None],entries]
        loaded=to_disk[d[:,None],entries]
        work=(np.maximum(1.,approach)+loaded).min(axis=2)
        priority=np.array([o.priority for o in orders])
        age=np.array([self.clock-o.release for o in orders])
        speed=np.array([1-self.owner.inputs.case.truth.threshold(i)/100 for i in idle])
        cost=work/speed[:,None]/(1+.1*(priority-1))-.035*np.minimum(age,90)
        active=[self.owner.descriptions[k] for k in self.owner.assignments.values()]
        if active:
            targets=np.array([self.index[o.point] for o in active])
            cost+=self.overlap[p[:,None],targets].sum(axis=1)+.5*self.overlap[d[:,None],targets].sum(axis=1)
        a,j=self.match(cost,p,d,keys)
        return [(idle[i],keys[k]) for i,k in zip(a,j)]


class DeliveryDemand(ServiceDemand):
    """The same orders, sticky assignments, stage transitions and sensing as the common executor."""
    def __init__(self,tape):
        super().__init__(tape)
        self.allocator=CompletionAllocator(self)

    def dispatch(self,positions,tick):
        self.allocator.clock=tick
        return super().dispatch(positions,tick)
