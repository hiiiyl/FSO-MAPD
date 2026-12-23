"""Spatial Flow-Avg Waiting on the common executor. No route information enters dispatch except edge times."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment
from flow import StreetGraph,WaitHistory,FlowAllocator,solve_flow
from opportunity import OpportunityAllocator

def quota_exact(cost,mask,required):
    """Unit capacity min-cost flow on the distance closure with an exact lower bound on long admissions."""
    n,m=cost.shape
    a,j=linear_sum_assignment(cost)
    if mask[j].sum()>=required:return a,j
    # Only L-q unselected long columns are legal. Restrict the other dummy rows to short jobs.
    assert m>n and mask.sum()>=required
    free=int(mask.sum())-required
    padded=np.zeros((m,m))
    padded[:n]=cost
    padded[n+free:,mask]=np.inf
    ai,ji=linear_sum_assignment(padded)
    assert np.array_equal(ai,np.arange(m)) and mask[ji[:n]].sum()>=required
    return ai[:n],ji[:n]

class FlowNative(FlowAllocator):
    """Unchanged engine/src/flow.py choices, audited against the equivalent distance closure."""
    def __init__(self,owner):
        super().__init__(owner.inputs.net)
        self.owner=owner
        self.sites=owner.inputs.waves.sites
        self.index={s:i for i,s in enumerate(self.sites)}
        self.arcs=(np.array(self.graph.tails),np.array(self.graph.heads))
    def allocate(self,buildings,positions,idle,pending):
        self.extra={}
        result=super().allocate(buildings,positions,idle,pending)
        if result:
            keys=sorted(pending)
            costs=distances(self,positions,idle,pending,keys)
            ref=costs[linear_sum_assignment(costs)].sum()
            val=sum(costs[idle.index(i),keys.index(j)] for i,j in result)
            assert abs(val-ref)<1.e-7,(val,ref)
            self.extra=dict(native_value=val,closure_value=ref,closure_error=abs(val-ref))
        return result

def distances(self,positions,idle,pending,keys):
    starts=[self.graph.index[positions[i]] for i in idle]
    size=len(self.graph.index)
    graph=csr_matrix((self.history.edge_costs(),self.arcs),shape=(size,size))
    dd=dijkstra(graph,indices=starts,directed=True)
    endpoints={p:dd[:,self.graph.disk(p)].min(1) for p in set(pending.values())}
    cost=np.stack([endpoints[pending[k]] for k in keys],1)
    assert np.isfinite(cost).all()
    return cost

class FlowQuota(OpportunityAllocator):
    """Minimize identical spatial flow cost subject to the shared cumulative quota."""
    hard=True
    def __init__(self,owner):
        super().__init__(owner)
        self.graph=StreetGraph(owner.inputs.net)
        self.history=WaitHistory(self.graph)
        self.arcs=(np.array(self.graph.tails),np.array(self.graph.heads))
    def allocate(self,buildings,positions,idle,pending):
        self.history.observe(positions)
        self.extra={}
        if not idle or not pending:return []
        keys=sorted(pending)
        eligible,required=self.quota(idle,pending)
        mask=np.array([k in eligible for k in keys])
        costs=distances(self,positions,idle,pending,keys)
        a,j=linear_sum_assignment(costs)
        # Resolve duplicate pickup locations in FIFO order for the unconstrained chain.
        fifo={}
        for u,k in enumerate(keys):fifo.setdefault(pending[k],[]).append(u)
        j=np.array([fifo[pending[keys[w]]].pop(0) for w in j])
        old=float(costs[a,j].sum())
        repair=mask[j].sum()<required
        original=j.copy()
        if self.hard:
            self.eligible,self.required=eligible,required
            if repair:a,j=quota_exact(costs,mask,required)
            assert mask[j].sum()>=required
        after=float(costs[a,j].sum())
        assert after>=old-1.e-8
        self.extra=dict(flow_repair=int(repair),flow_before=old,flow_after=after,flow_loss=after-old,flow_changed=len(set(original)-set(j)))
        self.assigned.update(self.length(keys[u]) for u in j)
        return [(idle[i],keys[k]) for i,k in zip(a,j)]
class FlowFree(FlowQuota):hard=False
