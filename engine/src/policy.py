"""Stagnation-aware policy. Use one mission per worker."""
import sys
from pathlib import Path
import simulator as s
import dispatch as d
import reference_policy as pl
import planner
import numpy as np
from unittest.mock import patch

class ServiceAllocator(d.JointAllocator):
    def service_cost(self,c,p,g):
        old=super().service_cost(c,p,g)
        net=self.owner.inputs.net
        distance,access,dist=d.service_fields(net.mask.shape,net.key,self.sites)
        xy=self.positions[self.available]
        ids=xy[:,1]*net.mask.shape[1]+xy[:,0]
        entry=access[p]
        leg=dist[g[:,None],entry]
        travel=(np.maximum(1.,distance[ids[:,None,None],entry])+leg).min(axis=2)
        speed=np.array([1-self.owner.inputs.case.truth.threshold(i)/100 for i in self.available])
        return old+.5*travel/speed[:,None]

def evaluate(tape,seed,arm):
    assert arm in ('base','memory','opt')
    stats=[]
    def plan(*a,**kw):
        kw['depth']=2
        return planner.plan(*a,**kw,mu=.16,search=arm=='opt',stats=stats)
    if arm=='base':
        row=s.simulate(tape,seed,'fleet')
        checks,_=s.audit_row(row,tape)
    else:
        with patch.object(d,'JointAllocator',ServiceAllocator),patch.object(pl,'plan',plan):
            row=s.simulate(tape,seed,'fleet')
            checks,_=s.audit_row(row,tape)
    row.update(policy=arm,checks=checks,search_stats=stats)
    return row
