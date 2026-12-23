import dispatch as d
import numpy as np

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
