"""A static rule using only the public map. The two planners share the same dispatcher."""
from dispatch_rollout import graph_arrays
from functools import lru_cache
from option_fast import option_improve
from affect import fast_improve

@lru_cache(128)
def connectivity(shape,key):
    adj,_=graph_arrays(shape,key)
    return float((adj[adj[:,0]>=0,1:]>=0).sum(axis=1).mean())

def select(network):
    if connectivity(network.mask.shape,network.key)>=6:
        return 'rnom',fast_improve
    return 'rni',option_improve
