"""Per-worker cache for full-map weighted distances. Call install() after imports."""
from functools import lru_cache
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import service_cost


@lru_cache(maxsize=2)
def map_distance(shape, key):
    # These expressions and their order match src/service_cost.py exactly.
    adj, _ = service_cost.graph_arrays(shape, key)
    starts, actions = np.nonzero(adj[:, 1:] >= 0)
    ends = adj[starts, actions + 1]
    degree = (adj[:, 1:] >= 0).sum(axis=1)
    delay = 1+1.5*(1/np.sqrt(degree[starts])+1/np.sqrt(degree[ends])-2/np.sqrt(8))
    distance = shortest_path(csr_matrix((delay, (starts, ends)), shape=(len(adj), len(adj))),
                             method="D", directed=False)
    distance.flags.writeable = False
    return distance


@lru_cache(maxsize=4)
def _disks(shape, key, sites):
    adj, _ = service_cost.graph_arrays(shape, key)
    width = shape[1]
    service = []
    for x, y in sites:
        cells = [(a, b) for a, b in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
                 if 0 <= a < width and 0 <= b < shape[0] and adj[b*width+a, 0] >= 0]
        ids = [b*width+a for a, b in cells]
        service.append(ids + [ids[0]]*(5-len(ids)))
    access = np.array(service)
    to_disk = map_distance(shape, key)[:, access].min(axis=2).T
    # Do not keep the full matrix alive here after map cache eviction.
    return access, to_disk


def service_fields(shape, key, sites):
    distance = map_distance(shape, key)
    access, to_disk = _disks(shape, key, sites)
    return distance, access, to_disk


def install():
    """Patch existing direct imports and the canonical source for later imports."""
    original = service_cost.service_fields
    if original is service_fields:
        return
    for module in tuple(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is not None and namespace.get("service_fields") is original:
            namespace["service_fields"] = service_fields
    original.cache_clear()
