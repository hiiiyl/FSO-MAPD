"""A closed-loop service forecast with completion-aware rematching and exit-delay credit."""
import numpy as np
from numba import njit
from reservation import recourse, SCALE
from dispatch_rollout import match


@njit(cache=True)
def rematch(jobs,state,goals,drops,release,priority,pos,clock,dist,cells):
    idle = np.where(jobs < 0)[0]
    pending = np.where((state == 1) & (release <= clock))[0]
    if not len(idle) or not len(pending):
        return
    cost = np.empty((len(idle),len(pending)))
    congestion = np.zeros(len(cells))
    for j in jobs:
        if j >= 0:
            congestion[goals[j]] += 1.
    for a,i in enumerate(idle):
        for b,j in enumerate(pending):
            g = goals[j]
            loaded = max(1.,dist[drops[j],cells[g]]-.5) if drops[j]>=0 else 0.
            effort = max(1.,dist[g,pos[i]])+loaded
            cost[a,b] = effort/(1+.1*(priority[j]-1))-.035*min(90,clock-release[j])+1.2*congestion[g]
    mapping = match(cost,len(idle),len(pending))
    for a,b in enumerate(mapping):
        if b >= 0:
            j = pending[b]
            jobs[idle[a]], state[j] = j,2


@njit(cache=True)
def exit_delay(i,pos,goal,adj,dist,codes,width):
    """How long a stopped neighbor would block the first available route to service."""
    p = pos[i]
    distance = dist[goal,p]
    if distance == 0:
        return 0.
    gain = -1.
    downhill = 0.
    for m,q in enumerate(adj[p]):
        if m == 0 or q < 0:
            continue
        step = distance-dist[goal,q]
        if step < gain:
            continue
        free = True
        for k,r in enumerate(pos):
            if i == k:
                continue
            dx,dy = p%width-r%width,p//width-r//width
            if abs(dx)<=2 and abs(dy)<=2 and codes[dx+2,dy+2,m,0]:
                free = False
                break
        if free:
            gain = max(gain,step)
            downhill += step > 0
    return max(0.,1.-gain)*1.8 + .45/(1.+downhill)
