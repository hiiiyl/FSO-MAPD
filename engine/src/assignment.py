"""Best-first assignment relaxation for robust one-step movement."""
import heapq
import numpy as np
from scipy.optimize import linear_sum_assignment
from numba import njit

@njit(cache=True)
def allowed(pos,adj,codes,width,cost):
    # A robust command must survive every other vehicle holding.
    valid=np.full((len(pos),len(adj)),np.inf)
    for i,p in enumerate(pos):
        for a,q in enumerate(adj[p]):
            if q<0: continue
            for j,r in enumerate(pos):
                if i==j: continue
                x=p%width-r%width
                y=p//width-r//width
                if abs(x)<=2 and abs(y)<=2 and codes[x+2,y+2,a,0]:
                    break
            else:
                valid[i,q]=cost[i,a]
    return valid

@njit(cache=True)
def conflict(pos,codes,width,moves):
    for i,p in enumerate(pos):
        for j in range(i):
            q=pos[j]
            x=p%width-q%width
            y=p//width-q//width
            if abs(x)<=2 and abs(y)<=2 and codes[x+2,y+2,moves[i],moves[j]]:
                return i,j
    return -1,-1

def solve(pos,adj,codes,width,cost,limit=32):
    """Return (action, nodes popped). None on node cap, never a relaxed action."""
    matrix=allowed(pos,adj,codes,width,cost)
    n=len(pos)
    rows=np.arange(n)
    nodes=[]
    seen=set()
    def push(bans):
        if bans in seen: return
        seen.add(bans)
        tmp=matrix.copy()
        for i,q in bans: tmp[i,q]=np.inf
        try: _,cols=linear_sum_assignment(tmp)
        except ValueError: return
        heapq.heappush(nodes,(tmp[rows,cols].sum(),len(seen),cols,bans))
    push(frozenset())
    for count in range(1,limit+1):
        if not nodes: raise ArithmeticError('hover unavailable')
        _,_,cols,bans=heapq.heappop(nodes)
        moves=np.argmax(adj[pos]==cols[:,None],axis=1).astype(np.int32)
        i,j=conflict(pos,codes,width,moves)
        if i<0: return moves,count
        for k in (i,j): push(bans|{(k,cols[k])})
    return None,limit
