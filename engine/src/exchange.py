"""Reassemble nonconflicting parts of distinct survival-scored fleet proposals."""
import numpy as np
from numba import njit


@njit(cache=True)
def mix(acts,values,pos,codes,width,seed):
    """Improve over an all-fleet seed by an exact two-option component replacement.

    A vertex joins another when borrowing a move from donor would conflict with
    keeping the other's incumbent move. Swapping entire connected components
    therefore preserves each first interval's robust continuous separation.
    Per-vehicle marginal forecasts guide the proposal; the caller must score
    the assembled action jointly before it can enter final selection.
    """
    n=len(pos)
    chosen=acts[seed].copy()
    predicted=values[seed].copy()
    for row in range(len(acts)):
        donor=acts[row]
        parent=np.arange(n)
        for i,p in enumerate(pos):
            for j in range(i):
                q=pos[j]
                dx,dy=p%width-q%width,p//width-q//width
                if abs(dx)>2 or abs(dy)>2:
                    continue
                if codes[dx+2,dy+2,chosen[i],donor[j]] or codes[dx+2,dy+2,donor[i],chosen[j]]:
                    a,b=i,j
                    while parent[a]!=a:
                        a=parent[a]
                    while parent[b]!=b:
                        b=parent[b]
                    parent[a]=b
        gain=np.zeros(n)
        for i in range(n):
            a=i
            while parent[a]!=a:
                a=parent[a]
            parent[i]=a
            if chosen[i]!=donor[i]:
                gain[a]+=values[row,i]-predicted[i]
        for i in range(n):
            if gain[parent[i]]>1.e-8 and chosen[i]!=donor[i]:
                chosen[i]=donor[i]
                predicted[i]=values[row,i]
    return chosen
