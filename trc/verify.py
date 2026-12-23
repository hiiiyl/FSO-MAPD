"""Continuous separation across move and hover outcomes."""
import numpy as np
import workload
from .scenarios import SERVICE
from numba import njit

@njit(cache=True)
def separation(pts,wants,end,mask):
    # Recalculate with clamped Euclidean projection in relative velocity coordinates.
    # For each pair the current separation is checked as well as both single holds.
    h,n=end.shape
    minima=np.full(h,1.e6)
    robust=1.e6
    for t in range(h):
        for i in range(n):
            p=pts[t,i]
            q=wants[t,i]
            a,b=p%60,p//60
            u,v=q%60-a,q//60-b
            assert 0<=p<3600 and 0<=q<3600 and abs(u)<=1 and abs(v)<=1
            assert not mask[b,a] and not mask[b+v,a+u] and not mask[b,a+u] and not mask[b+v,a]
            for j in range(i):
                r=pts[t,j]
                x,y=a-r%60,b-r//60
                vi=(end[t,i]%60-a)-(end[t,j]%60-r%60)
                vj=(end[t,i]//60-b)-(end[t,j]//60-r//60)
                d=vi*vi+vj*vj
                s=0. if d==0 else min(1.,max(0.,-(x*vi+y*vj)/d))
                minima[t]=min(minima[t],(x+s*vi)**2+(y+s*vj)**2)
                if max(abs(x),abs(y))<=2:
                    for m in (0,1):
                        for k in (0,1):
                            dx=m*u-k*(wants[t,j]%60-r%60)
                            dy=m*v-k*(wants[t,j]//60-r//60)
                            den=dx*dx+dy*dy
                            z=0. if den==0 else min(1.,max(0.,-(x*dx+y*dy)/den))
                            dist2=(x+z*dx)**2+(y+z*dy)**2
                            robust=min(robust,dist2)
                            assert dist2>=.5625
    return np.sqrt(minima),np.sqrt(robust)
