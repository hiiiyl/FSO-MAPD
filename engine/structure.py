"""Small-instance structure certificates. No training, simulation, or solver changes."""
import os
import sys
from pathlib import Path
from itertools import product, combinations
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RCSR_REFERENCE", str(next((d / "reference" for d in ROOT.parents if (d / "reference/experiments/simulator").is_dir()), ROOT.parent / "reference")))
sys.path.insert(0, str(ROOT/"src"))
from reference import TRACKING_MOVES as MOVES
from dispatch_rollout import graph_arrays
from recourse import district_fields
from recovery import recover
from test_recovery import _brute, instance


def swept(r, a, b):
    # r = start of j minus start of i. Compute in exact rational arithmetic.
    v = (b[0]-a[0], b[1]-a[1])
    vv = sum(x*x for x in v)
    t = min(1, max(0, F(-sum(x*y for x,y in zip(r,v)),vv))) if vv else 0
    return sum((x+t*y)**2 for x,y in zip(r,v))


def verify_geometry():
    _, codes = graph_arrays((5,5),bytes(25))
    origin = (0,0)
    assert MOVES[0] == origin and set(MOVES) == set(product(range(-1,2),repeat=2))
    count = kept = same = 0
    exceptions = set()
    for x,y in product(range(-2,3),repeat=2):
        r = x,y
        if r==origin:
            continue
        for i,a in enumerate(MOVES):
            for j,b in enumerate(MOVES):
                count += 1
                d = [swept(r,a if u else origin,b if v else origin)
                     for u,v in product(range(2),repeat=2)]
                code = 16*int(d[3]==0)+sum((1<<k) for k,t in enumerate(d) if 16*t<9)
                assert code==codes[2-x,2-y,i,j]
                if code&7:
                    continue
                kept += 1
                if a==(x+b[0],y+b[1]):
                    assert code==24
                    same+=1
                elif code:
                    assert code==8 and d[3]==F(1,2)
                    exceptions.add((r,a,b))
    target = {((sx*p,sy*q),(sx,sy),(-sx,-sy))
              for sx,sy in product((-1,1),repeat=2) for p,q in [(1,2),(2,1)]}
    assert exceptions==target and (count,kept,same)==(1944,1696,40)
    print('geometry: total, retained, same endpoint, exceptions',count,kept,same,len(exceptions))


def graph(pos,adj,codes,width,dist,goals,weights):
    def code(i,j,a,b):
        x = pos[i]%width - pos[j]%width
        y = pos[i]//width - pos[j]//width
        if max(abs(x),abs(y)) > 2:
            return 0
        return codes[2+x,2+y,a,b]
    arcs = {(i,q):a for i,p in enumerate(pos) for a,q in enumerate(adj[p])
            if a and q>=0 and goals[i]>=0 and weights[i]>0 and
            dist[goals[i],q] < dist[goals[i],p] and
            all(i==j or not code(i,j,a,0) for j in range(len(pos)))}
    ex = {e:set() for e in arcs}
    for e,f in combinations(arcs,2):
        if e[0]!=f[0] and e[1]!=f[1] and code(e[0],f[0],arcs[e],arcs[f]):
            ex[e].add(f)
            ex[f].add(e)
    return ex


def path_cover(ex):
    assert all(len(nb)<=2 for nb in ex.values())
    cover, seen = [], set()
    for e,nb in ex.items():
        if e in seen or len(nb)>1:
            continue
        path=[e]
        seen.add(e)
        while new:=ex[path[-1]]-seen:
            assert len(new)==1
            path.append(new.pop())
            seen.add(path[-1])
        cover.extend(path[1::2])
    assert seen==set(ex)  # rejects cycles
    assert all(e in cover or f in cover for e in ex for f in ex[e])
    return cover


def matching(edges,w,return_edges=False):
    # A private dummy column for every aircraft allows unmatched agents.
    if not edges:
        return set() if return_edges else 0
    rows={i:k for k,i in enumerate(sorted({i for i,q in edges}))}
    cols={q:k for k,q in enumerate(sorted({q for i,q in edges}))}
    m=np.zeros((len(rows),len(cols)+len(rows)))
    for i,q in edges:
        m[rows[i],cols[q]]=w[i]
    rr,cc=linear_sum_assignment(m,maximize=True)
    if return_edges:
        chosen=set(zip(rr,cc))
        return {(i,q) for i,q in edges if (rows[i],cols[q]) in chosen}
    return m[rr,cc].sum()


def repair_matching(ex,w):
    # Maximum-weight independent subset of an optimal assignment, per path.
    subset=matching(ex,w,True)
    selected={v:ex[v]&subset for v in subset}
    seen=set()
    result=0.
    for e in selected:
        if e in seen or len(selected[e])>1:
            continue
        a=b=0.
        while True:
            seen.add(e)
            a,b=b,max(b,a+w[e[0]])
            other=selected[e]-seen
            if not other:
                break
            e,=other
        result+=b
    assert seen==subset
    return result


def fpt(ex,w,cover):
    base=set(ex)-set(cover)
    best=0.
    for bits in product((False,True),repeat=len(cover)):
        take={e for e,b in zip(cover,bits) if b}
        left={i for i,q in take}
        right={q for i,q in take}
        if len(left)!=len(take) or len(right)!=len(take) or any(ex[e]&take for e in take):
            continue
        remain={(i,q) for i,q in base if i not in left and q not in right and not ex[i,q]&take}
        best=max(best,sum(w[i] for i in left)+matching(remain,w))
    return best


def hall(ex,w):
    # Explicitly enumerate subsets for a small-instance Hall deficiency certificate.
    sources={i for i,q in ex}
    nbr={i:{q for j,q in ex if j==i} for i in sources}
    last=loss=0.
    for t in sorted({w[i] for i in sources}):
        active={i for i in sources if w[i]>=t}
        gap=max(k-len(set().union(*(nbr[i] for i in group)))
                for k in range(len(active)+1) for group in combinations(active,k))
        loss+=(t-last)*gap
        last=t
    return sum(w[i] for i in sources)-loss


def verify(args):
    ex=graph(*args)
    w=args[-1]
    cv=path_cover(ex)
    joint=fpt(ex,w,cv)
    upper=matching(ex,w)
    simple=sum(w[i] for i in set(i for i,q in ex))
    direct=recover(*args)
    true,ind,tests=_brute(*args)
    assert np.allclose([joint,simple],[true,ind],atol=1.e-10,rtol=0)
    assert np.allclose([joint,simple],direct,atol=1.e-10,rtol=0)
    lower=repair_matching(ex,w)
    assert upper/2<=lower+1.e-10 and lower<=joint+1.e-10
    assert joint<=upper+1.e-10 and upper<=simple+1.e-10
    if len(w)<=8:
        assert abs(hall(ex,w)-upper)<1.e-10
    return joint,upper,simple,sum(map(len,ex.values()))//2,len(cv),tests


def examples():
    grid=np.ones((8,5),bool)
    for y,cells in enumerate(['.##','..#','...','...','#..','##.'],1):
        grid[y,1:4]=[v=='#' for v in cells]
    adj,codes,dist,_,_=district_fields(grid.shape,grid.tobytes(),((3,6),(1,1)))
    pos=np.array([16,23],np.int32)
    args=pos,adj,codes,5,dist,np.arange(2,dtype=np.int32),np.array([2.,3.])
    assert list(dist[np.arange(2),pos])==[2,2]
    assert set(graph(*args))=={(0,22),(1,17)}
    case=verify(args)
    assert case[:5]==(3,5,5,1,1)
    assert verify((*args[:-1],np.ones(2)))[:5]==(1,2,2,1,1)
    print('two vehicles with radius-one service disks: J,M,I,edges,cover,enumerations',case)
    adj,codes=graph_arrays((3,3),bytes(9))
    pos=np.array([3,5],np.int32)
    dist=np.ones((2,9),np.int16)
    dist[:,4]=0
    case=verify((pos,adj,codes,3,dist,np.arange(2,dtype=np.int32),np.array([2.,3.])))
    assert case[:5]==(3,3,5,0,0)
    print('shared destination: J,M,I,edges,cover,enumerations',case)
    n=8
    side=n+5
    adj,codes=graph_arrays((side,side),bytes(side**2))
    pos=np.array([i+1+(n+1-i)*side+t for i in range(n) for t in [0,2+side]],np.int32)
    dist=np.ones((2*n,side**2),np.int16)
    dist[np.arange(2*n),pos+np.tile([side+1,-side-1],n)]=0
    case=verify((pos,adj,codes,side,dist,np.arange(2*n,dtype=np.int32),np.ones(2*n)))
    assert case[:5]==(n,2*n,2*n,2*n-1,n)
    print('synthetic chain: J,M,I,edges,cover,enumerations',case)


def random_cases():
    rng=np.random.default_rng(6725201)
    grids=[rng.random((5,6))<.06 for _ in range(5)]
    total=hall_gap=extra_gap=exceptional=0
    for k in range(2000):
        n=int(rng.integers(2,8))
        args=instance(rng,n,6,5,k%2==0,1.,grids[k%5])
        j,m,i,e,c,t=verify(args)
        total+=t
        hall_gap+=int(i-m>1.e-10)
        extra_gap+=int(m-j>1.e-10)
        exceptional+=int(e>0)
    print('synthetic 2000: enumerations, I>M, M>J, exceptions',total,hall_gap,extra_gap,exceptional)


if __name__=='__main__':
    verify_geometry()
    examples()
    random_cases()
