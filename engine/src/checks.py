"""Unit checks outside evaluation cohorts."""
from small import *
from bounds import cap
from alns import improve,score
from prefixes_cost import prefixes
def test_geometry():
    adj,codes=pl.recourse.graph_arrays((2,7),np.zeros((2,7),bool).tobytes())
    checks=0
    for i,j in permutations(range(14),2):
        x,y=i%7-j%7,i//7-j//7
        for a,u in enumerate(adj[i]):
            for b,v in enumerate(adj[j]):
                if min(u,v)<0:continue
                h=any(s.audit.geometry(x,y,*(f*(u%7-i%7),f*(u//7-i//7),g*(v%7-j%7),g*(v//7-j//7)))[1] for f,g in product((0,1),repeat=2))
                assert h==bool(abs(x)<=2 and codes[x+2,y+2,a,b])
                checks+=1
    print('geometry',checks)
def test_alns():
    t=make(1,2)
    adj,codes,dist,*_=pl.recourse.district_fields(t.net.mask.shape,t.net.key,sites)
    rng=np.random.default_rng(1)
    wins=0
    for z in range(100):
        p=rng.integers(0,4,size=8)
        v=rng.choice(14,4,replace=False)
        P=prefixes(v,p,(p+2)%4,dist,dist.astype(float),adj,5)
        C=rng.uniform(0,10,(4,8))
        long=np.arange(8)%2==0
        A=np.arange(4)
        J=A.copy()
        new=improve(A,J,C,P,codes,7,long,2,z+1)
        assert long[new].sum()>=2 and len(set(new))==4
        before,after=[score(A,k,C,P,codes,7) for k in (J,new)]
        assert after<=before+1e-9
        wins+=int(after<before-1e-8)
    print('ALNS admissible 100, improvements',wins)
def test_capacity():
    for k in range(8):
        t=make(k,10)
        rng=random.Random(k)
        t.link=tuple(r+2 if rng.random()<.7 else None for r in range(H))
        vals=[]
        for i in range(2):
            @lru_cache(None)
            def pick(r):
                if r>=H:return 0
                L=min([H]+[u for u in t.link[r:] if u!=None])
                return max(pick(r+1),t.flags[r][i]+pick(L))
            for r in range(H):
                def feasible(m):
                    last=-1
                    for z in m:
                        if z<last:return False
                        last=min([H]+[u for u in t.link[z:] if u!=None])
                    return True
                exact=max(sum(t.flags[z][i] for z in range(r,H) if mask>>z&1) for mask in range(0,1<<H,1<<r) if feasible([z for z in range(r,H) if mask>>z&1]))
                assert pick(r)==exact
                vals.append(exact)
    print('suffix schedules',len(vals)*8)
if __name__=='__main__':
    test_geometry()
    test_alns()
    test_capacity()
