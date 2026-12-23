"""Separate-deletion bounds with nested floors. Enumerate all feasible assignments independently."""
from .cohort import *
def components(now,later,mask,urgent,r,u,k):
    n,m=now.shape
    b=len(later)
    allcost=np.vstack((now,later))
    c,d=separate(now,later,mask,urgent,r,u,k)
    p,a=seats(allcost,n,mask,r,urgent,u,k)[:2]
    actual=allcost[p,a].sum()
    if not b:
        assert abs(now[c,d].sum()-actual)<1e-7
        return dict(b=0,n=n,regret=0.,bound=0.,multiple=0.,rivalry=0.,floor=0.,duplicate=0,flip=0)
    def terms(chosen):
        rem=np.ones(m,bool)
        rem[chosen]=False
        need=max(0,k-int(mask[chosen].sum()))
        g=later[:,rem]
        out=value(g,mask[rem],need)
        nofloor=value(g,mask[rem],0)
        ith=g.min(1).sum()
        one=later.min(1).sum()
        first=np.argmin(later,axis=1)
        gap=np.partition(later,1,axis=1)[:,1]-later.min(1)
        estimate=one+gap[~rem[first]].sum()
        factors=np.array([ith-estimate,nofloor-ith,out-nofloor])
        assert min(factors)>=-1.e-7
        return out,factors
    exact,factors=terms(d)
    full,err=terms(a[:n])
    assert abs(now[np.arange(n),a[:n]].sum()+full-actual)<1e-7
    regret=now[c,d].sum()+exact-actual
    assert -1.e-7<=regret<=factors.sum()-err.sum()+1.e-7
    return dict(b=b,n=n,regret=regret,bound=factors.sum(),multiple=factors[0],rivalry=factors[1],floor=factors[2],
        duplicate=b-len(set(later.argmin(1))),flip=int(set(d)!=set(a[:n])))
def test():
    rng=np.random.default_rng(515151)
    rep=0
    high=0.
    ans=[]
    for g in range(2600):
        m=int(rng.integers(2,8))
        n=int(rng.integers(1,min(m,5)))
        b=int(rng.integers(0,min(m-n,5-n)+1))
        long,flag=rng.random((2,m))<.5
        c=rng.normal(size=(n+b,m))
        if g%2==0:c=c.round()
        r=int(rng.integers(min(n,long.sum())+1))
        u,k=requirements(long,flag,n,b,r,rng.integers(n+1),rng.integers(n+b+1))
        seq=np.array(list(permutations(range(m),n+b)))
        feasible=(long[seq[:,:n]].sum(1)>=r)&(flag[seq[:,:n]].sum(1)>=u)&(long[seq].sum(1)>=k)
        plain=np.array(list(permutations(range(m),n)))
        short=(long[plain].sum(1)>=max(r,k-b))&(flag[plain].sum(1)>=u)
        assert set(map(tuple,seq[feasible,:n]))==set(map(tuple,plain[short]))
        A=c[np.arange(n+b),seq].sum(1)
        y=separate(c[:n],c[n:],long,flag,r,u,k)[1]
        yes=feasible & np.all(seq[:,:n]==y,axis=1)
        z=components(c[:n],c[n:],long,flag,r,u,k)
        gap=abs(z['regret']-(A[yes].min()-A[feasible].min()))
        assert gap<1.e-7
        rep+=len(seq)
        high=max(gap,high)
        ans.append(z)
    result=dict(cases=len(ans),solutions=rep,max_error=high,strict=sum(float(t['regret'])>1.e-7 for t in ans),
        single_strict=sum(t['n']==1 and float(t['regret'])>1.e-7 for t in ans))
    print(result)
    assert result['cases']==2600 and result['solutions']==726913
if __name__=='__main__':test()
