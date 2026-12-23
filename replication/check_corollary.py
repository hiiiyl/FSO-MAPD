"""Exhaustive, deterministic count and extension checks for Corollary 1.

Run with Python 3.10+ using only the standard library. Each current or
future order subset represents all its permutations, which are equivalent
for feasibility on a complete bipartite graph with finite edge costs.
"""
from itertools import combinations
from collections import Counter
import json

def rounded(z,long_releases,total):
    q,r = divmod(z*long_releases,total)
    return q+int(2*r>=total)

def check():
    out=Counter()
    for m in range(2,6):
        sets={k: [sum(1<<j for j in items) for items in combinations(range(m),k)]
              for k in range(m+1)}
        for n in range(1,m):
            for b in range(m-n+1):
                remaining={j:[f for f in sets[b] if not (f&j)] for j in sets[n]}
                # The two masks may overlap. All 4^m patterns are covered.
                for L in range(1<<m):
                    ext={j:max(((j|f)&L).bit_count() for f in remaining[j]) for j in sets[n]}
                    for P in range(1<<m):
                        ell,priority=L.bit_count(),P.bit_count()
                        overlap=(L&P).bit_count()
                        current=[((j&L).bit_count(),(j&P).bit_count(),ext[j]) for j in sets[n]]
                        for A in range(b,5):
                            N=m+A
                            for al in range(A+1):
                                nl=ell+al
                                z=A+n
                                t=rounded(z,nl,N)
                                tb=rounded(z+b,nl,N)
                                assert t==(2*z*nl+N)//(2*N)
                                assert tb==(2*(z+b)*nl+N)//(2*N)
                                assert t<=tb<=t+b
                                r=min(n,ell,max(0,t-al))
                                k=max(r,tb-al)
                                for ap in range(A+1):
                                    h=max(0,(A+n)*(priority+ap)//N-ap)
                                    hs=min(h,n,priority,n-r+overlap)
                                    ks=min(k,ell,n+b-max(0,hs-overlap))
                                    # Derive the two targets by actual subset enumeration.
                                    h_enum=min(h,max(q for d,q,e in current if d>=r))
                                    k_enum=min(k,max(e for d,q,e in current if d>=r and q>=h_enum))
                                    assert (hs,ks)==(h_enum,k_enum)
                                    assert r<=ks<=r+b and max(r,ks-b)==r
                                    out['states']+=1
                                    out['states_with_return']+=int(b>0)
                                    out['states_with_overlapping_groups']+=int(overlap>0)
                                    out['states_with_raised_combined_target']+=int(ks>r)
                                    out['states_at_half_integer']+=int((2*z*nl)%(2*N)==N or (2*(z+b)*nl)%(2*N)==N)
                                    out['current_subsets']+=len(current)
                                    for d,q,e in current:
                                        base=d>=r and q>=hs
                                        expanded=d>=r and q>=h_enum and e>=k_enum
                                        if base!=expanded:
                                            raise AssertionError((m,n,b,A,L,P,al,ap,d,q,e))
    # A separate counterexample with one missing edge, outside the theorem.
    # First aircraft has both options, second aircraft can only serve order 0.
    out['violations']=0
    current_choices={0,1}
    extendible={j for j in current_choices if {0}-{j}}
    assert extendible=={1}
    out['missing_edge_counterexample_confirmed']=True
    return dict(out)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without the -O option.')
    print(json.dumps(check(),indent=2))
