from collections import Counter
from itertools import product, combinations, permutations

def decomposition():
    q=range(4)
    count=Counter()
    for entries in product((-1,0,1),repeat=8):
        c=[entries[:4],entries[4:]]
        base=sum(map(min,c))
        losses=[sum(min(row[l]for l in q if l!=j) for row in c)-base for j in q]
        for n in (1,2):
            for j in combinations(q,n):
                avail=tuple(i for i in q if i not in j)
                d=sum(losses[l] for l in j)
                ft=sum(min(row[l]for l in avail) for row in c)
                matches=[(c[0][x]+c[1][y],x,y) for x,y in permutations(avail,2)]
                r0=min(v for v,x,y in matches)
                for nl in range(min(2,len(avail))+1):
                    # All cost matrices are enumerated, so relabelling columns covers
                    # every placement of a given number of outstanding long trips.
                    longs=set(avail[:nl])
                    for residual in range(nl+1):
                        R=min(v for v,x,y in matches if (x in longs)+(y in longs)>=residual)
                        terms=(R-r0,r0-ft,ft-base-d)
                        assert min(terms)>=0 and sum(terms)==R-base-d
                        if n==1:
                            assert terms[2]==0
                            if residual==0:
                                assert terms[0]==0 and R-base-d==terms[1]
                                count['one_current_no_residual']+=1
                        for k,v in enumerate(terms):
                            if v>0:count[['positive_requirement','positive_competition','positive_interaction'][k]]+=1
                        count['tested']+=1
    assert min(count.values())>0 and len(count)==5
    return dict(count,violations=0,design='Four orders, two returning aircraft, one or two current assignments, all 3^8 future cost matrices in {-1,0,1}.')

if __name__=="__main__":
    print(decomposition())
