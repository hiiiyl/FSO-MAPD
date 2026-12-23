from replay_audit import contact, enumerated_masses
from itertools import combinations, product

def event_audit(starts,desired,flags,law,cert):
    """Different quadratic predicate and independent enumeration of discrete ranks."""
    pairs=[]
    actual_debits={}
    for i,j in combinations(range(len(starts)),2):
        a,c=starts[i],starts[j]
        dx,dy=a[0]-c[0],a[1]-c[1]
        if max(abs(dx),abs(dy))>2:
            continue
        ax,ay=desired[i][0]-a[0],desired[i][1]-a[1]
        bx,by=desired[j][0]-c[0],desired[j][1]-c[1]
        outcomes=[contact(dx,dy,ax*u,ay*u,bx*v,by*v) for u,v in product((0,1),repeat=2)]
        if any(outcomes):
            masses=enumerated_masses(law.threshold(i),law.threshold(j),
                    law.shared+int(i%2==j%2)*law.sector)
            cost=sum(v for h,v in zip(outcomes,masses) if h)
            if cost:
                actual_debits[i,j]=cost
            if outcomes[2*flags[i]+flags[j]]:
                pairs.append((i,j))
    if cert is not None and cert!=actual_debits:
        raise AssertionError(("independent collision repricing disagreement",cert,actual_debits))
    return pairs,actual_debits
