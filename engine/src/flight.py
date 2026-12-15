"""Common mission executor with independent risk accounting."""
from replay_audit import contact, enumerated_masses
from dataclasses import asdict
import hashlib
from itertools import combinations, product
import json
from statistics import mean
from time import perf_counter

import numpy as np

from workload import Demand, Design, Inputs
from geometry import ConflictGraph, actual_sweep
from ledger import Ledger
from model import SCALE
from reference import StateMessage, track
METHODS = ("no-pooling",)
plan = None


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


def simulate(d,seed,method,inputs=None,*,trace=False,depth=3,samples=6,deadline_ms=None):
    if method not in METHODS:
        raise ValueError(method)
    tape=inputs or Inputs(d,seed)
    demand=Demand(tape)
    law=tape.case.truth
    net,starts,n=tape.net,tape.starts,d.n
    ledger=Ledger(d.budget,n)
    certified=method not in ("rhcr","rcsr","independent")
    messages=tuple(StateMessage(i,0,p,1500.,None,0) for i,p in enumerate(starts))
    energies=[1500.]*n
    arrivals={}
    last_move=0
    digest=hashlib.sha256()
    moving=hover_jobs=near=hits=actual_risk=fallback=stale=audited=positive=0
    inspected=evaluated=0
    latencies,prices,details=[],[],[]
    failures=[]
    first_contact=None
    min_distance=float("inf")
    initial=ledger.remaining
    balance=initial
    for tick in range(d.steps):
        if tick in arrivals:
            messages=max((messages,*arrivals.pop(tick)),key=lambda pack:pack[0].timestamp)
        obs=tuple(m.position for m in messages)
        demand.announce(tick)
        before=perf_counter()
        view=demand.dispatch(obs,tick)
        indices=[1]*n
        debits={}
        if messages[0].timestamp < last_move:
            cmd=(None,)*n
            stale+=1
        else:
            deadline=before+deadline_ms/1000 if deadline_ms is not None else None
            dec=plan(net,obs,view,law,ledger,method,depth=depth,samples=samples,deadline=deadline)
            cmd,debits=dec.command,dec.debits
            fallback+=int(dec.fallback)
            if dec.fallback:
                failures.append((tick,dec.reason))
            inspected+=dec.proposals
            evaluated+=dec.evaluated
            prices.append(dec.shadow)
        if certified:
            ledger.commit(tick,tick+1,cmd,debits)
        latencies.append(1000*(perf_counter()-before))
        if any(q is not None for q in cmd):
            last_move=tick+1
        desired=tuple(track(net,a,q) for a,q in zip(starts,cmd))
        flags=tape.flags[tick]
        ends=tuple(b if bit else a for a,b,bit in zip(starts,desired,flags))
        distance,pairs,close=actual_sweep(starts,ends)
        expected,costs=event_audit(starts,desired,flags,law,debits if certified else None)
        assert expected==pairs
        if certified:
            balance-=sum(costs.values())
            if balance!=ledger.remaining or balance<0 or len(ledger.records)!=tick+1:
                raise AssertionError("independent ledger violation")
            audited+=n*(n-1)//2
            positive+=len(costs)
        actual_risk+=sum(costs.values())
        min_distance=min(min_distance,distance)
        near+=len(close)
        hits+=len(pairs)
        moving+=sum(a!=b for a,b in zip(starts,ends))
        for i,(a,b) in enumerate(zip(starts,ends)):
            energies[i]-=((a[0]-b[0])**2+(a[1]-b[1])**2)**.5 or .15
        digest.update(json.dumps([cmd,sorted(debits.items()),ends],separators=(",",":")).encode())
        if trace:
            details.append(dict(t=tick,starts=starts,cmd=cmd,ends=ends,conflicts=pairs,
                                debits=[[*ij,v] for ij,v in sorted(debits.items())],balance=balance))
        if pairs:
            first_contact=tick
            break
        old=len(demand.finished)
        demand.advance(starts,ends,tick+1)
        hover_jobs+=sum(v[3]==0 for v in demand.finished[old:])
        starts=ends
        if tape.link[tick] is not None:
            pack=tuple(StateMessage(i,tick+1,p,energies[i],demand.assignments.get(i),
                     indices[i] if cmd[i] is not None and p==cmd[i] else 0,tick) for i,p in enumerate(ends))
            arrivals.setdefault(tape.link[tick],[]).append(pack)
    jobs=demand.finished
    row=dict(design=asdict(d),seed=seed,method=method,map=tape.map_id,law=law.name,tape=tape.digest,
        decisions=digest.hexdigest(),cycles=len(latencies),completed=len(jobs),throughput=len(jobs)/d.steps,
        weighted_service=sum(j[2] for j in jobs),zero_travel_jobs=hover_jobs,
        task_distance_sum=sum(j[3] for j in jobs),responses=[j[0]-j[1] for j in jobs],
        collision=int(bool(hits)),contact_tick=first_contact,near_pairs=near,minimum=min_distance,
        moved=moving,waiting=n*len(latencies)-moving,stale_holds=stale,
        true_debit=actual_risk,charged=ledger.spent if certified else None,
        remaining=ledger.remaining if certified else None,audited_pairs=audited,positive_events=positive,
        over_wallet_pairs=sum(v>d.budget//(n*(n-1)//2) for v in ledger.by_pair.values()) if certified else None,
        largest_pair=max(ledger.by_pair.values(),default=0) if certified else None,
        audit_underprices=0 if certified else None,ledger_violations=0 if certified else None,
        proposals=inspected,valuations=evaluated,fallbacks=fallback,mean_shadow=mean(prices) if prices else None,
        latency_ms=latencies,solver_failures=failures)
    if trace:
        row["trace"]=details
    return row
