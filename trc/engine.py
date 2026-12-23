"""Causal executor sharing the frozen allocator, trajectories and flight checks."""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
import random
from .io import *
from .scenarios import build
from .stations import Berths
from .observer import instrument, spatial_row
import batch, context_arms, trial, renew, flight, dispatch, recourse, paper_motion
from workload import Stop
from reference import track
from geometry import actual_sweep
from survival import exact_price
from ledger import Ledger
from urban_lifelong_planning.target_pool import TargetRecord
from affect import fast_improve
from option_fast import option_improve
from recourse import district_fields

ORIGINAL=renew.improve
CHOOSE=renew.choose

def start():
    context_arms.start()

def move_code(command,w=60):
    return [-1 if q is None else int(q[0]+w*q[1]) for q in command]

def run(r,policy,motion='J',station=False,legacy=None,observe=True):
    begin=time.perf_counter()
    tape=legacy or build(r)
    d=tape.d
    n,h=d.n,d.steps
    public=SimpleNamespace(d=d,case=tape.case,net=tape.net,waves=tape.waves)
    # Announce only the current wave. The allocator sees no realised flags, link tape or future orders.
    state=dict(markets=[],bids=[],offline=0.)
    spatial=observe and r['suite']=='E2'
    geom=observe and r['suite']=='E3' and policy=='Fleet' and motion=='J'
    cls=batch.alloc(policy)
    if motion in ('flow','mca'):
        import importlib
        dm=importlib.import_module(motion).Demand(public)
    else:
        dm=dispatch.FleetDemand(public)
        dm.allocator=instrument(cls,state,spatial and policy=='Fleet')(dm)
    law=tape.case.truth
    berr=Berths() if station else None
    method={'J':fast_improve,'M':None,'I':option_improve}.get(motion,ORIGINAL)
    if motion=='M' or geom:
        from .geometry_check import m_improve, diagnose
        if motion=='M':method=m_improve
    arm={'I':'rni','no_search':'flat','no_next':'rnf'}.get(motion,'rnom')
    ledger=Ledger(d.budget,n)
    obs=pos=tape.starts
    messages={}
    stamp=last=0
    trace,records,snaps,spatial_log,motion_log=[],[],[],[],[]
    count=0
    lc=[]
    _,_,disk,grid,loc=district_fields(tape.net.mask.shape,tape.net.key,tape.waves.sites)
    index={p:i for i,p in enumerate(tape.waves.sites)}
    captured={}
    def improve(*a):
        if geom:captured['args']=(a[0].copy(),*a[1:])
        u=method(*a)
        if geom:captured['action']=u[0]
        return u
    def choose(name,scores,before,*args):
        if t%20==0:captured.update(proposals=list(scores),scores=list(scores.values()),before=before)
        return CHOOSE(name,scores,before,*args)
    def forecast(seed,name):
        return random.Random(r['search'][t][0])
    def search(*args):
        meta['search']=16 if policy=='ALNS' else 64
        return original_search(*args[:-1],r['search'][t][1])
    with ExitStack() as st:
        st.enter_context(patch.object(renew,'improve',improve))
        st.enter_context(patch.object(renew,'choose',choose))
        if legacy is None:
            st.enter_context(patch.object(recourse,'stream',forecast))
            if policy in ('Budget64','ALNS'):
                import alns, alns64
                mod=alns64 if policy=='Budget64' else alns
                original_search=mod.improve
                st.enter_context(patch.object(mod,'improve',search))
        for t in range(h):
            if t in messages:
                ts,observed=messages.pop(t)
                if ts>stamp:stamp,obs=ts,observed
            for p,q,prio in tape.arrivals[t]:
                k=2*count
                dm.descriptions[k]=Stop(k,p,t,prio,q)
                dm.pool.active[k]=TargetRecord(k,p,t)
                dm.known_locations.extend((p,q))
                records.append(dict(assigned=None,uav=None,picked=None,delivered=None,end='waiting',passed=False))
                count+=1
            dm.last_release=t
            old=dm.assignments.copy()
            meta=state['decision']={}
            state['offline']=0.
            captured.clear()
            ts=time.perf_counter()
            view=dm.dispatch(obs,t)
            ds=time.perf_counter()
            assert all(dm.assignments[i]==k for i,k in old.items())
            assigned=[(int(i),k) for i,k in dm.assignments.items() if i not in old]
            if assigned and hasattr(dm.allocator,'eligible'):
                assert len(assigned)==min(n-len(old),len(assigned)+len(view.pending))
                actual=sum(k in dm.allocator.eligible for _,k in assigned)
                assert actual>=dm.allocator.required
                lc.append([len(assigned),actual,dm.allocator.required,int(len(assigned)>1),sum(dm.allocator.length(k) for _,k in assigned)])
                meta['long_admitted']=actual
            for i,k in assigned:
                rec=records[k//2]
                assert rec['assigned'] is None and k%2==0
                rec.update(assigned=t,uav=i,end='empty')
            log=[]
            stale=stamp<last
            ts2=time.perf_counter()
            if stale:
                cmd=(None,)*n
                debit={}
                meta.update(stale=True,candidates=0,fallback=False)
            else:
                fn=paper_motion.plan if motion in ('pibt','hindrance') else trial.plan
                dec=fn(tape.net,obs,view,law,ledger,'no-pooling',depth=2,samples=4,
                    arm=motion if fn==paper_motion.plan else arm,log=log)
                cmd,debit=dec.command,dec.debits
                if berr and berr.hold:
                    cmd=tuple(None if i in berr.hold else q for i,q in enumerate(cmd))
                    debit=exact_price(obs,cmd,tape.net,law)
                meta.update(stale=False,candidates=dec.proposals,fallback=dec.fallback,reason=dec.reason,
                            planner=log[0] if log else [])
            assert not debit
            ledger.commit(t,t+1,cmd,debit)
            ts3=time.perf_counter()
            meta.update(dispatch_ms=(ds-ts-state['offline'])*1e3,move_ms=(ts3-ts2)*1e3)
            if geom and 'args' in captured:
                diag=diagnose(captured['args'],captured['action'],motion,snapshot=t%20==0)
                if 'snapshot' in diag:captured['sweep']=diag.pop('snapshot')
                motion_log.append(dict(t=t,**diag))
            if t%20==0 or meta['fallback']:
                snaps.append(dict(t=t,pos=obs,assigned=list(dm.assignments.items()),
                     **{k:v for k,v in captured.items() if k!='args'}))
            if any(q is not None for q in cmd):last=t+1
            desired=tuple(track(tape.net,a,q) for a,q in zip(pos,cmd))
            ends=tuple(b if bit else a for a,b,bit in zip(pos,desired,tape.flags[t]))
            minimum,hits,_=actual_sweep(pos,ends)
            expected,charges=flight.event_audit(pos,desired,tape.flags[t],law,debit)
            assert not (hits or expected or charges) and len(set(ends))==n,(t,pos,cmd,ends)
            # Step-end events. The original workload.Demand.advance owns both task transitions.
            incoming=dm.assignments.copy()
            if berr:
                occ,wait,block=berr.advance(dm,pos,ends,t+1)
            else:
                dm.advance(pos,ends,t+1)
                occ,wait,block=[],0,0
            drops,empty,waits=[],[],[]
            for i,k in incoming.items():
                rec=records[k//2]
                assert rec['uav']==i
                if k%2==0 and pos[i]!=ends[i]:empty.append(ends[i])
                if r.get('crossing') and k%2:
                    c=r['crossing']['point']
                    if any(max(abs(v[0]-c[0]),abs(v[1]-c[1]))<=r['crossing']['radius'] for v in (pos[i],ends[i])):
                        rec['passed']=True
                if dm.assignments.get(i)==k:continue
                if k%2==0:
                    assert dm.assignments[i]==k+1 and rec['picked'] is None
                    rec.update(picked=t+1,end='loaded')
                    waits.append((dm.descriptions[k].point,t+1-rec['assigned']))
                else:
                    assert i not in dm.assignments and rec['delivered'] is None
                    rec.update(delivered=t+1,end='delivered')
                    drops.append(ends[i])
            a=dm.assignments
            loaded=sum(k%2 for k in a.values())
            q=count-len(dm.finished)
            pending=len(view.pending)
            assert q==len(dm.pool.active)==pending+len(a)
            command=move_code(cmd)
            row=dict(t=t,requests=len(tape.arrivals[t]),accepted=len(tape.arrivals[t]),assigned=assigned,pickups=len(waits),
                 deliveries=len(drops),Q=q,pending=pending,empty=len(a)-loaded,loaded=loaded,
                 flight=sum(x!=y for x,y in zip(pos,ends)),empty_flight=len(empty),occupancy=occ,station_wait=wait,
                 blocked=block,min_distance=minimum,cmd=command,command_sha=sha(np.array(command,dtype='<i4').tobytes()),
                 ends=move_code(ends),decision=meta)
            row['hover']=n-row['flight']
            if spatial:row.update(released_at=drops,empty_at=empty,pickup_wait=waits)
            trace.append(row)
            if spatial and (t+1)%5==0:
                spatial_log.append(spatial_row(r,dm,t+1,ends,trace))
            pos=ends
            if tape.link[t] is not None:messages[tape.link[t]]=(t+1,pos)
    if berr:
        for i in berr.hold:
            records[dm.assignments[i]//2]['end']+='_'+('queued' if i in berr.arrivals else 'service')
    if legacy is None:
        for j,row in enumerate(r['requests']):
            uid,release,p,q,priority,dist,length,*_=row
            records[j].update(id=uid,release=release,pickup=r['sites'][p],drop=r['sites'][q],priority=priority,
                              dist=dist,length=length)
    return dict(orders=records,steps=trace,snapshots=snaps,space=spatial_log,motion=motion_log,
              markets=state['markets'],bids=state['bids'],service=berr.events if berr else [],
              utilisation=dict((str(k),v) for k,v in berr.per_site.items()) if berr else {},
              cmd=sha(np.asarray([x['cmd'] for x in trace],dtype='<i4').tobytes()),
              alloc=np.sum(lc,axis=0).tolist() if lc else [],time_s=time.perf_counter()-begin,
              peak_mb=peak_mb(),finished=dm.finished)
