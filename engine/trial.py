"""Observed clearance times, robust paired prefix repair and closed-loop service ranking."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from assignment import solve
from repair import (Decision,SCALE,exact_price,recourse,reservation,service_disks,
                       forecast_pickups,repair_paths)
from evaluation import rollout
from exchange import mix
from stagnation import Observations,vacancy_costs,move_costs,pair_improve


def plan(network, starts, view, law, ledger, variant="no-pooling", *, depth=2, mu=.16, penalty_stage="both", search=True, stats=None, samples=4,
         deadline=None, price=0., arm="opt", log=None):
    reserve = ledger.cap*2//5
    cap = 0 if variant == "no-pooling" else ledger.remaining-reserve

    def checkpoint():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("expired before fleet commitment")

    try:
        checkpoint()
        if cap < 0 or depth < 1 or samples < 1 or view.remaining < 1 or price < 0 or not np.isfinite(price):
            raise ValueError("invalid planning arguments")
        sites = view.waves.sites
        index = {p:k for k,p in enumerate(sites)}
        adj,codes,dist,center,cells = recourse.district_fields(network.mask.shape,network.key,sites)
        disks = service_disks(network.mask.shape,network.key,sites)
        width = network.mask.shape[1]
        pos = np.array([y*width+x for x,y in starts],np.int32)
        pickup = np.array([index[j.point] if j and j.drop is not None else -1 for j in view.current],np.int32)
        target = np.array([index[j.drop or j.point] if j else -1 for j in view.current],np.int32)
        priority = np.array([j.priority if j else 1 for j in view.current],np.int32)
        release = np.array([j.release if j else view.tick for j in view.current],np.int32)
        future = forecast_pickups(view,index,target,pos,dist,cells)
        window = min(depth,view.remaining)
        scene = recourse.scenarios(starts,view,law,window,samples)
        jobs,_,goals,drops,_,priorities,_,_ = scene
        masses = recourse.mass_table(law,len(pos))
        speeds = np.array([1.-law.threshold(i)/100 for i in range(len(pos))])
        renewal = min(.14,view.waves.batch/(view.waves.period*len(pos)))
        observations = getattr(ledger,"_fleet_observations",None)
        if observations is None:
            observations = Observations(len(pos))
            ledger._fleet_observations = observations
        root_goals=np.where(pickup>=0,pickup,target)
        observations.update(view.tick,[j.key if j else None for j in view.current],pos,root_goals,dist)
        visits=observations.visits(len(adj))
        age=view.tick-observations.last_progress
        extra,load=vacancy_costs(adj,pos,root_goals,dist,speeds,visits,age)
        move_cost=move_costs(pos,pickup,target,dist,extra,load,visits,age,adj)
        stall=np.clip((age-1)/3.,0.,1.)*(target>=0)
        penalty=stall[:,None]*np.minimum(visits,3.)
        rows=np.arange(len(pos))
        if arm=='none': mu=0.
        if arm=='fixed': mu=0.
        if arm=='rank': penalty_stage="ranking"
        if arm=='gen': penalty_stage="proposal"
        if arm=='flat' or arm.startswith('r') and arm not in ('rank','return') or arm.startswith('f_'):
            penalty=np.zeros_like(penalty)
            penalty[rows,pos]=(target>=0)*1.
        if arm=='hover':
            hcost=penalty[rows,pos].copy()
            penalty.fill(0.)
            penalty[rows,pos]=hcost
        if arm=='return':
            penalty[rows,pos]=0.
        if arm=='nosearch': search=False
        move_cost+=(0. if penalty_stage=="ranking" else min(2.,2*mu))*penalty[rows[:,None],adj[pos]]
        route,pressure=recourse.congestion_fields(adj,dist,pos,jobs,goals[0])
        offers = {}
        for limit in sorted({0,cap}):
            for mode in range(4):
                checkpoint()
                act,debit = recourse.moves(pos,jobs,goals[0],drops[0],priorities[0],adj,codes,
                                    width,dist,center,route,pressure,masses,limit,view.tick,mode)
                offers[tuple(act)] = int(debit)
        for mode in range(2):
            checkpoint()
            paths,_ = reservation.reservation_paths(pos,pickup,target,priority,release,adj,codes,width,
                                   dist,route,pressure,cells,window,view.tick,mode)
            offers[tuple(paths[:,0])] = 0
            if mode == 0:
                checkpoint()
                repaired = repair_paths(pos,pickup,target,future,adj,codes,width,dist,route,
                                        disks,pressure,paths,view.tick)
                offers[tuple(repaired[:,0])] = 0
        congestion_path,_=reservation.reservation_paths(pos,pickup,target,priority,release,adj,codes,width,
                                dist,extra,load,cells,window,view.tick,1)
        offers[tuple(congestion_path[:,0])]=0
        offers[tuple(pair_improve(congestion_path[:,0],pos,adj,codes,width,move_cost,view.tick))]=0
        if search:
            checkpoint()
            candidate,count=solve(pos,adj,codes,width,move_cost)
            if stats is not None:
                stats.append((count,candidate is not None,candidate is not None and tuple(candidate) not in offers))
            if candidate is not None:
                offers[tuple(candidate)]=0
        def credit(act,debit):
            checkpoint()
            values=rollout(np.array(act),debit,pos,adj,codes,width,dist,center,cells,
                             route,pressure,masses,speeds,*scene,view.tick,view.remaining,
                             view.waves.period,renewal)
            return values-(0. if penalty_stage=="proposal" else mu)*penalty[rows,adj[pos,np.asarray(act)]]

        best,chosen,bill = -np.inf,None,0
        scores={}
        safe,values=[],[]
        for act,debit in offers.items():
            credits=credit(act,debit)
            score=credits.sum()-price*debit/SCALE
            scores[act]=score
            if debit==0:
                safe.append(act)
                values.append(credits)
            if (round(score,10),-debit) > (round(best,10),-bill):
                best,chosen,bill = score,act,debit
        if len(safe)>1:
            candidates=np.asarray(safe)
            estimates=np.asarray(values)
            incumbent=int(np.argmax(estimates.sum(axis=1)))
            act=tuple(mix(candidates,estimates,pos,codes,width,incumbent))
            if act not in offers:
                offers[act]=0
                score=credit(act,0).sum()
                scores[act]=score
                if (round(score,10),0)>(round(best,10),-bill):
                    best,chosen,bill=score,act,0
        before=chosen
        extra_stats=[]
        if arm=='fixed':
            # Identical generator and exchange as none. Only final ranking changes.
            adjusted={a:u-.16*penalty[rows,adj[pos,np.asarray(a)]].sum() for a,u in scores.items()}
            chosen=max(scores,key=lambda a:round(adjusted[a],10))
            best=adjusted[chosen]
        elif arm.startswith("r") and arm not in ("rank","return"):
            from renew import choose
            chosen,extra_stats=choose(arm,scores,chosen,pos,adj,codes,width,dist,root_goals,
                                      age,scene[-2],scene[-1],view.remaining,pickup,speeds,credit,
                                      target,visits,route,view.tick)
            best=scores[chosen]
        elif arm not in ('opt','hover','return','none','rank','gen','flat','nosearch'):
            from collective import choose
            chosen,extra_stats=choose(arm,scores,chosen,pos,adj,codes,width,dist,root_goals,
                                      age,scene[-2],scene[-1],view.remaining,pickup,speeds,credit)
            best=scores[chosen]
        a=np.asarray(chosen)
        stuck=(age>=4)&(target>=0)
        ret=(a!=0)&(visits[rows,adj[pos,a]]>0)
        log.append([len(scores),int(before!=chosen),int(stuck.sum()),int((stuck&(a==0)).sum()),
                    int((stuck&ret).sum()),int((target>=0).sum()),*extra_stats])
        if not np.isfinite(best):
            raise ArithmeticError("no finite service return")
        cmd = tuple(None if m == 0 else (int(adj[p,m])%width,int(adj[p,m])//width)
                    for p,m in zip(pos,chosen))
        debits = exact_price(starts,cmd,network,law)
        if sum(debits.values()) != bill or bill > cap:
            raise ArithmeticError("fleet commitment disagrees with exact repricing")
        checkpoint()
        return Decision(cmd,debits,best,price,len(offers),len(offers),reserve)
    except (ArithmeticError,ValueError,RuntimeError,TimeoutError) as error:
        hover = (None,)*len(starts)
        return Decision(hover,exact_price(starts,hover,network,law),0.,0.,0,0,reserve,True,str(error))

