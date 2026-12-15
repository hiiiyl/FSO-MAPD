"""Branch-conditional pickup access and service availability in the terminal estimate."""
import numpy as np
from numba import njit
from repair import recourse,SCALE
from rematching import rematch,exit_delay

@njit(cache=True)
def rollout(first,risk,pos0,adj,codes,width,dist,center,cells,route,pressure,masses,
            speeds,jobs0,state0,goals0,drops0,release,priorities,flags,weights,
            tick,remaining,period,renewal):
    horizon = tick+remaining
    n,samples,depth = flags.shape
    total = np.zeros(n)
    survived = 0.
    for s in range(samples):
        pos,jobs,state = pos0.copy(),jobs0.copy(),state0.copy()
        goals,drops,priority = goals0[s].copy(),drops0[s].copy(),priorities[s]
        earned = np.zeros(n)
        alive = True
        for h in range(depth):
            if h == 0:
                action = first
            else:
                rematch(jobs,state,goals,drops,release,priority,pos,tick+h,dist,cells)
                action,_ = recourse.moves(pos,jobs,goals,drops,priority,adj,codes,width,
                                   dist,center,route,pressure,masses,0,tick+h,2)
            if h == 0 and risk:
                for i in range(n):
                    for k in range(i):
                        dx,dy = pos[i]%width-pos[k]%width,pos[i]//width-pos[k]//width
                        if abs(dx)<=2 and abs(dy)<=2:
                            bit = 2*int(flags[i,s,h])+int(flags[k,s,h])
                            if codes[dx+2,dy+2,action[i],action[k]] & (1<<bit):
                                alive = False
                                break
                    if not alive:
                        break
            if not alive:
                break
            if h == 0:
                survived += weights[s]
            for i,j in enumerate(jobs):
                if flags[i,s,h]:
                    pos[i] = adj[pos[i],action[i]]
                if j >= 0 and dist[goals[j],pos[i]] == 0:
                    if drops[j] >= 0:
                        goals[j],drops[j] = drops[j],-1
                    else:
                        earned[i] += recourse.service_value(priority[j],tick+h+1-release[j],horizon)
                        jobs[i],state[j] = -1,3
        if alive and remaining > depth:
            clock,left = tick+depth,remaining-depth
            rematch(jobs,state,goals,drops,release,priority,pos,clock,dist,cells)
            for i,j in enumerate(jobs):
                if j < 0:
                    wait = period-clock%period
                    earned[i] += 1.05*renewal*max(0.,left-wait-1./renewal)
                    continue
                g = goals[j]
                eta = max(1.,(.72*dist[g,pos[i]]+.28*route[g,pos[i]] +
                              exit_delay(i,pos,g,adj,dist,codes,width))/speeds[i])
                if drops[j] >= 0:
                    # Forecast the loaded leg and the delay before a public pickup
                    # approach becomes available. Multiple vehicles sharing a service
                    # disk are expected to queue. Distinct pickup and drop clocks
                    # are retained when the predicted path is still at its origin.
                    queue=0.
                    for k,l in enumerate(jobs):
                        if i!=k and l>=0 and goals[l]==g:
                            if dist[g,pos[k]]<=dist[g,pos[i]]:
                                queue+=1
                    eta += .9*queue + max(1.,(.55*dist[drops[j],cells[g]]
                                      +.45*route[drops[j],cells[g]]-.7)/speeds[i])
                credit = recourse.service_value(priority[j],clock-release[j]+eta,horizon)
                delivery_chance=max(0.,min(1.,(left-eta+2.)/3.))
                # The first delivery of an already-issued job has known service
                # value. Discount its availability by transit time under a
                # finite planning window before counting expected renewal service.
                earned[i] += delivery_chance*credit*(.65+.35*np.exp(-eta/8.))
                earned[i] += 1.05*renewal*max(0.,left-eta)
        total += weights[s]*earned
    return (1.-risk/SCALE)*total/survived if survived else np.zeros(n)
