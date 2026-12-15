"""Reconstruct every committed interval and released delivery from the compact result shards."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

from district import ROOT, ServiceDemand, WaveTape
from reference import track

from verification import geometry, trace


def verify_row(row, tape):
    n, steps = tape.d.n, tape.d.steps
    if tape.digest != row["tape"] or row["cycles"] != len(row["commands"]):
        raise ValueError("tape or schedule mismatch")
    demand = ServiceDemand(tape)
    starts = obs = tape.starts
    arrivals = {}
    frames = []
    hsh = hashlib.sha256()
    all_pairs = list(combinations(range(n), 2))
    width = tape.net.mask.shape[1]
    absorbed = None
    certified = row["charged"] is not None
    if any(int(t) < 0 or int(t) >= row["cycles"] for t in row["bills"]):
        raise ValueError("bill outside execution")
    if certified and len(row["balances"]) != row["cycles"]:
        raise ValueError("missing absolute-time balance")
    for t, codes in enumerate(row["commands"]):
        if len(codes) != n or any(c < -1 or c >= tape.net.mask.size for c in codes):
            raise ValueError("invalid archived command")
        if t in arrivals:
            obs = arrivals.pop(t)
        demand.announce(t)
        demand.dispatch(obs, t)
        cmd = tuple(None if k == -1 else (k % width, k//width) for k in codes)
        nominal = tuple(track(tape.net, p, q) for p, q in zip(starts, cmd))
        ends = tuple(q if f else p for p,q,f in zip(starts, nominal, tape.flags[t]))
        hits = []
        for i, j in all_pairs:
            x,y = starts[i]
            u,v = starts[j]
            if max(abs(x-u),abs(y-v)) <= 2 and geometry(x-u,y-v,ends[i][0]-x,
                    ends[i][1]-y,ends[j][0]-u,ends[j][1]-v)[1]:
                hits.append([i,j])
        bill = row["bills"].get(str(t), [])
        accounting = [((i,j),amount) for i,j,amount in bill]
        hsh.update(json.dumps([cmd,sorted(accounting),ends],separators=(",",":")).encode())
        if certified:
            frames.append(dict(t=t,starts=starts,cmd=cmd,ends=ends,conflicts=hits,
                               debits=bill,balance=row["balances"][t]))
        if hits:
            absorbed=t
            if t+1 != row["cycles"]:
                raise ValueError("continued after collision")
            break
        demand.advance(starts, ends, t+1)
        starts=ends
        if tape.link[t] is not None:
            arrivals[tape.link[t]]=ends
    if (absorbed != row["contact_tick"] or int(absorbed is not None) != row["collision"]
            or (absorbed is None and row["cycles"] != steps) or hsh.hexdigest() != row["decisions"]):
        raise ValueError("execution digest, contact or terminal condition mismatch")
    counts=[len(b) for b in tape.arrivals]
    finished = demand.finished
    released=sum(counts)
    reward=sum((1.+.1*(pr-1))*(1.-(end-start)/(2*steps)) for end,start,pr,_ in finished)
    # Discrete area identity: each release contributes its remaining scheduled ticks;
    # each completed order removes the suffix starting on its completion interval.
    backlog=sum((steps-t)*k for t,k in enumerate(counts))-sum(steps-t+1 for t,_,_,_ in finished)
    if ([list(e) for e in finished] != row["finishes"] or counts != row["release_counts"]
            or row["waves"]!=sum(bool(k) for k in counts) or row["completed"]!=len(finished)
            or row["released"]!=released or row["backlog_ticks"]!=backlog
            or row["completion_rate"]!=len(finished)/released or row["throughput"]!=len(finished)/steps
            or abs(reward-row["mission_return"])>1.e-9
            or any(distance <= 0 for _,_,_,distance in finished)):
        raise ValueError("service replay mismatch")
    if not certified:
        return 0,0
    checks, positive, contacts = trace(dict(row, trace=frames), tape)
    if (row["true_debit"]!=row["charged"] or row["charged"]!=tape.d.budget-row["remaining"]
            or row["positive_events"]!=positive or row["ledger_violations"] or row["audit_underprices"]
            or (row["arm"]=="zero" and row["charged"])):
        raise ValueError("exact certificate or zero-debit contract mismatch")
    return checks,positive
