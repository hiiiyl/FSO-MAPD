"""Paired public demand and the common absorbing simulator's task interfaces."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from pathlib import Path
ROOT = V1 = Path(__file__).resolve().parent
from reference import FixedAllocator, Network, REFERENCE, SIM
from traffic import Case, Tape, Traffic, stream
from urban_lifelong_planning.target_pool import TargetRecord

MAPS = (9400,9401,9402,9403)


@dataclass(frozen=True)
class Design:
    n: int = 12
    steps: int = 12
    demand: str = "legacy"
    density: str = "dense"
    rate: float = .15   # external requests per UAV per tick on delivery workloads
    regime: str = "balanced"
    delay: int = 0
    loss: float = 0.
    budget: int = 200_000

    def case(self,seed):
        return Case(seed,self.n,steps=self.steps,density=self.density,regime=self.regime,
                    delay=self.delay,loss=self.loss,budget=self.budget)


@dataclass(frozen=True)
class Stop:
    key: int
    point: tuple
    release: int
    priority: int
    drop: tuple | None = None   # pickup stage when present


@dataclass(frozen=True)
class View:
    current: tuple
    pending: tuple
    demand: str
    rate: float
    remaining: int
    tick: int
    public_locations: tuple


@lru_cache(maxsize=4)
def map_mask(map_id):
    name=f"experiments/simulator/tapes/seed_{map_id}/tape.json"
    raw=(REFERENCE/name).read_bytes().replace(b"\r\n",b"\n")
    manifest=json.loads((V1.parent/"src/reference_manifest.json").read_bytes())
    digest=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if manifest["blobs"][name]!=digest:
        raise ValueError("urban map fingerprint mismatch")
    mask=np.asarray(json.loads(raw)["initial_state"]["building_mask"],dtype=bool)
    mask.flags.writeable=False
    return mask


class Inputs:
    def __init__(self,d,seed):
        self.d,self.case=d,d.case(seed)
        if d.demand=="legacy":
            self.old=Tape(self.case)
            self.net,self.starts,self.flags,self.link,self.map_id,self.digest=(
                self.old.network,self.old.starts,self.old.flags,self.old.delivery,
                self.old.map_id,self.old.digest)
            return
        if d.demand!="delivery" or not 0<d.rate<=1:
            raise ValueError("unknown delivery demand or rate")
        self.map_id=MAPS[seed%4]
        self.net=Network(map_mask(self.map_id))
        draw=stream(seed,"sa-demand")
        free=np.argwhere(~self.net.mask)
        count=(9 if d.density=="dense" else 24)*d.n
        for _ in range(200):
            y,x=free[draw.randrange(len(free))]
            queue=deque([(int(x),int(y))])
            seen=set(queue)
            region=[]
            while queue and len(region)<count:
                p=queue.popleft()
                region.append(p)
                neighbors=list(self.net.successors(p))
                draw.shuffle(neighbors)
                for q in neighbors:
                    if q not in seen:
                        queue.append(q)
                        seen.add(q)
            if len(region)==count:
                destinations={p:tuple(q for q in region if max(abs(q[0]-p[0]),abs(q[1]-p[1]))>=6)
                              for p in region}
                origins=tuple(p for p,options in destinations.items() if options)
                if origins:
                    break
        else:
            raise RuntimeError("insufficient connected area")
        self.starts=tuple(draw.sample(region,d.n))
        self.arrivals=[]
        for tick in range(d.steps):
            how_many=2*d.n if tick==0 else sum(draw.random()<d.rate for _ in range(d.n))
            batch=[]
            for _ in range(how_many):
                p=draw.choice(origins)
                q=draw.choice(destinations[p])
                batch.append((p,q,draw.randint(1,3)))
            self.arrivals.append(tuple(batch))
        exe,link=stream(seed,"execution"),stream(seed,"messages")
        self.flags=tuple(self.case.truth.draw(d.n,exe) for _ in range(d.steps))
        self.link=tuple(None if link.random()<d.loss else k+d.delay for k in range(1,d.steps+1))
        self.digest=hashlib.sha256(json.dumps([self.map_id,self.starts,self.arrivals,self.flags,self.link],
                                             separators=(",",":")).encode()).hexdigest()


class Demand:
    def __init__(self,inputs):
        self.inputs=inputs
        self.old=Traffic(inputs.old) if inputs.d.demand=="legacy" else None
        self.pool=self.old.pool if self.old else SimpleNamespace(active={},completed=[])
        self.assignments=self.old.assignments if self.old else {}
        self.allocator=FixedAllocator()
        self.descriptions={}
        self.finished=[]
        self.last_release=-1
        self.known_locations=[]

    def describe(self,record):
        k=record.target_id
        if self.old:
            return Stop(k,record.position,record.release_step,1+k%3)
        return self.descriptions[k]

    def announce(self,tick):
        if self.old or tick==self.last_release:
            return
        self.last_release=tick
        for p,q,priority in self.inputs.arrivals[tick]:
            k=2*sum(key%2==0 for key in self.descriptions)
            self.descriptions[k]=Stop(k,p,tick,priority,q)
            self.pool.active[k]=TargetRecord(k,p,tick)
            self.known_locations.extend((p,q))

    def dispatch(self,positions,tick):
        net=self.inputs.net
        if self.old:
            self.old.goals(net,positions,tick)
        else:
            pending={k:t.position for k,t in self.pool.active.items() if t.assigned_uav is None}
            idle=[i for i in range(len(positions)) if i not in self.assignments]
            for i,k in self.allocator.allocate(net.mask,positions,idle,pending):
                self.assignments[i]=k
                entry=self.pool.active[k]
                entry.assigned_uav,entry.assignment_step=i,tick
        current=tuple(self.describe(self.pool.active[self.assignments[i]]) if i in self.assignments else None
                      for i in range(len(positions)))
        pending=tuple(self.describe(t) for t in self.pool.active.values() if t.assigned_uav is None)
        if self.old:
            points=tuple(t.position for t in self.pool.active.values())
        else:
            points=tuple(self.known_locations[-4*len(positions):])
        return View(current,pending,self.inputs.d.demand,self.inputs.d.rate,
                    self.inputs.d.steps-tick,tick,points)

    def advance(self,starts,ends,tick):
        if self.old:
            prev=len(self.pool.completed)
            self.old.advance(starts,ends,tick)
            for t in self.pool.completed[prev:]:
                self.finished.append((tick,t.release_step,1+t.target_id%3,t.path_length))
            return
        for i,key in list(self.assignments.items()):
            rec=self.pool.active[key]
            a,b=starts[i],ends[i]
            rec.path_length+=((a[0]-b[0])**2+(a[1]-b[1])**2)**.5
            task=self.descriptions[key]
            if (b[0]-task.point[0])**2+(b[1]-task.point[1])**2>1:
                continue
            rec.completion_step=tick
            self.pool.completed.append(self.pool.active.pop(key))
            if task.drop is None:
                self.finished.append((tick,task.release,task.priority,rec.path_length))
                del self.assignments[i]
            else:
                k=key+1
                self.descriptions[k]=Stop(k,task.drop,task.release,task.priority)
                self.pool.active[k]=TargetRecord(k,task.drop,tick,assignment_step=tick,assigned_uav=i,
                                                 path_length=0.)
                self.assignments[i]=k
