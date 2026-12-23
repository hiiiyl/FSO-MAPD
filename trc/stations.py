"""FCFS at a service disk. Each entrant continues to reserve its actual occupied cell."""
from collections import defaultdict
from .scenarios import SERVICE

class Berths:
    def __init__(self, service=SERVICE):
        self.length=service
        self.queues=defaultdict(list)
        self.busy={}
        self.hold=set()
        self.arrivals={}
        self.events=[]
        self.busy_ticks=0
        self.wait_ticks=0
        self.blocked=0
        self.per_site=defaultdict(int)

    def advance(self, demand, a, b, t):
        # Motion and all hold outcomes have already passed the robust geometry test.
        done=set()
        for i in self.hold:
            assert a[i]==b[i]
        waiting=sum(map(len,self.queues.values()))
        self.wait_ticks+=waiting
        occupied=[]
        for pt,(i,until) in list(self.busy.items()):
            occupied.append((pt,i))
            self.busy_ticks+=1
            self.per_site[pt]+=1
            if t==until:
                done.add(i)
                self.hold.remove(i)
                del self.busy[pt]
        blocked=0
        for i,k in sorted(demand.assignments.items()):
            if i in done or i in self.hold:
                continue
            pt=demand.descriptions[k].point
            dx,dy=b[i][0]-pt[0],b[i][1]-pt[1]
            if dx*dx+dy*dy<=1:
                self.queues[pt].append(i)
                self.hold.add(i)
                self.arrivals[i]=t
            elif max(abs(dx),abs(dy))<=2 and a[i]==b[i] and pt in self.busy:
                blocked+=1
        self.blocked+=blocked
        for pt,q in self.queues.items():
            if q and pt not in self.busy:
                i=q.pop(0)
                self.busy[pt]=(i,t+self.length)
                self.events.append((demand.assignments[i],i,pt,self.arrivals.pop(i),t,t+self.length))
        assert len(self.hold)==len(self.busy)+sum(map(len,self.queues.values()))
        # Keep queued jobs committed without firing the legacy radius-one transition.
        # Updating blocked records in place preserves the original assignment order.
        before=demand.assignments
        demand.assignments={i:k for i,k in before.items() if i not in self.hold}
        for i in self.hold:
            demand.pool.active[before[i]].path_length+=((a[i][0]-b[i][0])**2+(a[i][1]-b[i][1])**2)**.5
        demand.advance(a,b,t)
        active=demand.assignments
        demand.assignments={i:(k if i in self.hold else active[i]) for i,k in before.items() if i in self.hold or i in active}
        assert all(demand.assignments.get(i)!=before[i] for i in done)
        return occupied, waiting, blocked
