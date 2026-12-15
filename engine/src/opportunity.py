"""Dispatch credit for long trips, computed from already released jobs only."""
from collections import Counter
from math import floor

from service_cost import CompletionAllocator, DeliveryDemand


class OpportunityAllocator(CompletionAllocator):
    def __init__(self,owner):
        super().__init__(owner)
        self.assigned=Counter()
        self.released=Counter()
        self.next_key=0
        self.work={}
        self.to_drop={}

    def observe(self):
        net=self.owner.inputs.net
        height,width=net.mask.shape
        while self.next_key in self.owner.descriptions:
            job=self.owner.descriptions[self.next_key]
            p,d=job.point,job.drop
            if (p,d) not in self.work:
                if d not in self.to_drop:
                    self.to_drop[d]=net.distances_to(d)
                field=self.to_drop[d]
                x,y=p
                self.work[p,d]=min(int(field[b,a]) for a,b in
                    ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
                    if 0<=a<width and 0<=b<height and not net.mask[b,a])
            self.released[self.work[p,d]]+=1
            self.next_key+=2

    def length(self,k):
        job=self.owner.descriptions[k]
        return self.work[job.point,job.drop]

    def quota(self,idle,pending):
        self.observe()
        population=sum(self.released.values())
        threshold_rank=(3*population+3)//4
        cumulative=0
        for threshold,count in sorted(self.released.items()):
            cumulative+=count
            if cumulative>=threshold_rank:
                break
        eligible={k:p for k,p in pending.items() if self.length(k)>=threshold}
        share=sum(n for length,n in self.released.items() if length>=threshold)/population
        active=sum(self.assigned.values())
        assigned_long=sum(n for length,n in self.assigned.items() if length>=threshold)
        slots=min(len(idle),len(pending))
        needed=max(0,min(slots,len(eligible),floor((active+slots)*share+.5)-assigned_long))
        return eligible,needed

    def allocate(self,buildings,positions,idle,pending):
        if not idle or not pending:
            return []
        eligible,needed=self.quota(idle,pending)
        chosen=[]
        if needed:
            # Oldest eligible jobs receive the quota slots. Matching chooses their vehicles.
            ordered=sorted(eligible,key=lambda k:(self.owner.descriptions[k].release,k))
            subset={k:eligible[k] for k in ordered[:needed]}
            chosen=super().allocate(buildings,positions,idle,subset)
        used_agents={i for i,k in chosen}
        used_jobs={k for i,k in chosen}
        remaining=super().allocate(buildings,positions,[i for i in idle if i not in used_agents],
                                   {k:v for k,v in pending.items() if k not in used_jobs})
        result=chosen+remaining
        self.assigned.update(self.length(k) for _,k in result)
        return result

class OpportunityDemand(DeliveryDemand):
    def __init__(self,tape):
        super().__init__(tape)
        self.allocator=OpportunityAllocator(self)
