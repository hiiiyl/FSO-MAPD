from experiments import *
from dataclasses import replace
if __name__=='__main__':
    with open('timing.jsonl','x') as f:
        for n in (48,64,96):
            for c in [-1,0,1,2,3]:
                seed=51400000+100*n+c
                h=8 if c<0 else 60
                t=s.MissionTape(replace(s.design_case(n,h,c%4,c%4),delay=0,loss=0.),seed)
                r=evaluate(t,seed,'opt')
                assert not r['collision'] and not r['charged'] and not r['fallbacks']
                if c>=0:print(json.dumps(dict(n=n,c=c,seed=seed,ms=r['latency_ms'])),file=f,flush=True)
