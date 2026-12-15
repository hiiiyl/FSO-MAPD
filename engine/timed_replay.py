"""Run from a staged engine after replaying batches A and B."""
import os,sys,json,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from time import perf_counter
os.environ.update(Q_VAC='1',QUICK='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import numpy as np
import batch,context_arms,confirm_run as cr,goal_lock
a='Fleet ALNS Budget64'.split()
b='flow mca pibt hindrance'.split()
order=a+b
def run(base,c,j,arm):
    if arm in a:
        return batch.task((base,c,j,[arm]))[0]
    return context_arms.task((base,c,j,'Fleet',[arm]))[0]

if __name__=='__main__':
    assert __debug__
    goal_lock.verify(3)
    context_arms.start()
    data=Path('results/round3_a.jsonl').read_bytes().splitlines()
    data+=Path('results/external_a.jsonl').read_bytes().splitlines()
    orig={(r['seed'],r['arm']):r for r in map(json.loads,data)}
    assert len(orig)==896
    raw=cr.p.s.simulate
    def capture(tape,*args,**kw):
        assert tape.d.delay==0
        r=raw(tape,*args,**kw)
        steps.extend(r['latency_ms'])
        return r
    rec=[]
    for arm in order:
        run(88000000,4,1,arm)
    print("Warm-up complete",flush=True)
    for c,j in enumerate([1,2,3,4,5,6,8,15]):
        i=c%7
        for arm in order[i:]+order[:i]:
            steps=[]
            with patch.object(cr.p.s,'simulate',capture):
                r=run(97000000,c,j,arm)
            seed=r['seed']
            assert len(steps)==r['h'] and min(steps)>0
            for key,v in orig[seed,arm].items():
                if key!='latency':assert r[key]==v,(key,seed,arm,r[key],v)
            rec.append({'row':r,'ms':steps})
        print("Matched",c+1,"of 8 missions",flush=True)
    result={'os':platform.system(),'python':platform.python_version(),'processor':platform.processor(),'traces':rec}
    Path('results/serial.json').write_text(json.dumps(result),encoding='utf8')
    for arm in order:
        x=np.concatenate([r['ms'] for r in rec if r['row']['arm']==arm])
        print(arm,len(x),np.mean(x),np.percentile(x,[50,95,100]))
