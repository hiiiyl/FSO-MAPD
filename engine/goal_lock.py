"""Pin a complete study before creating fresh validation data."""
from pathlib import Path
import hashlib,json,datetime,sys,subprocess,os,argparse
import analysis
H=Path(__file__).resolve().parent
R=H/'results'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def entry(k):
    return H/('round%d.json'%k)
def make(k,policy,base):
    analysis.verify()
    assert not entry(k).exists() and base>=90000000 and base%1000000==0
    prior=set()
    for i in range(1,k):
        prior.update(json.loads(entry(i).read_bytes())['starts'])
    starts=[base,base+1000000,base+2000000]
    assert not set(starts)&prior
    names=['batch.py','city.py','confirm_run.py','context_arms.py','frontier.py','counterfactual.py','initial.py','city_policy.py','control.py',
       'alns64.py','local.py','traffic_choice.py','affect.py','trial.py','renew.py','select_policy.py','recovery.py',
       'option_fast.py','paper_motion.py','experiment.py','maps.py','analysis.py','fast_routes.py','fast_distance.py',
       'fast_mca.py','quick_bell.py','quick_motion.py','gate_inputs.py','rebuild_inputs.py','lock.csv','lock.md',
       'protocol.md','src/reference_manifest.json','goal_lock.py','metrics.py']
    names+=sorted(p.relative_to(H).as_posix() for p in H.glob('src/*.py'))
    manifest={f:sha(H/f) for f in names}
    assert not list(R.glob('round%d_*.jsonl'%k))
    job=dict(round=k,stamp=datetime.datetime.now().astimezone().isoformat(),policy=policy,starts=starts,
            primary=[policy,'ALNS','Budget64'],controls=['flow','mca','pibt','hindrance','no_next','no_search','I'],
            mechanism=['FIndependent','FCurrent','FNow','FStatic','FRegion','FTransfer','FDeadline','FGuard','FLocal','FLaunch','FRenew'],alpha=.05/(k*(k+1)),
            minimum=.05,both_batches_positive=True,files=manifest)
    entry(k).write_text(json.dumps(job,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(entry(k).name,sha(entry(k)))
def verify(k):
    lock=json.loads(entry(k).read_bytes())
    assert lock['round']==k
    analysis.verify()
    for name,h in lock['files'].items():
        if sha(H/name)!=h:raise ValueError('Changed source: '+name)
    return lock
def run(k,stage,jobs):
    l=verify(k)
    a,b,c=l['starts']
    prefix='round%d_'%k
    env=dict(os.environ,Q_VAC='1',QUICK='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    def call(*seq):
        cmd=[sys.executable,'-B',*map(str,seq)]
        print(' '.join(cmd),flush=True)
        subprocess.run(cmd,env=env,cwd=H,check=True)
    if stage in ('primary','all'):
        call('gate_inputs.py','--base',a,b,c,'--dest','results/'+prefix+'inputs.jsonl')
        for letter,base in [('a',a),('b',b)]:
            call('batch.py',prefix+letter,*l['primary'],'--base',base,'--jobs',jobs)
    if stage in ('mechanism','all'):
        call('batch.py',prefix+'ablation',l['policy'],*l['mechanism'],'--base',c,'--jobs',jobs)
    if stage in ('controls','all'):
        call('context_arms.py',prefix+'literature',*l['controls'],'--policy',l['policy'],'--base',c,'--jobs',jobs)
    verify(k)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['lock','primary','mechanism','controls','all','verify'])
    p.add_argument('k',type=int)
    p.add_argument('--jobs',type=int,default=12)
    p.add_argument('--policy',default='Fleet')
    p.add_argument('--base',type=int)
    opts=p.parse_args()
    if opts.step=='lock':make(opts.k,opts.policy,opts.base)
    elif opts.step=='verify':verify(opts.k)
    else:run(opts.k,opts.step,opts.jobs)
