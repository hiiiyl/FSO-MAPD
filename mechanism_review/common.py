from trc.io import *
from collections import defaultdict, Counter
from itertools import product,combinations,permutations
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import NormalDist
BASE=ROOT/'mechanism_review'
OUT=BASE/'runs'
OLDROOT=Path(os.environ.get('FSO_PREVIOUS',ROOT.parent/'FSO-TRC'/'trc_runs'))
OLD=OLDROOT/'9cd7673e7d0526293ba51048a29773d8f2c586c049b0902108c2c935fa7d9d0a'
AUD=OUT/'A'
MAPS=['M0','M1','M2','M3']
LOADS=['1.00','1.20']
STAR=3.6977777777777776*.125
SEED=20261222
def mean(xs):
    return float(np.mean(xs)) if len(xs) else None
def prop(a,b):
    return float(a/b) if b else None
def md(path,text):atomic(path,(text.strip()+'\n').encode())
def hashfile(file):return sha(file.read_bytes())
@lru_cache(None)
def weights(shape,seed=SEED):
    m,n=shape
    idx=np.random.default_rng(seed).integers(n,size=(20000,m,n))
    return np.stack([(idx==k).sum(2) for k in range(n)],2).astype(float)/(m*n)
def inference(x,y=None,sign=1,fam=1,seed=SEED):
    """sign=1 for x-y, sign=-1 for y-x. All paired load averaging precedes this step."""
    x=np.asarray(x,float)
    assert x.ndim==2 and np.isfinite(x).all()
    if y is not None:
        y=np.asarray(y,float)
        assert y.shape==x.shape and np.isfinite(y).all()
    diff=sign*(x-y if y is not None else x)
    flat=diff.flatten()
    w=weights(x.shape,seed).reshape(20000,-1)
    draws=w@flat
    alpha=.025/fam
    lo,hi,lf,hf=np.quantile(draws,[.025,.975,alpha,1-alpha])
    result=dict(blocks=len(flat),delta=diff.mean(),lo95=lo,hi95=hi,confidence=1-2*alpha,loFamily=lf,hiFamily=hf,
          wins=(flat>1e-10).sum(),ties=(np.abs(flat)<=1e-10).sum(),losses=(flat< -1e-10).sum(),
          worst=flat.min(),best=flat.max(),median=np.median(flat))
    if y is not None:
        result.update(focus=x.mean(),control=y.mean(),ratio=prop(x.mean(),y.mean()),sign=sign)
        if np.all(y>0):
            rl,rh,rfl,rfh=np.quantile((w@x.ravel())/(w@y.ravel()),[.025,.975,alpha,1-alpha])
            result.update(ratio_lo=rl,ratio_hi=rh,ratio_loFamily=rfl,ratio_hiFamily=rfh)
    return result

def strata(diff,maps=MAPS):
    return {m:mean(v) for m,v in zip(maps,diff,strict=True)}

def digest_tree(files,folder=ROOT):
    return {f.relative_to(folder).as_posix():hashfile(f) for f in sorted(files)}
