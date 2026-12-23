"""Train only on DEV post-dispatch risk sets. No endpoint or future label is an online feature."""
from .common import *
from scipy.special import expit
from scipy.optimize import minimize
from recourse import district_fields
from service_cost import service_fields
from trc.scenarios import build
S=OUT/'Survival'
FILE=BASE/'protocols'/'survival.json'
ORDER=['intercept','log_time','log_queue_per_vehicle','priority3','priority1','length_rel','qualifies','age','access','soon']
def features(p,ride,priority,age,threshold,walk,ends,due,n):
    # Features at the decision epoch. Fixed for all counterfactual subsets at that epoch.
    m=len(p)
    if len(ends):
        dist=walk[np.asarray(ends)[:,None],p]
        access=np.exp(-dist/8.)
        near=access.sum(0)
        soon=np.exp(-np.asarray(due)/15.)@access
    else:near=soon=np.zeros(m)
    return np.stack([np.ones(m),np.zeros(m),np.full(m,np.log1p(m/n)),priority==3,priority==1,
        np.minimum(2.,ride/max(1,threshold)),ride>=threshold,np.minimum(120,age)/60,
        np.log1p(near),np.log1p(soon)],1)
def survival(linear,times,beta):
    return expit(linear[None,:]+beta[1]*np.log(np.maximum(.25,times[:,None])/30.))
@lru_cache(None)
def coef():return np.array(get(FILE)['coefficients'])
def extract(r,z):
    tape=build(r)
    _,_,disk,_,_=district_fields(tape.net.mask.shape,tape.net.key,tape.waves.sites)
    _,entry,_=service_fields(tape.net.mask.shape,tape.net.key,tape.waves.sites)
    walk=disk[:,entry].min(2).T.astype(float)
    h=r['steps']
    pos=np.array([x+y*60 for x,y in r['starts']])
    a=np.array([[v if v is not None else h+1 for v in [o['assigned'],o['picked'],o['delivered']]] for o in z['orders']])
    req=np.array([o[1:5] for o in r['requests']],int)
    release,p,d,priority=req.T
    ride=walk[p,d]
    assert np.array_equal(ride,[o['length'] for o in z['orders']])
    vel=np.array([1.-tape.case.truth.threshold(i)/100 for i in range(r['n'])])
    fs=[];obs=[];ticks=[]
    for t,s in enumerate(z['steps']):
        if s['assigned'] and s['pending'] and t+7<h:
            known=release<=t
            # Include the pre-decision queue in the feature snapshot. Remove chosen jobs for labels only.
            pending=np.where(known & (a[:,0]>=t))[0]
            active=np.flatnonzero((a[:,0]<t) & (a[:,2]>t))
            busy=[z['orders'][u]['uav'] for u in active]
            pickup=a[active,1]>t
            dur=(disk[np.where(pickup,p[active],d[active]),pos[busy]]+ride[active]*pickup)/vel[busy]
            order=sorted(ride[known]);threshold=order[(3*len(order)+3)//4-1]
            X=features(p[pending],ride[pending],priority[pending],t-release[pending],threshold,walk,d[active],dur,r['n'])
            keep=(a[pending,0]>t) & ((pending+t)%4==0)
            for dt in [7,15,30,45,60,90]:
                if t+dt>=h:break
                y=X[keep].copy()
                y[:,1]=np.log(dt/30.)
                fs.append(y)
                obs.append(a[pending[keep],0]>=t+dt)
                ticks.append(np.full(len(y),dt))
        pos=np.asarray(s['ends'])
    return np.concatenate(fs),np.concatenate(obs).astype(float),np.concatenate(ticks)
def fit(X,y):
    def f(b):
        z=X@b
        return np.logaddexp(0.,z).sum()-y@z+.5*(b@b),X.T@(expit(z)-y)+b
    bounds=[(None,None)]*X.shape[1]
    bounds[1]=(None,0.)
    mod=minimize(f,np.zeros(len(bounds)),jac=True,method='L-BFGS-B',bounds=bounds,options=dict(ftol=1.e-12,maxiter=300))
    assert mod.success
    return mod.x
def main():
    D=OUT/'B01'
    chunks=[];folds=[];ids=[]
    for row in read(D/'per_episode.csv'):
        if row['arm']!='On@I':continue
        path=D/'episodes'/row['id']/'raw.json.gz'
        assert hashfile(path)==row['raw']
        chunk=extract(get(D/'inputs'/(row['input_id']+'.json.gz')),get(path))
        chunks.append(chunk)
        folds.append(np.full(len(chunk[0]),int(row['rep'])))
        ids.append([row['input_id'],row['input_sha'],row['raw']])
    X,y,dt=[np.concatenate(q) for q in zip(*chunks)]
    fold=np.concatenate(folds)
    preds=np.zeros(len(X));base=preds.copy()
    fits=[]
    for f in range(4):
        inside=fold!=f
        b=fit(X[inside],y[inside])
        fits.append(b)
        preds[~inside]=expit(X[~inside]@b)
        for h in np.unique(dt):
            base[~inside & (dt==h)]=mean(y[inside & (dt==h)])
    rows=[]
    for h in np.unique(dt).tolist()+['all']:
        keep=dt==h if h!='all' else np.ones(len(y),bool)
        rows.append(dict(h=h,n=int(keep.sum()),observed=mean(y[keep]),predicted=mean(preds[keep]),
               Brier=mean((preds[keep]-y[keep])**2),constant_time_only=mean((base[keep]-y[keep])**2)))
    table(S/'validation.csv',rows)
    table(S/'reliability.csv',[dict(bin=k,n=int(idx.sum()),forecast=mean(preds[idx]),frequency=mean(y[idx])) for k in range(10)
                                 for idx in [(preds*10).astype(int)==k]])
    b=fit(X,y)
    report=json.loads(enc(dict(fields=ORDER,coefficients=b,fold_coefficients=fits,source=ids,n=len(y),
        source_code=hashfile(BASE/'survive.py'),protocol=hashfile(D/'protocol.json'),OOF=rows)))
    if FILE.exists():assert np.allclose(get(FILE)['coefficients'],b,rtol=0,atol=1.e-6)
    else:put(FILE,report)
    print(b,rows[-1])
if __name__=='__main__':main()
