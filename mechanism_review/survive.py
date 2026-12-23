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
