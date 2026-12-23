from .common import *
from trc.design import cases

def tapes(p):
    for rep in range(p['reps']):
        for m in p['maps']:
            rows=cases(p['ns'],'E1',m,rep,STAR)
            for key in p['levels']:
                arms=p['arms']
                yield rows[key],arms
