"""Fixed second confirmation and out-of-domain designs. Specify all before running."""
from .common import *
from . import external,panels

MAIN='Drop@Gate Duplicate@Gate Unpriced@Gate FlowQuota@Gate Budget64@J FLocal@J'.split()
CORE='Dispatch@Gate'


def tapes(p):
    if p['key']=='T01':yield from panels.tapes(p)
    elif p['key']=='S01':
        for rep in range(p['reps']):
            for m in p['maps']:
                r=panels.cases(p['ns'],'E1',m,rep,STAR)['0.80']
                for name in p['levels']:
                    yield external.modify(r,name),p['arms']
    else:yield from external.tapes(p)
