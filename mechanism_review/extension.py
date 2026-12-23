"""Empirical-credit experiments, transfer layouts, station constraints and long horizons."""
from .common import *
from . import trial_plan
from .external import environment_maps
from .integrate import context as integrated
from contextlib import contextmanager
from unittest.mock import patch
from . import external

FOCUS='SlotWide@Chain'
def tapes(p):
    s=dict(p,key=p['key'][:-1]+'1')
    yield from trial_plan.tapes(s)

@contextmanager
def context(r):
    with environment_maps():
        if r['steps']>1000:
            with patch.object(external.orders.MissionDesign,'case',external.long_case),integrated(r):yield
        else:
            with integrated(r):yield
