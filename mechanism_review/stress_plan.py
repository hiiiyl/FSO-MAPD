"""Use the designated STRESS prefix accepted by the immutable scenario generator."""
from . import trial_plan
from .trial_plan import tapes

def setup(key):
    assert key in ('X01','L01','S01')
    p=trial_plan.setup(key)
    p['ns']='STRESS-'+p['ns']
    p['other'].append('trial_plan')
    return p
