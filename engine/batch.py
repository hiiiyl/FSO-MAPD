"""Runtime setup and external dispatchers for the paper."""
import os, importlib

def start():
    import fast_distance,fast_routes
    fast_distance.install()
    fast_routes.install()
    if os.getenv('QUICK','1')!='0':
        import quick_bell
        quick_bell.install()
        if os.getenv('Q_VAC')=='1':
            import quick_motion
            quick_motion.install()
def alloc(name):
    if name == "Budget64":
        from alns64 import ALNS
        return ALNS
    if name in ("FLocal", "Fleet"):
        return getattr(importlib.import_module("city_policy"), name)
    raise KeyError(name)
