"""Canonical encodings and fail-closed file checks."""
import csv, gzip, hashlib, json, os, subprocess, sys, time, platform, ctypes
from pathlib import Path
from . import ROOT, RUNS, threads
import numpy as np

def cast(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))

def enc(x):
    return json.dumps(x, default=cast, sort_keys=True, allow_nan=False, ensure_ascii=False,
                      separators=(',',':')).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp-'+str(os.getpid()))
    tmp.write_bytes(data)
    tmp.replace(path)

def put(path, obj):
    b = enc(obj)
    if path.suffix=='.gz':
        b = gzip.compress(b, 2, mtime=0)
    else:
        b = json.dumps(obj, default=cast, allow_nan=False, indent=2,ensure_ascii=False).encode()
    atomic(path,b)
    return sha(b)

def get(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix=='.gz' else b)

def table(path, rows, cols=None):
    import io
    rows=list(rows)
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,cols or list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    atomic(path,f.getvalue().encode())

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def peak_mb():
    if os.name!='nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('rest',ctypes.c_size_t*7)]
    v=Counters()
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(v),ctypes.sizeof(v))
    return v.peak/2**20
