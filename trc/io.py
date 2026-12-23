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

def archive(name):
    with gzip.open(ROOT/'data'/(name+'.jsonl.gz')) as f:
        yield from map(json.loads,f)

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()

def peak_mb():
    if os.name!='nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('rest',ctypes.c_size_t*7)]
    v=Counters()
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(v),ctypes.sizeof(v))
    return v.peak/2**20

def environment():
    facts={'platform':platform.platform(),'machine':platform.processor(),'logical':os.cpu_count()}
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            facts['cpu']=winreg.QueryValueEx(k,'ProcessorNameString')[0]
        mem=(ctypes.c_ulonglong*8)()
        mem[0]=64
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        facts.update(ram_GiB=mem[1]/2**30, free_GiB=mem[2]/2**30)
    return dict(**facts, python=sys.version, executable=sys.executable,assertions=__debug__,
                version=git('rev-parse','HEAD'),diff=git('status','--short'),threads={k:os.getenv(k) for k in threads},
                packages=subprocess.check_output([sys.executable,'-m','pip','freeze']).decode().splitlines())

def progress(path, stage, n, total, fails, eta, resume):
    r=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),stage=stage,completed=n,planned=total,
           failures=fails,remaining_s=eta,resume=resume)
    with (path/'progress.jsonl').open('ab') as f:
        f.write(enc(r)+b'\n')
    print(r,flush=True)
