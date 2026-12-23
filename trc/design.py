from .scenarios import *
from .io import sha,enc
REPS=dict(E1=16,E2=10,E3=10,E4=8)
CELLS={'E1':['0.60','0.80','1.00','1.20','1.40'],'E2':['U','S','D'],'E3':['normal','cross'],'E4':['original','limited']}
ARMS={'E1':['Fleet','Budget64','ALNS','FLocal'],'E2':['Fleet','FIndependent','FRegion','FLocal','Budget64'],
      'E3':['Fleet','Fleet-M','Fleet-I','Fleet-no_next','FLocal','FLocal-no_next'],'E4':['Fleet','Budget64','FLocal']}
def arms(s):
    return ARMS[s]+(['FDeadline'] if s=='E2' else [])

def split(a):
    p,_,mo=a.partition('-')
    return p,mo or 'J'

def levels(s,star):
    return {k:star*(float(k) if s=='E1' else .8 if s=='E4' else 1.) for k in CELLS[s]}

def cases(ns,s,m,rep,star):
    return dict(make(ns,s,m,rep,levels(s,star)))

def sim_sources():
    files=[ROOT/'trc'/(k+'.py') for k in ('__init__','io','scenarios','design','engine','metrics','observer','geometry_check','stations','runner')]
    files+=sorted((ROOT/'engine').rglob('*.py'))+sorted((ROOT/'simulator').rglob('*.py'))
    files+=[ROOT/'requirements.txt',ROOT/'engine/round3.json',ROOT/'engine/src/reference_manifest.json']
    return {str(f.relative_to(ROOT).as_posix()):sha(f.read_bytes()) for f in files}
