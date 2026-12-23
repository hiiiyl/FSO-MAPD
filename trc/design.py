from .scenarios import make

CELLS={'E1':['0.60','0.80','1.00','1.20','1.40']}

def levels(s,star):
    return {k:star*(float(k) if s=='E1' else .8 if s=='E4' else 1.) for k in CELLS[s]}

def cases(ns,s,m,rep,star):
    return dict(make(ns,s,m,rep,levels(s,star)))
