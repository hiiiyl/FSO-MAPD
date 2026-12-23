"""Paired checks from synthetic mission records. Run via python reproduce_trc.py."""
from pathlib import Path
import csv,collections,numpy as np
import sys
r=Path(sys.argv[1])/'evidence'/'results'
def rows(f): return list(csv.DictReader(open(r/(f+'.csv'),encoding='utf-8-sig',newline='')))
def save(f,ls):
 with open(f+'.csv','w',encoding='utf8',newline='') as out:
  wr=csv.DictWriter(out,ls[0]);wr.writeheader();wr.writerows(ls)
inputs=[f"M{m}_{j}_{load}" for m in range(4) for j in range(16) for load in ('1.00','1.20')]
d={}
loaded={}
for p in ['C01','T01','T02','R01','W01']:
 data=rows('Q1_'+p)
 if p=='T02': data+=rows('P1Q')
 out={}
 for q in data:
  assert q['verified']=='1' and int(q['steps'])==720
  assert abs((float(q['first_B'])+float(q['second_B']))/2-float(q['B']))<1e-9
  assert int(q['q_in'])+int(q['arrived'])-int(q['done'])==int(q['q_out'])
  for c in '123':
   assert abs(int(q['p'+c+'_done'])/int(q['p'+c+'_n'])-float(q['p'+c+'_rate']))<1e-9
  out.setdefault(q['arm'],{})[q['input_id']]=q
 for i in inputs:
  assert len({q[i]['input_sha'] for q in out.values()})==1
 assert len(data)==128*len(out)
 d[p]=out
 print(p,len(data),[(a,len([z for z in vals.values() if z.get('origin')=='rerun'])) for a,vals in out.items()][:12])
for v in ['warm_B','warm_done','warm_arrived','q_in','warm_q_out','warm_q_in']:
 assert all(abs(float(d['W01'][w['a']][w['input_id']][v])-float(d['W01'][w['b']][w['input_id']][v]))<1e-9 for w in rows('prefixes'))
assert len({(x['a'],x['b'],x['input_id']) for x in rows('prefixes')})==512
print('W01 prefix checks pass')
pv=rows('../pivotal')
old={q['id']for q in pv if q['version']=='Q1'}
for a in ('TravelRival@Chain','Rival@Gate'):
 ids={v['id']for v in d['R01'][a].values() if v['origin']=='rerun'}
 print('pivotal',a,len(ids),ids-old)
 for version in ['frozen','Q1']:
  sub=[q for q in pv if q['arm']==a and (q['version']==version if q['id'] in ids else q['version']=='frozen')]
  print(version,len(sub),sum(float(q['penalty'])>1e-8 for q in sub),sum(int(q['changed'])for q in sub),sum(float(q['saved'])>1e-8 for q in sub),sum((float(q['saved'])>1e-8)!=bool(int(q['changed']))for q in sub))
print('max t all',max(int(q['t'])for q in pv))
sta=rows('../trace/T02/stage')+[z for z in rows('stage_new') if z['panel']=='T02' and z['label'] in ('P1Q','Q1')]
stages={(z['id'],z['priority']):z for z in sta}
for a,zz in d['T02'].items():
 for i,q in zz.items():
  st=[stages[q['id'],c]for c in '123']
  assert abs(sum(float(v['B'])for v in st)-float(q['B']))<1e-8
  assert sum(float(v['unfinished'])for v in st)==float(q['all_q_out'])
  assert max(float(v['oldest'])for v in st)==float(q['oldest'])
  for c,z in zip('123',st):
   assert int(z['released'])==int(q['p'+c+'_n'])
   assert int(z['released'])-int(z['unfinished'])==int(q['p'+c+'_done'])
   q['B'+c]=float(z['B']);q['over'+c]=int(z['over']);q['old_fraction'+c]=int(z['over'])/int(z['early'])
  for k in ('waiting','empty','loaded','over','early'):
   q[k]=sum(int(z[k]) for z in st)
  assert q['over']==q['waiting']+q['empty']+q['loaded']
  q['old_fraction']=q['over']/q['early'];q['any_old']=int(q['over']!=0)
for x in rows('tail_integer'):
 zz=d['T02'][x['arm']].values()
 for k,v in x.items():
  if k=='arm':continue
  if k=='missions': val=len(zz)
  elif k=='max_age':val=max(int(q['oldest']) for q in zz)
  elif k=='median_age':val=np.median([int(q['oldest'])for q in zz])
  elif k in ('early','unfinished','waiting','empty','loaded','over','any_old'):
   val=sum(int(q[k if k!='unfinished' else 'all_q_out']) for q in zz)
  else:val=np.mean([float(q[k]) for q in zz])
  assert abs(float(v)-val)<1e-8,(k,v,val)
print('all tail OK')
for x in rows('classes_integer'):
 zz=[stages[q['id'],x['priority']]for q in d['T02'][x['arm']].values()]
 for k in ['released','eligible90','early','unfinished','waiting','empty','loaded','over','B','oldest']:
  val=sum(float(q[k]) for q in zz)/(len(zz) if k in ('B','oldest') else 1)
  assert abs(float(x[k])-val)<1e-8
print('all classes OK')
sel=np.random.default_rng(20261222).integers(16,size=(20000,4,16))+16*np.arange(4)[None,:,None]
w=np.zeros((20000,64));np.add.at(w,(np.arange(20000)[:,None],sel.reshape(20000,64)),1/64)
def compare(p,a,b,k='B',kk=1,sgn=-1,scale=1):
 l,r=[np.array([float(d[p][arm][i][k])for i in inputs])*scale for arm in (a,b)]
 c=(sgn*(l-r)).reshape(4,16,2).mean(1)
 x,y=[v.reshape(64,2).mean(1)for v in (l,r)]
 dif=sgn*(x-y)
 draws=w@dif;z=.025/kk
 lo,hi,lf,hf,la,ha=np.quantile(draws,[.025,.975,z,1-z,.025/21,1-.025/21])
 if np.all(y>0):
  pl,ph=np.quantile(100*(1-(w@x)/(w@y)),[z,1-z])
 else:pl=ph=None
 return dict(panel=p,a=a,b=b,k=k,focus=x.mean(),control=y.mean(),delta=dif.mean(),lo95=lo,hi95=hi,loFamily=lf,hiFamily=hf,lo21=la,hi21=ha,wins=(dif>1e-10).sum(),ties=(np.abs(dif)<=1e-10).sum(),losses=(dif< -1e-10).sum(),pct=100*(1-x.mean()/y.mean()) if y.mean()else None,pct_lo=pl,pct_hi=ph,mincell=c.min(),maxcell=c.max(),minmap=c.mean(1).min(),maxmap=c.mean(1).max(),minblock=dif.min())
def pprint(x): print(x['panel'],x['a'],x['b'],x['k'],*[round(x[k],4) for k in ('delta','loFamily','hiFamily','lo21','mincell','maxcell')])
mains=[]
for z in rows('main_Q1'):
 x=compare(z['panel'],z['method'],z['control_arm'],kk=int(z['K']))
 for k in ('delta','focus','control','lo95','hi95','loFamily','hiFamily','wins','ties','losses','pct','pct_lo','pct_hi'):
  assert abs(x[k]-float(z[k]))<1e-9,(z['panel'],k,x[k],z[k])
 mains.append(x);pprint(x)
save('mains',mains)
effects=[]
for z in rows('paired_integer'):
 x=compare('T02',z['method'],z['control'],z['metric'],sgn=float(z['sign']),scale=float(z['scale']))
 for kk,k in [('delta','improvement'),('focus','focus_scaled'),('control','control_scaled'),('lo95','low95'),('hi95','high95'),('wins','wins'),('ties','ties'),('losses','losses')]:
  assert abs(x[kk]-float(z[k]))<1e-8,(x['b'],x['k'],kk,x[kk],z[k])
 effects.append(x)
save('T02',effects)
print('all paired_integer OK',len(effects))

assert len(mains)==21 and len(effects)==416
assert min(a['lo21'] for a in mains)>0
print('Sensitivity analysis, smallest lower bound over 21 contrasts',min(a['lo21'] for a in mains))
ids={v['id'] for a in ('TravelRival@Chain','Rival@Gate') for v in d['R01'][a].values() if v['origin']=='rerun'}
z=[q for q in pv if q['arm'] in ('TravelRival@Chain','Rival@Gate') and q['version']==('Q1' if q['id'] in ids else 'frozen')]
assert len(z)==45888 and len({(q['id'],q['t']) for q in z})==len(z)
assert sum(float(q['penalty'])>1e-8 for q in z)==45494
assert sum(int(q['changed']) for q in z)==10727
assert all((float(q['saved'])>1e-8)==bool(int(q['changed'])) for q in z)
print('R01 decision check passed')
