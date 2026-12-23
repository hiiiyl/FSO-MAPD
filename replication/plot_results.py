"""Plot the numerical series for Figures 3–5. Run from the repository root."""
import csv
from types import SimpleNamespace
import numpy as np
import matplotlib as mpl
from pathlib import Path
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':9.7,'axes.titlesize':10.2,'axes.labelsize':9.9,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.size':0,'xtick.major.size':3,'axes.labelcolor':'#000000','text.color':'#000000','xtick.color':'#000000','ytick.color':'#000000','pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'legend.fontsize':9.1})
root = Path(__file__).resolve().parents[1]
src = root / "results"
dest = root / "trc_runs" / "figures"
dest.mkdir(exist_ok=True, parents=True)
def get(name):
    with (src / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))
def select(data, **keys):
    row, = [d for d in data if all(d[k] == v for k, v in keys.items())]
    return SimpleNamespace(**{k: float(v) for k, v in row.items()
                              if k in ("delta","lo95","hi95","lower","upper","corrected")})
ma = get("table2_backlog")
op = get("figure4_priority")
def num(x,pos):return f'{x:g}'.replace('-','−')
def done(fig,name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.055)
    for ext in ['svg']:fig.savefig(dest/(name+'.'+ext),dpi=200,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def axis(a,title,xticks,xt,xtitle):
    a.set_title(title,loc='left',pad=9)
    a.xaxis.set_major_formatter(FuncFormatter(num))
    a.set_xticks(xticks)
    a.set_xlim(*xt)
    a.grid(axis='x',color='#d1d9dd',lw=.48,zorder=0)
    a.axvline(0,c='#697885',lw=.75,zorder=0)
    a.tick_params(axis='y',pad=4)
    a.set_xlabel(xtitle,labelpad=4)
def point(a,y,x,lo,hi,c,m='o',blank=False,size=5):
    a.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=c,marker=m,ms=size,lw=1.25,ls='none',capsize=2.5,mec=c,mew=1.1,mfc='white' if blank else c,zorder=4)
ink='#233544';teal='#00767a';rust='#b44714';blue='#285e99'
fig,ax=plt.subplots(1,2,figsize=(7.42,3.01),sharey=True)
fig.subplots_adjust(wspace=.105,left=.17,right=.99,top=.82,bottom=.25)
d=get('figure3_competition')
for i,(a,aa,bb,title) in enumerate(zip(ax,['Rival@Gate','TravelRival@Chain'],['Duplicate@Gate','SlotOwn@Chain'],['(a)  Marginal price','(b)  Empirical credits'])):
    axis(a,title,[0,.5,1,1.5,2],(-.04,2.04),'Backlog reduction (orders)')
    a.set_yticks([0,1,2,3,4],['Pooled','M3','M2','M1','M0'])
    a.set_ylim(-.49,4.50)
    a.axhline(.52,lw=.55,color='#9ba7ad')
    r=select(ma,panel='R01',treatment=aa)
    point(a,0,r.corrected,r.lower,r.upper,ink,'D',False,5.2)
    a.text(r.upper+.07,0,f'{r.corrected:.3f}',va='center',fontsize=9,weight='bold',color='black')
    for q in range(4):
        vals=[select(d, map=f'M{q}',load=w,treatment=aa).delta for w in ('1.00','1.20')]
        a.plot(vals,[4-q]*2,color='#89949d',lw=.95,zorder=1)
        for j,c in enumerate([teal,rust]):
            a.plot(vals[j],4-q,marker=['o','^'][j],ms=5.5,mec=c,mfc=[c,'white'][j],mew=1.2,color=c,zorder=5)
pts=[Line2D([],[],lw=0,marker=m,mec=c,mfc=fc,ms=5.8,mew=1.15)for c,fc,m in [(teal,teal,'o'),(rust,'white','^'),(ink,ink,'D')]]
fig.legend(pts,['Reference demand','1.2 × reference','Pooled estimate and adjusted interval'],loc='lower center',bbox_to_anchor=(.54,-.052),ncol=3,handletextpad=.2,columnspacing=1.05)
done(fig,'Competition')
fig,ax=plt.subplots(1,2,figsize=(7.45,3.64),sharey=True)
fig.subplots_adjust(left=.203,right=.99,wspace=.12,top=.84,bottom=.23)
commands=['SlotOwn@Chain','Ponly@Chain','Budget64@Chain','FlowQuota@Chain','PickupJoint@Chain']
for i,(a,t,tk,lim,xlab) in enumerate(zip(ax,['(a)  Completion at closing','(b)  Response within 90 steps'],[[-1,0,2,4,6],[-2,0,2,4,6,8]],[(-1.9,6.4),(-2.9,9.4)],['Increase (percentage points)','Reduction (steps)'])):
    axis(a,t,tk,lim,xlab)
    a.set_yticks([4,3,2,1,0],['Independent','Loss only','ALNS-64','Flow','Joint pickup time'])
    a.set_ylim(-.53,4.53)
    for j,b in enumerate(commands):
        if j:a.axhline(4.5-j,lw=.5,c='#dae0e3')
        for g,(m,c) in enumerate([('o',teal),('s',blue),('^',rust)]):
            r=select(op,control=b,metric='p'+str(3-g)+['_rate','_cap90'][i])
            point(a,4-j+(.205-g*.205),r.delta,r.lo95,r.hi95,c,m,g!=0,4.2)
pts=[Line2D([],[],lw=0,marker=m,mec=c,mfc=fc,ms=5,mew=1.15)for c,fc,m in [(teal,teal,'o'),(blue,'white','s'),(rust,'white','^')]]
fig.legend(pts,['Class 3 (urgent)','Class 2','Class 1'],loc='lower center',bbox_to_anchor=(.57,-.01),ncol=3,handletextpad=.25,columnspacing=1.8)
done(fig,'Priority')
d=get('figure5_transfer')
fig,ax=plt.subplots(1,2,figsize=(7.45,3.58),sharey=True)
fig.subplots_adjust(left=.204,right=.99,wspace=.13,top=.86,bottom=.19)
for i,(a,arm,t,ticks,lim,c,m) in enumerate(zip(ax,['SlotOwn@Chain','Budget64@Chain'],['(a)  vs. independent valuation','(b)  vs. ALNS-64'],[[0,1,2],[0,2,4,6]],[(-.52,2.86),(-1.0,6.95)],[teal,ink],['o','s'])):
    axis(a,t,ticks,lim,'Backlog reduction (orders)')
    a.set_yticks(range(8),['Bunched waves','Four hubs','Tidal demand','32 aircraft','16 aircraft','1.4 × reference','Reference','0.8 × reference'])
    a.set_ylim(-.52,7.52)
    for h in (2.5,4.5):a.axhline(h,lw=.55,color='#9ba7ad')
    for j,co in enumerate(['burst','hub','tidal','large','small','1.40','1.00','0.80']):
        r=select(d,condition=co,control=arm)
        point(a,j,r.delta,r.lo95,r.hi95,c,m,i==1,4.7)
        a.text(r.hi95+[.1,.23][i],j,f'{r.delta:.2f}',va='center',fontsize=8.9,color='black')
done(fig,'Transfer')
