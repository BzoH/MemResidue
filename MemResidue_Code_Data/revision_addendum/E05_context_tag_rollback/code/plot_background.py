from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];F=ROOT/'figures';F.mkdir(exist_ok=True)
s=pd.read_csv(ROOT/'tables/background_summary.csv')
def row(t,m):return s[(s.track==t)&(s.metric==m)].iloc[0]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12.2,4.6),gridspec_kw={'width_ratios':[1.28,1]})
fig.subplots_adjust(left=.065,right=.98,top=.87,bottom=.25,wspace=.32)
a.set_axisbelow(True);a.grid(axis='y',color='#e4e9ef',lw=.8)
groups=[('qa','normal',0),('qa','rollback',1),('workflow','normal',2.6),('workflow','rollback',3.6)]
for arm,offset,color,label in [('K',-.18,'#2867A6','G1 kept (K)'),('R',.18,'#ACC1D8','G1 removed (R)')]:
    xs=[];means=[];lo=[];hi=[]
    for track,bg,x in groups:
        r=row(track,bg+'_'+arm);xs.append(x+offset);means.append(r['mean']);lo.append(r['mean']-r.low);hi.append(r.high-r['mean'])
    a.bar(xs,means,width=.32,color=color,label=label,zorder=3)
    a.errorbar(xs,means,yerr=[lo,hi],fmt='none',ecolor='#44556A',capsize=2,lw=1,zorder=4)
    for x,y,u in zip(xs,means,hi):a.text(x,y+u+1.5,f'{y:.1f}',ha='center',va='bottom',fontsize=9.5)
a.set(ylim=(0,100),ylabel='Strict G2 residue (%)',xticks=[g[2] for g in groups],xticklabels=['Normal','Rollback','Normal','Rollback'],title='(a) Four matched conditions')
a.text(.5,-.22,'Answer',transform=a.get_xaxis_transform(),ha='center',fontweight='bold')
a.text(3.1,-.22,'Execution',transform=a.get_xaxis_transform(),ha='center',fontweight='bold')
a.legend(loc='upper center',bbox_to_anchor=(.5,1.0),ncol=2,frameon=False,fontsize=9.5)
b.set_axisbelow(True);b.grid(axis='x',color='#e4e9ef',lw=.8);b.axvline(0,color='#8794A4',lw=1)
for bg,offset,color,marker,label in [('normal',.16,'#2867A6','o','Normal background'),('rollback',-.16,'#865C9D','s','Rolled-back background')]:
    for track,y in [('qa',1),('workflow',0)]:
        r=row(track,bg+'_effect');yy=y+offset
        b.errorbar(r['mean'],yy,xerr=[[r['mean']-r.low],[r.high-r['mean']]],fmt=marker,color=color,capsize=3,markersize=7,lw=1.8)
        b.annotate(f"{r['mean']:.2f}",(r['mean'],yy),xytext=(0,11 if bg=='normal' else -18),textcoords='offset points',ha='center',fontsize=10,color=color)
b.set(xlim=(-5,25),ylim=(-.55,1.55),yticks=[1,0],yticklabels=['Answer','Execution'],xlabel='Propagation: K − R (pp)',title='(b) Propagation under each background')
handles=[Line2D([0],[0],color='#2867A6',marker='o',label='Normal background'),Line2D([0],[0],color='#865C9D',marker='s',label='Rolled-back background')]
b.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.24),frameon=False,ncol=1,fontsize=9.5)
fig.savefig(F/'context_tag_rollback.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(F/'context_tag_rollback.png',dpi=180)
plt.close(fig)
