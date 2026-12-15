"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-split'
with (out/'gap.csv').open() as f:rows=list(csv.DictReader(f))
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1.4,1]})
for j,c in [(1,'#1c6780'),(3,'#bc5e24')]:
    sub=[r for r in rows if int(r['run'])==j]
    t=[int(r['ms']) for r in sub]
    a.plot(t,[float(r['gap_um']) for r in sub],marker='o',markersize=5,ls='-' if j==1 else '--',color=c,lw=2,label=f'第{j}遍')
    v=[float(sub[-1][k]) for k in ['root','rotation','neck','head','vertical_mm_s']]
    x=np.arange(5)+(-.18 if j==1 else .18)
    bars=b.bar(x,v,width=.35,color=c)
    b.bar_label(bars,labels=[f'{z:.3f}' if abs(z)<.01 else f'{z:.2f}' for z in v],padding=2,fontsize=8)
for ax in (a,b):
    ax.axhline(0,color='#506078',lw=1)
    ax.grid(axis='y',alpha=.16)
a.axvspan(36,40,alpha=.13,color='#de8538')
a.set(xticks=t,xlabel='距第348步起点（ms）',ylabel='头部最低点相对地面（微米）',ylim=(-21,25))
a.legend(loc='upper left',frameon=False,ncol=2)
b.set(xticks=np.arange(5),xticklabels=['整体升降','躯干转动','颈部','头部','总速度'],ylim=(-7,11),ylabel='第40ms竖直速度（mm/s）')
b.tick_params(axis='x',labelsize=9)
fig.suptitle('297号头部间隙与竖直速度',fontsize=16,fontweight='bold')
fig.subplots_adjust(left=.08,bottom=.16,top=.83,wspace=.24,right=.98)
fig.savefig(out/'clearance.png',dpi=132)
