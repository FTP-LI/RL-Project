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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-motor-replay'
def rows(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
groups={int(r['run']):int(r['track']) for r in rows('summary.csv')}
z=rows('gap.csv');loads=rows('loads.csv')
fig,axes=plt.subplots(2,3,figsize=(12.8,6.1),sharex='row',sharey='row')
for j,(track,title,color) in enumerate([(0,'原始反馈','#236585'),(1,'固定第1遍输入','#09836e'),(3,'固定第3遍输入','#ba562d')]):
    a,b=axes[:,j]
    ids=[r for r in groups if groups[r]==track]
    for h,run in enumerate(ids):
        sub=[r for r in z if int(r['run'])==run]
        x=[int(r['ms']) for r in sub];y=[float(r['gap_um']) for r in sub]
        a.plot(x,y,color=color,lw=1.7,linestyle=['-','--',':','-.'][h],marker='o',ms=3)
        ss=[r for r in loads if int(r['run'])==run and int(r['from_ms']) in (12,36)]
        for k,s in enumerate(ss):
            b.bar(h+(5*k),float(s['head_N']),color=color,width=.72)
            b.text(h+5*k,float(s['head_N'])+.04,s['head_n']+'点',ha='center',fontsize=9)
    for t in (12,36):a.axvspan(t,t+4,color='#f7e9d7',zorder=-1)
    a.axhline(0,color='#626d78',lw=1,ls=':')
    a.set_title(title,fontsize=12,fontweight='bold')
    a.set(xticks=range(0,41,8),xlabel='时间（ms）')
    b.set(xticks=[1.5,6.5],xticklabels=['12至16ms','36至40ms'],ylim=(0,1.15))
    b.axvline(4,color='#cdd6e2',lw=1)
    for ax in (a,b):ax.grid(axis='y',alpha=.15)
axes[0,0].set_ylabel('头部最低点间隙（微米）')
axes[1,0].set_ylabel('头部竖直力（N）')
fig.suptitle('297号每组四次重放',fontsize=16,fontweight='bold')
fig.subplots_adjust(left=.07,right=.98,top=.84,bottom=.09,hspace=.38,wspace=.16)
fig.savefig(out/'inputs.png',dpi=120)
