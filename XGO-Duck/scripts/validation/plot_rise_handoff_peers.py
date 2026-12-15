"""Match original geometry and fixed sequences before reviewing the pulse."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-handoff-peers'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
rows=read('overview.csv')
f,axes=plt.subplots(1,3,figsize=(13,7.4),gridspec_kw={'width_ratios':[1.6,1,1]})
f.subplots_adjust(left=.137,right=.975,top=.78,bottom=.15,wspace=.16)
f.text(.047,.923,'仰卧起身    |    交接分三步看',size=19,color='#162f47',weight='bold')
f.text(.047,.862,'空心圆为路径允许检查，实心圆为保护条件首次满足，橙色三角为站立实际接手。位置重合表示同一步。',size=12,color='#475968')
names=[];a,b,c=axes
for ax in axes:
    for y in [3.5,7.5,11.5]:ax.axhline(y,color='#d6dee4',lw=1)
    for y in [5.5,13.5]:ax.axhspan(y-2,y+2,color='#edf5fa',zorder=-3)
    ax.set_ylim(15.6,-.6);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_yticks([])
for k,i in enumerate([297,439,677,465]):
    for j,r in enumerate(['selected-first','selected-repeat','phase-a','phase-b']):
        val=next(x for x in rows if x['role']==r and int(x['world'])==i)
        name=['原甲','原乙','候选甲','候选乙'][j]
        names.append(str(i)+'号  '+name)
        pos=4*k+j
        first=int(val['clock_open']);eligible=int(val['eligible']);entry=int(val['entry'])
        a.plot([first,entry],[pos,pos],color='#6e7f92',lw=1.5)
        a.scatter(first,pos,s=100,fc='white',ec=blue,lw=1.5,zorder=3)
        a.scatter(eligible,pos,s=39,c=blue,zorder=4)
        a.scatter(entry,pos,s=23,marker='>',c=orange,zorder=5)
        a.text(entry+.5,pos,str(entry),va='center',fontsize=9)
        speed=float(val['speed401']);count=int(val['stable'])
        for ax,n,good in [(b,speed,speed<=1),(c,count,count==150)]:
            ax.barh(pos,n,color=teal if good else orange,height=.44)
            ax.text(n+(.1 if ax==b else 3),pos,str(n) if ax==c else f'{n:.2f}',va='center',fontsize=9)
a.set_yticks(np.arange(16),names);a.set_xlim(341,359);a.set_xticks([342,345,348,351,354,357])
b.set_xlim(0,5.75);b.axvline(1,ls=':',color='#172f46')
c.set_xlim(0,183);c.set_xticks([0,50,100,150])
for ax,t,lab in zip(axes,['交接时钟','第401步转速','末段合格拍数'],['控制步','合成角速度（rad/s）','第401至550步']):
    ax.set_title(t,loc='left',pad=12,size=13,weight='bold',color='#162f47')
    ax.set_xlabel(lab)
f.text(.047,.036,'原甲与原乙是全批原控制。候选甲与候选乙按上一拍双膝目标等待。465号在四遍中均通过。',size=11,color='#475968')
f.savefig(out/'comparison.png',dpi=116)
plt.close(f)
