"""Read only archived groups. Plot the original wait and the geometry failure separately."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
base=Path(__file__).resolve().parents[2]/'records/reports'
def table(f):
    with f.open() as src:return list(csv.DictReader(src))
A='#006d7a';B='#b04b0a'
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.13)
dest=base/'rise-spin-screen'
first=table(dest/'groups.csv');late=table(dest/'late-groups.csv')
fig,axes=plt.subplots(1,2,figsize=(10.4,4.8),layout='constrained')
names=['等待确认','平滑混合','双膝对照','转速量化']
for i,(col,den,title) in enumerate([('warned','failed','失分轨迹中提前发现的比例'),('false_alarms','passed','通过轨迹中误报的比例')]):
    ax=axes[i]
    for j,(data,label,color) in enumerate([(first,'接手后第10拍起','#427096'),(late,'接手后第25拍起','#008574')]):
        group=[r for r in data if r['role']=='all' and r['signal']=='sensed_neg']
        assert len(group)==4
        bars=ax.barh(np.arange(4)+(-.17 if not j else .17),[int(r[col])/int(r[den]) for r in group],height=.3,color=color,label=label)
        ax.bar_label(bars,labels=[r[col]+'/'+r[den] for r in group],padding=4,fontsize=10)
    ax.set_yticks(np.arange(4),names);ax.invert_yaxis();ax.set_xticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
    ax.set_xlim(0,1.23);style(ax);ax.set_title(title,fontsize=12)
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.09),ncol=2,fontsize=9,frameon=False)
fig.suptitle('策略惯性读数的负向转动提示',fontsize=14)
fig.savefig(dest/'counts.png',dpi=138)
