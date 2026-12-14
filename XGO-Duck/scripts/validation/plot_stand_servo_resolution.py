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
dest=base/'stand-servo-resolution'
rows=table(dest/'frames.csv')
obs=table(dest/'summary.csv')
fig,axes=plt.subplots(1,2,layout='constrained',figsize=(10,4.1))
sel=[r for r in rows if r['world']=='223' and r['role']=='selected-first']
for name,label,color,marker in [('raw','连续转速','#166295','o'),('counts','整数计数','#b34c0c','s'),('counts_smooth','整数计数再滤波','#00816f','^')]:
    axes[0].plot([int(r['k']) for r in sel],[float(r[name]) for r in sel],color=color,label=label,marker=marker,lw=1.6,ms=4)
axes[0].axhline(.1,color='#475665',ls='--',lw=1)
axes[0].set(xlabel='控制步',ylabel='最大关节转速绝对值(rad/s)',title='223号原控制甲',xticks=range(317,323))
axes[0].legend(frameon=False,fontsize=9)
y=np.arange(len(obs))
left=np.zeros(len(obs))
for key,label,color in [('exact','准时','#00816f'),('early','提前','#c65414'),('unresolved','尚未触发','#69788e')]:
    count=np.array([int(r[key]) for r in obs])
    bars=axes[1].barh(y,count,left=left,label=label,color=color,height=.58)
    axes[1].bar_label(bars,labels=[x or '' for x in count],label_type='center',color='white')
    left+=count
axes[1].set(yticks=y,yticklabels=['连续转速','连续转速再滤波','整数计数','整数计数再滤波','位置计数作差'],xticks=range(0,17,4),xlim=(0,16),ylim=(5,-.6),title='16次提前结束等待的时机')
axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.21),ncol=3,frameon=False)
for ax in axes:style(ax)
fig.savefig(dest/'resolution.png',dpi=133)
plt.close(fig)
