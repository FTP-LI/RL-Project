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
dest=base/'stand-feedback-period'
rows=table(dest/'ticks.csv')
stats=table(dest/'summary.csv')
fig,axes=plt.subplots(1,2,layout='constrained',figsize=(10.4,4.05))
for mode,label,color,linestyle in [('recorded','20ms反馈','#b34c0c','-'),('linear','10ms反馈，线性插值',A,'--')]:
    part=[z for z in rows if z['world']=='223' and z['role']=='selected-first' and z['counts']=='1' and z['age_ms']=='0' and z['middle']==mode]
    axes[0].plot([int(z['k']) for z in part],[float(z['peak']) for z in part],ls=linestyle,lw=2,marker='o',color=color,label=label)
axes[0].axhline(.10,ls=':',color='#35485f')
axes[0].set(ylabel='最大关节转速绝对值(rad/s)',xlabel='控制步',title='223号原控制甲',xticks=range(317,323))
axes[0].legend(frameon=False,loc='lower left',fontsize=9)
part=[z for z in stats if z['counts']=='1']
y=np.arange(len(part));left=np.zeros(len(part))
for field,label,color in [('exact','准时',A),('early','提前',B),('unresolved','尚未触发','#6a7f99')]:
    x=np.array([int(v[field]) for v in part])
    bars=axes[1].barh(y,x,left=left,label=label,color=color,height=.6)
    axes[1].bar_label(bars,labels=[v or '' for v in x],label_type='center',color='white')
    left+=x
axes[1].set(yticks=y,yticklabels=['原20ms','10ms插值','10ms沿用','插值晚10ms','沿用晚10ms'],xticks=range(0,17,4),xlim=(0,16),ylim=(4.6,-.6),title='16次判断的时刻')
axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.22),ncol=3,frameon=False)
for ax in axes:style(ax)
fig.savefig(dest/'period.png',dpi=130)
