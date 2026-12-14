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
dest=base/'rise-knee-height'
series=table(dest/'ticks.csv')
fig,axes=plt.subplots(2,2,figsize=(10,6.2),layout='constrained',sharex=True)
for j,world in enumerate(['439','677']):
    for i,role in enumerate(['selected-first','selected-repeat']):
        rr=[z for z in series if z['world']==world and z['role']==role and 0<=int(z['h'])<=40]
        x=[int(z['h']) for z in rr]
        for field,line in [('target_sum','--'),('measured_sum','-')]:
            label=['甲','乙'][i]+('目标' if field=='target_sum' else '实测')
            axes[0,j].plot(x,[float(z[field]) for z in rr],label=label,ls=line,c=[A,B][i],lw=1.6)
        axes[1,j].plot(x,[float(z['wz']) for z in rr],c=[A,B][i],lw=1.6)
    for ax in axes[:,j]:
        style(ax);ax.axvspan(8,24,color='#c5d6eb',alpha=.28)
        ax.axhline(0,lw=.6,color='gray')
    axes[0,j].set_title(f'{world}号')
    axes[1,j].set_xlabel('站立接手后的控制步')
axes[0,0].set_ylabel('双膝弯曲量之和(rad)')
axes[1,0].set_ylabel('机身第三轴转速(rad/s)')
axes[0,0].legend(frameon=False,fontsize=9,ncol=2)
fig.savefig(dest/'knees.png',dpi=131)
