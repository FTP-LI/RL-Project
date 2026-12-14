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
dest=base/'stand-velocity-counts'
series=table(dest/'response.csv')
fig,axes=plt.subplots(3,2,layout='constrained',figsize=(10.2,7),sharex=True,sharey='row')
colors=['#236493','#b5671e','#017b66']
for j,w in enumerate((297,439)):
    axes[0,j].set_title(f'{w}号')
    for i,(role,label) in enumerate(zip(['selected-first','selected-repeat','velocity-counts'],['原控制甲','原控制乙','转速量化'])):
        d=[v for v in series if v['role']==role and int(v['world'])==w]
        time=[int(v['k']) for v in d]
        for n,key in enumerate(['speed','tilt','head']):
            ax=axes[n,j]
            ax.plot(time,[float(v[key]) for v in d],['-','--','-'][i],lw=1.6 if i==2 else 1.1,color=colors[i],label=label)
    for n,ax in enumerate(axes[:,j]):
        if n<2:ax.axhline([1,15][n],color='grey',ls=':',lw=.9)
        if not j:ax.set_ylabel(['三轴角速率 (rad/s)','躯干倾角 (°)','头部载荷 / 体重'][n])
        ax.axvspan(401,430,color='#a1afbb',alpha=.16)
        ax.set_xlim(345,430);style(ax)
    axes[-1,j].set_xlabel('控制步')
axes[0,0].legend(fontsize=9,loc='upper left',ncol=3,frameon=False)
axes[1,0].annotate('第388步',xy=(388,15.21),xytext=(366,37),arrowprops={'arrowstyle':'->','color':'#155854'},color='#155854')
fig.suptitle('关节速度量化后的站立表现',fontsize=14)
fig.savefig(dest/'handoff.png',dpi=132)
