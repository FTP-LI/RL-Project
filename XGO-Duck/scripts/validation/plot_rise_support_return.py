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
dest=base/'rise-support-return'
series=table(dest/'timeline.csv')
colors=['#17639a','#c4541b','#148167']
fig,axes=plt.subplots(3,3,layout='constrained',figsize=(11.6,7.6),sharex=True,sharey='row')
for j,w in enumerate([297,439,346]):
    for i,(role,label) in enumerate(zip(['selected-first','selected-repeat','wait-confirm'],['原控制甲','原控制乙','连续确认'])):
        paths=[row for row in series if row['role']==role and int(row['world'])==w and int(row['offset'])<=60]
        x=np.array([int(row['offset']) for row in paths])
        for z,values in enumerate([[float(r['z']) for r in paths],[min(float(r['left']),float(r['right'])) for r in paths],[float(r['head']) for r in paths]]):
            axes[z,j].plot(x,values,color=colors[i],ls=['-','--','-.'][i],label=label,lw=1.6)
    for z,ax in enumerate(axes[:,j]):
        style(ax)
        ax.axvline(7,color='#475665',lw=1,ls=':')
        if z<2:ax.axhline([-1,.1][z],color='#475665',lw=.9,ls=':')
        if j==0:ax.set_ylabel(['机身第三轴转速(rad/s)','较轻一脚载荷(倍体重)','头部载荷(倍体重)'][z])
        ax.set_xlim(0,60)
        ax.set_xticks([0,7,20,30,40,50,60])
    axes[0,j].set_title(f'{w}号')
    axes[2,j].set_xlabel('交接后的控制步')
axes[0,2].legend(frameon=False,fontsize=9,ncol=3,loc='upper right',columnspacing=.6,handlelength=1.5)
fig.suptitle('站立交接后的转速与支撑',fontsize=15)
fig.savefig(dest/'transfer.png',dpi=133)
plt.close(fig)
