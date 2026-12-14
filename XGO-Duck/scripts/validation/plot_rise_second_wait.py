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
dest=base/'rise-second-wait'
r=table(dest/'gates.csv')
fig,axes=plt.subplots(2,2,layout='constrained',figsize=(10,6.3))
fig.suptitle('第二段等待｜圆圈标出首次达标',fontsize=16)
for col,w in enumerate([346,465]):
    for role,name,c in [('selected-first','原控制甲',A),('selected-repeat','原控制乙',B)]:
        rows=[t for t in r if t['role']==role and int(t['world'])==w]
        x=[int(t['step']) for t in rows];i=next(j for j,t in enumerate(rows) if int(t['ready']))
        for m,y in enumerate([[float(t['speed']) for t in rows],[min(float(t['left']),float(t['right'])) for t in rows]]):
            ax=axes[m,col]
            ax.plot(x,y,'.-',color=c,label=name)
            ax.scatter(x[i],y[i],s=90,facecolors='none',edgecolors=c,lw=1.6)
            if m==0:ax.set_title(f'{w}号')
    for m in [0,1]:
        ax=axes[m,col]
        ax.axhline(.1,ls='--',lw=1,c='#6c6779')
        ax.set_xticks(range(317,321) if w==346 else range(317,331,2))
        if m==1:ax.set_xlabel('仿真步号');ax.set_ylim(0,.55)
        else:ax.set_ylim(0,max(.2,ax.get_ylim()[1]));ax.legend(frameon=False,loc='best')
        style(ax)
axes[0,0].set_ylabel('最快关节转速绝对值（rad/s）')
axes[1,0].set_ylabel('载荷较小的一脚（体重倍数）')
fig.savefig(dest/'wait.png',dpi=125)
plt.close(fig)
dest=base/'stand-head-clearance'
r=[x for x in table(dest/'floor.csv') if x['role']=='selected-first' and x['world']=='677']
k=[int(x['k']) for x in r]
fig,axes=plt.subplots(2,1,figsize=(9,5.5),layout='constrained')
fig.suptitle('677号原控制甲｜同一帧换个高度参照',fontsize=15)
for m,series in enumerate([[('head_mm','头部最低点',B),('left_mm','左脚最低点',A),('right_mm','右脚最低点','#476cce')],[('gap_mm','头部相对最低脚底',A),('head_mm','头部相对地面',B)]]):
    ax=axes[m]
    for key,name,c in series:ax.plot(k,[float(x[key]) for x in r],'.-',label=name,c=c)
    ax.set_xticks(k);ax.axhline(0,c='#21212a',lw=1,ls='--')
    ax.set_ylabel('高度（mm）')
    ax.set_ylim((-.58,.22) if m==0 else (-.17,.75))
    ax.legend(frameon=False,ncol=3,loc='upper center')
    style(ax)
axes[1].set_xlabel('仿真步号')
fig.savefig(dest/'reference.png',dpi=122)
