"""Measured knee command at the handoff and the complete final hold window."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-batch'
def rows(f):
    with (out/f).open() as fp:return list(csv.DictReader(fp))
from matplotlib.colors import ListedColormap
roles=['selected-first','selected-repeat','phase-a','phase-b']
labels=['原控制甲','原控制乙','候选甲','候选乙']
colors=['#286089','#669ac1','#bc4916','#e49332']
fig,axes=plt.subplots(3,2,figsize=(13.4,9.7),height_ratios=[1,1,1.02],layout='constrained')
fig.suptitle('从第175步复验站立交接',fontsize=18,fontweight='bold',color='#122f43')
motion=rows('motion.csv')
loads=rows('loads.csv')
for col,w in enumerate([297,677]):
    a,b=axes[0,col],axes[1,col]
    a.set_title(f'{w}号｜上拍双膝目标绝对值的平均值',loc='left')
    b.set_title(f'{w}号｜躯干转速',loc='left')
    a.axhline(36,color='#455465',lw=1,ls=':')
    b.axhline(1,color='#455465',lw=1,ls=':')
    b.axvspan(401,435,color='#ebf2f5',zorder=-1)
    a.set(xlabel='控制步',ylabel='角度（°）',xlim=(338,367))
    b.set(xlabel='控制步',ylabel='转速（rad/s）',xlim=(360,435))
    for j,r in enumerate(roles):
        values=[x for x in loads if int(x['world'])==w and x['role']==r and 338<=int(x['k'])<=367]
        kw=dict(color=colors[j],label=labels[j],lw=1.85,ls='--' if j%2 else '-')
        assert len(values)==30
        a.plot([int(x['k']) for x in values],[float(x['phase']) for x in values],**kw)
        for x in values:
            if x['entry']==x['k']:
                a.scatter(int(x['k']),float(x['phase']),s=58,fc='none',edgecolors=colors[j],zorder=6)
        t=[x for x in motion if int(x['world'])==w and x['role']==r and 360<=int(x['k'])<=435]
        b.plot([int(x['k']) for x in t],[float(x['speed_rad_s']) for x in t],**kw)
    for ax in (a,b):ax.grid(axis='y',alpha=.16)
    a.legend(ncol=2,fontsize=9,frameon=False,loc='lower left')
with np.load(out/'conditions.npz') as z:
    flags=z['flags'];assert z['arms'].tolist()==roles
for col,group in enumerate([[152,176,223,297],[404,428,439,677]]):
    ax=axes[2,col]
    data=np.stack([flags[i,300:450,w]!=0 for w in group for i in range(4)])
    ax.imshow(data,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#178073','#d85439']),vmin=0,vmax=1,extent=[400.5,550.5,15.5,-.5])
    for j in range(3):ax.axhline(j*4+3.5,lw=2,c='white')
    ax.set_yticks([1.5,5.5,9.5,13.5],[f'{w}号' for w in group])
    ax.set_xticks([401,425,450,475,500,525,550])
    ax.set_title('最后150拍｜绿为合格，红为失分',loc='left')
    ax.set_xlabel('各场景从上到下依次为原控制甲、乙和候选甲、乙')
fig.savefig(out/'comparison.png',dpi=140,bbox_inches='tight')
print('Wrote 2 command and 2 speed panels and 32 hold timelines')
