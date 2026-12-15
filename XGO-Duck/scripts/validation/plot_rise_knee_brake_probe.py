"""Signed right-foot moment and target increments aligned on the shared pre-command state."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-brake-probe'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
data=read('rise.csv')
arms=['original-a','original-b','alternate-a','alternate-b']
colors=[blue,blue,orange,orange]
labels=['右膝原样甲','右膝原样乙','下调对照甲','下调对照乙']
scores=read('scores.csv')
fig,axes=plt.subplots(3,2,figsize=(11.6,7.9),sharex=True,layout='constrained')
for j,tag in enumerate(['677','439']):
    for i,arm in enumerate(arms):
        rows=[r for r in data if r['arm']==arm and r['tag']==tag]
        k=[int(r['k']) for r in rows]
        style=dict(color=colors[i],lw=2.35 if i<2 else 1.55,alpha=.87,ls='--' if i%2 else '-',label=labels[i])
        for h,key in enumerate(['vertical_rate','left','tilt']):
            y=np.array([float(row[key]) for row in rows])
            axes[h,j].plot(k,y*(100 if h==1 else 1),**style)
    for h,ax in enumerate(axes[:,j]):
        ax.grid(axis='y',color='#dce1e8')
        ax.set_axisbelow(True)
        if tag=='439':ax.axvline(int(next(r for r in scores if r['tag']==tag)['fork']),ls=':',color='#677880',lw=1.4)
        if h==0:
            for t in (-1,1):ax.axhline(t,color=teal,ls=':',lw=1.2)
            ax.set_title(tag+'号')
        elif h==1:ax.axhline(10,color=teal,ls=':',lw=1.2)
        else:ax.axhline(15,color=teal,ls=':',lw=1.2)
        ax.set_xlim(349,401)
        ax.set_xticks([349,358,363,370,378,386,394,401])
    axes[2,j].set_xlabel('控制步 · 右列灰线为右膝改令')
axes[0,0].set_ylabel('绕世界竖直轴转速（rad/s）')
axes[1,0].set_ylabel('左脚载荷（体重百分比）')
axes[2,0].set_ylabel('倾角（°）')
axes[0,0].legend(frameon=False,ncol=2,loc='best',fontsize=8)
fig.suptitle('右膝单拍对照与左脚支撑',fontsize=16)
fig.savefig(out/'timing.png',dpi=125,facecolor='white',bbox_inches='tight')
