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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-ninth'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
data=read('ankle.csv');scores=read('scores.csv')
arms=['original-a','original-b','alternate-a','alternate-b']
labels=['原样甲','原样乙','对照甲','对照乙']
colors=[blue,blue,orange,orange]
fig,axes=plt.subplots(4,3,figsize=(13,9),gridspec_kw={'width_ratios':[1.1,1.15,.8]},layout='constrained')
for i,tag in enumerate(['297','677','439','465']):
    a,b,c=axes[i]
    phase0=None
    for j,role in enumerate(arms):
        r=[row for row in data if row['tag']==tag and row['arm']==role]
        s=next(row for row in scores if row['tag']==tag and row['arm']==role)
        k=np.array([int(row['age']) for row in r])
        y=np.array([float(row['right_mNm']) for row in r])
        x=np.array([float(row['target'])-float(row['prev']) for row in r])*1000
        style=dict(color=colors[j],ls='--' if j%2 else '-',lw=2.5 if j<2 else 1.35,alpha=.88)
        a.plot(k[:8],x[:8],**style);a.scatter([9],[x[0]],s=48 if j<2 else 18,color=colors[j])
        b.plot(k,y,label=labels[j],**style)
        b.scatter([12],[y[3]],color=colors[j],s=44 if j<2 else 16,zorder=4)
        val=int(s['stable'])
        c.barh(3-j,val,color=colors[j],alpha=.78 if j%2 else 1,height=.68)
        c.text(max(4,val+3),3-j,str(val),va='center')
    for ax in [a,b]:
        ax.grid(axis='y',color='#d9e1e8')
        ax.set_axisbelow(True)
    a.set_ylabel(tag+'号')
    a.set_xticks(k[:8]);a.axhline(0,color=teal,ls=':',lw=1)
    b.axvline(12,color=teal,ls=':',lw=1.4)
    b.set_xticks([9,12,16,20,24,28,32])
    c.set_xlim(0,186);c.set_xticks([0,75,150]);c.set_yticks([3,2,1,0],labels)
    if i==0:
        a.set_title('右踝目标相对上拍变化（mrad）')
        b.set_title('右脚绕竖直轴力矩（mN·m）')
        c.set_title('合格拍数')
        b.legend(fontsize=8,frameon=False,ncol=2)
    if i==3:
        a.set_xlabel('交接后拍数 · 第9拍分组')
        b.set_xlabel('交接后拍数 · 虚线为第12拍')
        c.set_xlabel('满分150拍')
fig.suptitle('右踝单拍对照与末段持稳',fontsize=16)
fig.savefig(out/'ankle.png',dpi=130,facecolor='white',bbox_inches='tight')

# Align the onset of rotation and reduced support on one physical clock.
data=read('rise.csv')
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
        ax.axvline(k[9],ls=':',color='#677880',lw=1.4)
        if h==0:
            for t in (-1,1):ax.axhline(t,color=teal,ls=':',lw=1.2)
            ax.set_title(tag+'号')
        elif h==1:ax.axhline(10,color=teal,ls=':',lw=1.2)
        else:ax.axhline(15,color=teal,ls=':',lw=1.2)
        ax.set_xlim(349,401)
        ax.set_xticks([349,358,363,370,378,386,394,401])
    axes[2,j].set_xlabel('控制步 · 灰色竖线为交接后第9拍')
axes[0,0].set_ylabel('绕世界竖直轴转速（rad/s）')
axes[1,0].set_ylabel('左脚载荷（体重百分比）')
axes[2,0].set_ylabel('倾角（°）')
axes[0,0].legend(frameon=False,ncol=2,loc='best',fontsize=8)
fig.suptitle('站立交接到首次评分',fontsize=16)
fig.savefig(out/'timing.png',dpi=125,facecolor='white',bbox_inches='tight')
