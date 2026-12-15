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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-feedback'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
data=read('motion.csv');scores=read('scores.csv')
arms=['original-a','original-b','alternate-a','alternate-b']
labels=['原甲','原乙','候选甲','候选乙']
colors=[blue,blue,orange,orange]
fig,axes=plt.subplots(4,3,figsize=(13,9),gridspec_kw={'width_ratios':[1.1,1.15,.8]},layout='constrained')
for i,tag in enumerate(['297','677','439','465']):
    a,b,c=axes[i]
    phase0=None
    for j,role in enumerate(arms):
        r=[row for row in data if row['tag']==tag and row['arm']==role]
        s=next(row for row in scores if row['tag']==tag and row['arm']==role)
        k=np.array([int(row['k']) for row in r]);m=int(s['entry'])
        ph=np.array([float(row['phase']) for row in r]);y=np.array([float(row['speed']) for row in r])
        a.plot(k[:13],ph[:13],color=colors[j],ls='--' if j%2 else '-',lw=1.7)
        a.scatter([m],[ph[m-k[0]]],color=colors[j],marker='x' if j%2 else 'o',zorder=3)
        b.plot(k,y,label=labels[j],color=colors[j],ls='--' if j%2 else '-',lw=1.5)
        val=int(s['stable'])
        c.barh(3-j,val,color=colors[j],alpha=.78 if j%2 else 1,height=.68)
        c.text(max(4,val+3),3-j,str(val),va='center')
    for ax in [a,b]:
        ax.grid(axis='y',color='#d9e1e8')
        ax.set_axisbelow(True)
    a.set_ylabel(tag+'号')
    a.set_xticks(k[:13:3])
    a.axhline(38,color=teal,ls=':',lw=1.5);a.set_ylim(30,42)
    b.axvspan(401,550,color='#9bdbb7',alpha=.17);b.plot([401,550],[1,1],ls=':',color=teal)
    b.set_xticks([350,401,450,500,550]);b.set_xlim(340,550)
    c.set_xlim(0,186);c.set_xticks([0,75,150]);c.set_yticks([3,2,1,0],labels)
    if i==0:
        a.set_title('当拍双膝反馈角的绝对值均值（°）')
        b.set_title('躯干合成转速（rad/s）')
        c.set_title('合格拍数')
        b.legend(fontsize=8,frameon=False,ncol=2)
    if i==3:
        a.set_xlabel('控制步 · 标记为实际交接')
        b.set_xlabel('控制步 · 绿色为评分窗口')
        c.set_xlabel('满分150拍')
fig.suptitle('相同快照下的双膝反馈交接对照',fontsize=16)
fig.savefig(out/'phase.png',dpi=130,facecolor='white',bbox_inches='tight')
