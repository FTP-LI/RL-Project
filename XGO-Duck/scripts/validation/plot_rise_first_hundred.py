"""Render a comparison from the independently checked tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-first-hundred'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
fig,ax=plt.subplots(2,2,figsize=(13,8.1))
fig.subplots_adjust(left=.085,right=.97,bottom=.124,top=.81,hspace=.58,wspace=.29)
fig.text(.05,.925,'站立接手后100ms   /   先转正的一遍后来站稳了吗？',size=19,weight='bold',color='#17354a')
fig.text(.05,.86,'各自接手时刻为0ms。绿色为第401至550步站满150拍的一遍，橙色为另一遍。下排显示每拍实际发送的右膝目标增量。',size=11.2)
for j,t in enumerate(['297','677']):
    for side,color in [('a',teal),('b',orange)]:
        rows=[x for x in read('motion.csv') if x['tag']==t and x['arm']=='alternate-'+side]
        ok=int(rows[0]['stable'])==150
        color=teal if ok else orange
        name='反馈'+('甲' if side=='a' else '乙')+' · 第'+rows[0]['entry']+'步接手'
        ax[0,j].plot([int(x['ms']) for x in rows],[float(x['tilt']) for x in rows],c=color,label=name,marker='o',lw=2)
        points=[x for x in read('joints.csv') if x['tag']==t and x['arm']=='alternate-'+side and x['joint']=='right_knee']
        dx=-3.4 if ok else 3.4
        ax[1,j].bar([int(x['ms'])+dx for x in points],[(float(x['actual'])-float(x['prev']))*1000 for x in points],color=color,width=6.3)
    ax[0,j].axhline(15,ls='--',lw=1.5,c='#7090a3')
    ax[0,j].set(title=t+'号躯干倾角',ylim=(13.2,15.7),ylabel='倾角（度）',xlabel='交接后时间（ms）')
    ax[0,j].legend(frameon=False,loc='lower left',fontsize=10)
    ax[1,j].set(title=t+'号右膝增量',ylabel='目标增量（mrad）',xlabel='交接后发令时刻（ms）',xticks=[0,20,40,60,80],ylim=(0,47))
    ax[1,j].axhline(40,color='#526879',ls='--',lw=1)
    ax[1,j].axvspan(12,28,color='#f5dda8',alpha=.5,zorder=-1)
for a in ax.flat:
    a.grid(axis='y',color='#d9e6ec');a.set_axisbelow(True)
fig.text(.045,.024,'虚线分别为15°与每拍0.04rad。橙色两遍都更早达到连续两拍倾角、转速与双脚接触要求。黄色区域为随后复验的第二拍。',color='#344d63')
fig.savefig(out/'comparison.png',dpi=110)
