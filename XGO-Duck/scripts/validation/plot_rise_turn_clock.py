"""Plot exact command and response timing from the common-clock traces."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-clock'
with (out/'motion.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'summary.csv').open() as f:meta={r['scene']:r for r in csv.DictReader(f)}
fig,axs=plt.subplots(2,2,figsize=(12.6,7.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.078,right=.96,top=.79,bottom=.15,hspace=.34,wspace=.16)
fig.text(.078,.917,'297号  |  同一起点的总转速',fontsize=19,color='#153753',weight='bold')
styles=[('a','对照A','#39648a','--'),('b','对照B','#65778c',':'),('standard','原阈值','#c25528','-'),('advance','提前阈值','#008570','-')]
for n,ax in enumerate(axs.flat,1):
    ax.grid(color='#dae3ea',lw=.55)
    ax.axvspan(401,420,color='#e6f1f8',alpha=.7)
    ax.axhline(1,c='#343f52',lw=1,ls='--')
    ax.set(xlim=(385,420),xticks=[385,390,395,401,405,410,415,420])
    for arm,label,color,ls in styles:
        name=f'p{n}-'+arm
        seq=[r for r in rows if r['scene']==name]
        k=[int(r['k']) for r in seq];speed=[float(r['speed']) for r in seq]
        ax.plot(k,speed,label=label,color=color,ls=ls,lw=1.8)
        m=meta[name]
        if m['crossed']:
            u=int(m['crossed'])
            ax.scatter([u],[speed[u-385]],marker='o' if m['fired'] else 'x',color=color,s=65,zorder=4)
    ax.set_title(f"第{n}次恢复     提前组{m['good']}/20拍合格",loc='left',fontsize=12)
    ax.set_ylim(bottom=0)
    if n%2:ax.set_ylabel('总转速(rad/s)')
    if n>2:ax.set_xlabel('控制步号')
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.068,.89),frameon=False)
fig.text(.077,.036,'蓝色底纹为第401至420步，横虚线为1rad/s上限。圆点表示已调整，叉号表示达到条件时余量不足。每次恢复单独核对。',color='#153753')
fig.savefig(out/'speed.png',dpi=115)
