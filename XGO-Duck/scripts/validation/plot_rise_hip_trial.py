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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-trial'
with (out/'motion.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'summary.csv').open() as f:meta={r['scene']:r for r in csv.DictReader(f)}
fig,axs=plt.subplots(2,2,figsize=(12.6,7.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.078,right=.96,top=.79,bottom=.15,hspace=.34,wspace=.16)
fig.text(.078,.917,'297号  |  同一起点的总转速',fontsize=19,color='#153753',weight='bold')
styles=[('a','对照A','#39648a','--'),('b','对照B','#65778c',':'),('cap','侧摆限幅','#008570','-')]
for n,ax in enumerate(axs.flat,1):
    ax.grid(color='#dae3ea',lw=.55)
    ax.axvspan(401,420,color='#e6f1f8',alpha=.7)
    ax.axhline(1,c='#343f52',lw=1,ls='--')
    ax.set(xlim=(362,420),xticks=[362,372,382,392,401,410,420])
    for arm,label,color,ls in styles:
        name=f'p{n}-'+arm
        seq=[r for r in rows if r['scene']==name]
        k=[int(r['k']) for r in seq];speed=[float(r['speed']) for r in seq]
        ax.plot(k,speed,label=label,color=color,ls=ls,lw=1.8)
        m=meta[name]
        if m['fired']:
            u=int(m['fired'] or m['crossed'])
            ax.scatter([u],[speed[u-362]],marker='o' if m['fired'] else 'x',color=color,s=65,zorder=4)
    ax.set_title(f"第{n}次恢复     限幅组{m['good']}/20拍合格",loc='left',fontsize=12)
    ax.set_ylim(0, max(5,1.07*max(float(r['speed']) for r in rows)))
    if n%2:ax.set_ylabel('总转速(rad/s)')
    if n>2:ax.set_xlabel('控制步号')
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.068,.89),frameon=False)
fig.text(.077,.036,'蓝色底纹为第401至420步，横虚线为1rad/s上限。圆点标出右髋侧摆调整。每次恢复单独核对。',color='#153753')
fig.savefig(out/'speed.png',dpi=115)

with (out/'early.csv').open() as f:
    early=list(csv.DictReader(f))
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
fig.subplots_adjust(left=.142,right=.96,top=.82,bottom=.16,hspace=.31)
fig.text(.14,.92,'297号  |  右髋减速后，躯干何时出现差异',fontsize=18,color='#153753')
for ax,(key,name,mult) in zip(axes,[('L_N_change','左脚载荷差(N)',1),('L_Nm_change','左脚力矩差(mN·m)',1000),('speed_change','总转速差(rad/s)',1)]):
    ax.axhline(0,color='#93a4b6',lw=.9)
    ax.axvspan(48,60,color='#e6f1f8')
    ax.grid(color='#dae3ea',lw=.55)
    for i,(color,marker) in enumerate(zip(('#153753','#bd582b','#01836d','#7958ad'),('o','s','^','x')),1):
        seq=[v for v in early if int(v['batch'])==i]
        ax.plot([int(v['ms']) for v in seq],[float(v[key])*mult for v in seq],
                color=color,marker=marker,markersize=4,lw=1.5,label=f'第{i}组')
    ax.set(xlim=(0,76),xticks=range(0,77,4),ylabel=name)
axes[-1].set_xlabel('第362步开始后的时间(ms)')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.128,.90),frameon=False)
fig.text(.14,.04,'各线为限幅组减去同组两遍原控制均值。蓝底标出48至60ms。力矩绕整机质心的竖直轴。',color='#153753')
fig.savefig(out/'early.png',dpi=118)
