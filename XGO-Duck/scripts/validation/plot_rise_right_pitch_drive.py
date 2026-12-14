"""Plot exact command and response timing from the drive capture."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-drive'
with (out/'paired.csv').open() as f:rows=list(csv.DictReader(f))
fig,axs=plt.subplots(2,2,figsize=(12.6,7.7))
fig.subplots_adjust(left=.085,right=.96,top=.78,bottom=.14,hspace=.42,wspace=.24)
fig.text(.079,.917,'297号  |  右髋指令改变后，哪一拍开始影响脚底？',fontsize=19,color='#153753',weight='bold')
styles=[('p1-s1','第1次早触发','#075985','-'),('p2-s2','第2次晚触发','#bf4c28','-'),('p2-s1','第2次早触发','#008570','--'),('p4-s2','第4次晚触发','#8454a2',':')]
for ax,(key,title) in zip(axs.flat,[('source','右髋目标差(rad)'),('torque','实际力矩差(N·m)'),('q','右髋实测角差(rad)'),('height_mm','脚底两点高差的变化(mm)')]):
    ax.set_title(title,loc='left',fontsize=13)
    ax.grid(color='#dae3ea',lw=.6)
    for idx,(tag,label,color,ls) in enumerate(styles):
        group=[r for r in rows if r['tag']==tag]
        y=np.array([float(x[key]) for x in group]);ts=np.arange(0,201,4)
        if key in ('source','torque'):
            ax.step(ts,np.r_[y,y[-1]],where='post',label=label,color=color,ls=ls,lw=2)
        else:ax.plot(ts,np.r_[0,y],label=label,color=color,ls=ls,lw=2)
    if key=='source':
        ax.set(xlim=(0,200),xticks=range(0,201,20))
        ax.axvline(60,c='#789',ls=':')
    else:
        ax.set(xlim=(0,60),xticks=[0,4,8,20,40,60])
        ax.set_ylim(*{'torque':(-.024,.014),'q':(-.0076,.00075),'height_mm':(-.024,.266)}[key])
    ax.set_xlabel('触发后时间(ms)')
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.07,.895),frameon=False)
fig.text(.081,.034,'各曲线为调整组减两遍对照均值。左上图显示200ms，其余三图放大前60ms。脚底高差取右脚顶点215相对219的竖直高度。',color='#153753')
fig.savefig(out/'drive.png',dpi=115)
