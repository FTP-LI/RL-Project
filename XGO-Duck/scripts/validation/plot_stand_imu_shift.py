"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/stand-imu-shift'
with (out/'focus.csv').open() as f:records=list(csv.DictReader(f))
normal=[r for r in records if r['mode']=='normal']
late=[r for r in records if r['mode']=='gyro']
x=[int(r['k']) for r in normal]
fig,(ax,b)=plt.subplots(2,1,figsize=(10.8,5.6),gridspec_kw={'height_ratios':[2.2,1]},sharex=True)
for rows,key,col,label,style in [(normal,'speed','#214366','实测转速','-'),(normal,'sensed','#009681','原观测','--'),(late,'sensed','#bd5b1e','再晚20ms',':')]:
    ax.plot(x,[float(r[key]) for r in rows],lw=2.2,marker='o',ms=3,color=col,label=label,ls=style)
ax.axhline(1,color='#60676f',ls='--',lw=1)
ax.set(ylabel='躯干转速（rad/s）',ylim=(0,None))
ax.set_title('677号倾角乙的转速和支撑判断',pad=16,fontsize=15,fontweight='bold')
ax.legend(loc='upper right',ncol=3,frameon=False)
for a in [ax,b]:
    for k in (409,421):a.axvspan(k-.45,k+.45,color='#fce2c8',zorder=-2)
for j,(rows,key) in enumerate([(normal,'left'),(normal,'truth'),(normal,'estimated'),(late,'estimated')]):
    for k,row in zip(x,rows):
        yes=int(row[key])
        b.barh(j,.86,left=k-.43,color='#297e79' if yes else '#bd4f32',height=.79)
        b.text(k,j,'是' if yes else '否',ha='center',va='center',fontsize=9,color='white')
b.set(xlim=(405.5,425.5),xticks=x,yticks=range(4),yticklabels=['左脚接触','三项实测合格','原观测确认','转速再晚20ms确认'],ylim=(3.6,-.6),xlabel='控制步号（每步20ms）')
b.tick_params(length=0)
fig.subplots_adjust(left=.18,right=.98,top=.88,bottom=.105,hspace=.14)
fig.savefig(out/'delay.png',dpi=125)
