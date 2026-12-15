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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-gyro-fork'
with (out/'timing.csv').open() as f:timing=list(csv.DictReader(f))
with (out/'motion.csv').open() as f:motion=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(13.6,7.9))
fig.subplots_adjust(left=.075,right=.965,top=.825,bottom=.128,hspace=.52,wspace=.22)
navy='#163851';grey='#526778';blue='#00718f';red='#b74923'
fig.text(.04,.929,'同一快照，为什么动作仍然不同',fontsize=21,color=navy,weight='bold')
fig.text(.042,.87,'677号第353步的两组输入和指令逐项一致。先看指令何时分开，再看触发条件和实际支撑。',fontsize=12,color=grey)
a,b,c,d=axes.ravel()
for ax,title in zip([a,b,c,d],['实际关节目标的最大差值','同轴增量距离触发阈值还有多少','两种方案的机身倾角','双路条件下的脚底载荷']):
    ax.set_title(title,pad=11,loc='left',color=navy,weight='bold')
    ax.grid(axis='y',color='#d8e1e9');ax.set_axisbelow(True)
    for edge in ax.spines.values():edge.set_color('#b2c2d1')
    ax.tick_params(colors=grey,labelsize=10)
    ax.set_xlabel('控制步')
series=lambda rs,key:np.array([float(r[key]) for r in rs])
r=[row for row in timing if row['role']=='half' and int(row['k'])<=364]
a.plot(series(r,'k'),series(r,'received_max')*1000,'o-',color=navy,ms=4)
a.set_ylabel('最大绝对差(mrad)');a.axvline(356,ls=':',color=red)
a.text(356.2,a.get_ylim()[1]*.83,'第356步首次超过0.02mrad',color=red,fontsize=10)
a.set_xticks([353,356,359,362,364])
for role,color,label in [('half',blue,'双路条件'),('selective',red,'分路条件')]:
    r=[row for row in timing if row['role']==role and 358<=int(row['k'])<=365]
    b.plot(series(r,'k'),series(r,'margin'),'o-',label=label,color=color,ms=4)
    r=[row for row in motion if row['role']==role and row['world']=='677' and 353<=int(row['k'])<=406]
    c.plot(series(r,'k'),series(r,'tilt'),label=label,color=color,lw=2)
b.axhline(0,color=grey,ls='--');b.axvline(362,color=grey,ls=':')
b.set_xticks(range(358,366));b.set_ylabel('增量减去0.12(rad/s)')
b.set_ylim(bottom=-.18,top=max(.24,b.get_ylim()[1]*1.35))
b.legend(ncol=2,frameon=False,loc='upper right',fontsize=10)
c.axvline(382,color=grey,ls=':');c.axhline(15,color=grey,ls='--')
c.text(381,32,'第382步重力读数刷新',ha='right',color=grey,fontsize=10)
c.set_xticks([353,362,372,382,392,401]);c.set_ylabel('倾角(°)')
c.legend(ncol=2,frameon=False,loc='upper left',fontsize=10)
r=[row for row in motion if row['role']=='half' and row['world']=='677' and 401<=int(row['k'])<=414]
for key,label,color in [('left_bw','左脚',blue),('right_bw','右脚',red)]:
    d.plot(series(r,'k'),series(r,key)*100,'o-',ms=4,label=label,color=color)
d.legend(ncol=2,frameon=False,loc='upper right',fontsize=10)
d.set_ylabel('载荷占体重的百分比');d.set_ylim(-6,120)
d.set_xticks([401,404,407,410,413]);d.axvline(407,color=grey,ls=':')
d.text(407.3,9,'第407步左脚零载荷',color=blue,fontsize=10)
fig.text(.04,.027,'右上图大于0表示至少一轴连续两次同向变化超过噪声范围，还需方向判断一致。评分窗口为第401至550步。',color=grey,fontsize=10)
fig.savefig(out/'timing.png',dpi=112,facecolor='white')
