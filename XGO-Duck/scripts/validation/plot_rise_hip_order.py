"""Plot timing around k365."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-order'
with (out/'signals.csv').open() as f:rows=list(csv.DictReader(f))
fig,axs=plt.subplots(3,2,figsize=(13.2,9.4))
fig.subplots_adjust(left=.092,right=.965,top=.84,bottom=.105,hspace=.41,wspace=.23)
fig.text(.085,.945,'297号  |  髋部运动、转身与脚底接触的先后',fontsize=18,color='#153753',weight='bold')
for j,(ax,fields,labels,title) in enumerate(zip(axs.flat,
       [('Ly_change','Rr_change'),('Ly_torque','Rr_torque'),('Ly_vel','Rr_vel'),('yaw',),('Lbw','Rbw'),('Lmoment','Rmoment')],
       [('左髋偏航','右髋侧摆')]*3+[('机身转身',),('左脚','右脚'),('左脚','右脚')],
       ['本拍目标增量(rad)','实际力矩(N·m)','关节角速度(rad/s)','绕竖直轴转速(rad/s)','竖直载荷/体重','绕质心竖直轴的力矩(N·m)'])):
    for name,label,color in zip(fields,labels,['#09638c','#c15020']):
        seq=[[r for r in rows if int(r['world'])==297 and int(r['batch'])==n and -80<=int(r['ms'])<=120] for n in range(1,5)]
        t=np.array([int(r['ms']) for r in seq[0]])
        y=np.array([[float(r[name]) for r in s] for s in seq])
        for z in y:ax.step(t,z,where='post',color=color,alpha=.2,lw=1.)
        ax.step(t,np.median(y,axis=0),where='post',label=label,color=color,lw=1.9)
    ax.axvline(0,color='#265063',lw=1,ls='--');ax.axvline(-60,color='#527685',lw=1,ls=':')
    ax.set_xlim(-80,120);ax.set_xticks(range(-80,121,20));ax.grid(color='#ccd9df',alpha=.55,lw=.6)
    ax.set_title(title,loc='left',fontsize=11)
    ax.legend(loc='lower right',frameon=True,ncol=2,fontsize=9)
    if j>3:ax.set_xlabel('距第365步的时间(ms)')
fig.text(.085,.89,'虚线为第365步，点线为第362步。深色线取4次中位数，浅色线分别对应4次恢复。每4ms一个采样点。',fontsize=11,color='#153753')
fig.text(.085,.025,'目标、速度取求解前的值。力矩和载荷取该4ms区间的求解值。右脚在第365至369步间提供了主要的正向角冲量。',color='#153753')
fig.savefig(out/'timing.png',dpi=112)
