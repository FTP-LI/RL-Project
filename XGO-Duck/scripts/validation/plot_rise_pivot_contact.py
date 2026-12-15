"""Compare the same clock with each trial's own reversal. Grey gaps are one-foot or aerial phases."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pivot-contact'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
arms=['original-a','original-b','alternate-a','alternate-b']
labels=['原控制甲','原控制乙','左膝保持甲','左膝保持乙']
def finish(fig,name):
    fig.savefig(out/(name+'.png'),dpi=138,facecolor='white',bbox_inches='tight')
    plt.close(fig)
def base(ax):
    ax.grid(axis='y',color='#d4dfe5',lw=.55);ax.set_axisbelow(True)
    ax.axhline(0,color='#465568',lw=.7)
data=read('solves.csv')
events={(x['tag'],x['arm']):x for x in read('events.csv')}
windows={(x['tag'],x['arm'],x['window']):x for x in read('windows.csv')}
def subset(tag,role):
    rows=[r for r in data if r['tag']==tag and r['arm']==role]
    return {n:np.array([float(r[n]) if r[n] else np.nan for r in rows]) for n in rows[0] if n not in ['tag','arm']}
fig,axs=plt.subplots(2,2,figsize=(12,6.4),layout='constrained')
for role,title,ax in zip(arms,labels,axs.flat):
    r=subset('297',role);t=20*(r['k']-391)+r['ms']
    e=events['297',role]
    for key,color,name in [('line',blue,'两踝连线'),('spin',orange,'躯干')]:
        ax.plot(t,r[key],lw=2,c=color,label=name)
        for u in e[key+'_all_ms'].split():ax.scatter(int(u),0,color=color,s=30,zorder=4)
    ax.axvline(0,color='#52637b',ls=':',lw=1.2)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.set_xlim(-220,220);ax.set_ylim(-3.6,3.6)
    base(ax);ax.set_xticks([-200,-100,0,100,200])
    ax.set_xlabel('距第391步的时间（ms）');ax.set_ylabel('转速（rad/s）')
axs[0,0].legend(ncol=2,loc='lower left',fontsize=9)
fig.suptitle('297号的转向时刻  ·  圆点标出由正转负且连续5次为负的起点',fontsize=15)
finish(fig,'clock')
fig,axs=plt.subplots(2,2,figsize=(12,7.2),layout='constrained')
groups=[
('两踝连线转速的变化（rad/s）',[('delta_line','合计'),('delta_R_pivot','右脚转动'),('delta_L_pivot','左脚转动'),('delta_relative','两点相对运动')]),
('右脚转动贡献的变化（rad/s）',[('delta_R_body','躯干'),('delta_R_hip_yaw','髋偏航'),('delta_R_knee','膝'),('delta_R_ankle','踝')]),
('相对整机质心的竖直轴角冲量（mN·m·s）',[('impulse_L','左脚'),('impulse_R','右脚'),('delta_H','全身角动量变化')]),
('躯干竖直轴转速的变化（rad/s）',[('delta_spin','合计'),('delta_equivalent','全身项'),('delta_left','左腿'),('delta_right','右腿'),('delta_head','头颈')])]
for ax,(title,fields) in zip(axs.flat,groups):
    n=len(fields);w=.78/n
    for j,((field,name),color) in enumerate(zip(fields,[blue,orange,teal,purple,'#dca343'])):
        vals=[float(windows['297',arm,'before-line'][field]) for arm in arms]
        ax.bar(np.arange(4)+w*(j-(n-1)/2),vals,width=w*.94,color=color,label=name)
    ax.set_xticks(np.arange(4),labels);ax.set_title(title,loc='left',pad=26,fontsize=12)
    base(ax);ax.legend(fontsize=9,ncol=n,bbox_to_anchor=(0,1),loc='lower left',borderaxespad=0,handlelength=1,columnspacing=1,frameon=False)
fig.suptitle('297号  ·  各自最接近第391步的两踝转向前20ms',fontsize=15)
finish(fig,'before')
fig,axes=plt.subplots(3,2,figsize=(12,7.5),layout='constrained')
for i,tag in enumerate(['297','677','439']):
    for j,(key,label) in enumerate([('line','两踝连线'),('spin','躯干')]):
        ax=axes[i,j];base(ax)
        for arm,title,color,ls in zip(arms,labels,[blue,blue,orange,orange],['-','--','-','--']):
            r=subset(tag,arm);t=r['k']+r['ms']/20
            ax.plot(t,r[key],lw=1.5,c=color,ls=ls,label=title)
        ax.set_ylabel(tag+'号（rad/s）')
        ax.axvspan(380,402,color='#354559',alpha=.06)
        ax.set_xlim(360,424);ax.set_xticks([360,370,380,391,401,410,420])
        if not i:ax.set_title(label)
        if i==2:ax.set_xlabel('控制步')
axes[0,0].legend(fontsize=8,ncol=2,loc='lower left')
fig.suptitle('三个场景的转速  ·  浅灰色为转向检查范围，各行纵轴按实际数值显示',fontsize=15)
finish(fig,'scenes')
