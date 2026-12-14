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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-policy-input'
def read(file):
    with (out/file).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
navy='#17324d';blue='#006f9c';green='#008364';orange='#c54e22';grey='#536779'
fig,ax=plt.subplots(2,2,figsize=(13.6,8.5))
fig.subplots_adjust(top=.83,bottom=.122,left=.075,right=.975,hspace=.51,wspace=.2)
fig.text(.042,.933,'先定位失稳时刻，再看指令变化',color=navy,fontsize=21,weight='bold')
fig.text(.044,.883,'固定仿真状态，每步20ms。上排是原轨迹，下排是替换一种读数后算出的目标差。',fontsize=12,color=grey)
for a in ax.ravel():
    a.grid(axis='y',color='#e1e7ec');a.set_axisbelow(True);a.tick_params(colors=grey,labelsize=10)
    for edge in a.spines.values():edge.set_color('#bacad4')
def title(a,txt):a.set_title(txt,loc='left',pad=13,color=navy,fontsize=13,weight='bold')
def line(a,x,v,name,color,marker='o'):
    a.plot(x,v,label=name,marker=marker,color=color,lw=2,ms=4)
def legend(a,where='upper left'):a.legend(frameon=False,loc=where,ncol=2,fontsize=10)
def frame(arm,start):
    data=[r for r in read('timeline.csv') if r['scene']==arm and int(r['k'])>=start]
    return lambda key:np.array([float(r[key]) for r in data])
f=frame('p3-cap',393);x=f('k')
a=ax[0,0];title(a,'297号第3组限幅  |  第398步转速越过1rad/s')
a.axvline(398,color=grey,ls=':',lw=1)
line(a,x,f('speed'),'躯干总角速度(rad/s)',blue)
line(a,x,f('right'),'右脚载荷(体重倍数)',green)
a.axhline(1,color=grey,ls='--',lw=1);a.set_ylim(-.08,1.86);legend(a);a.set_xticks(x)
a=ax[1,0];title(a,'297号  |  第397步只有两个关节目标变化')
a.axvline(397,color=grey,ls=':',lw=1)
line(a,x,f('right_hip_yaw')*1000,'右髋偏航',blue)
line(a,x,f('head_pitch')*1000,'头部俯仰',orange)
a.set_ylabel('更换重力方向后的目标差(mrad)');a.axhline(0,color=grey,lw=.8);legend(a);a.set_xticks(x)
a.set_ylim(-28,48)
for key,color,dy in [('right_hip_yaw',blue,4),('head_pitch',orange,-4)]:
    val=f(key)[4]*1000;a.text(397.13,val+(4 if val>0 else 2),f'{val:+.2f}',color=color)
a=ax[0,1];title(a,'677号原控制首遍  |  第397步头部已承重')
f=frame('original-1',380);x=f('k')
line(a,x,f('tilt'),'倾角(°)',blue)
a.axhline(15,color=grey,lw=1,ls='--');a.axvline(397,color=orange,lw=1,ls=':')
a.scatter([391,397,398],f('tilt')[[11,17,18]],color=orange,zorder=4)
a.text(380.4,17,'15°',color=grey);a.text(391,7,'391步',color=orange)
a.text(380.4,39,'398步左膝指令差达80mrad时',color=orange)
a.text(380.4,32,'机身已倾斜46.52°',color=orange)
a.set_yticks([0,15,30,45]);a.set_ylim(0,58);a.set_xticks([380,384,388,391,394,397,400]);legend(a)
a=ax[1,1];title(a,'677号  |  第369步起持续超速至第401步')
a.axhline(0,color=grey,lw=.8);a.axvline(369,color=grey,ls=':',lw=1)
data=read('blend.csv')
for key,label,color in [('head_pitch','头部俯仰',orange),('right_hip_roll','右髋侧摆',green)]:
    x=np.arange(363,374)
    arr=[np.array([[float(r[k])*1000 for k in ('lo','hi')] for r in data if r['joint']==key and int(r['k'])==t]) for t in x]
    a.fill_between(x,[e.min() for e in arr],[e.max() for e in arr],color=color,alpha=.18)
    line(a,x,[e.mean() for e in arr],label,color)
a.set_ylabel('对齐角速度后的目标差(mrad)');a.set_xticks(x)
a.set_ylim(-26,54);legend(a)
for a in ax[1]:a.set_xlabel('控制步')
fig.text(.044,.027,'右下图的线为8次回放区间中点的均值，色带覆盖所有可行值。1mrad等于0.001rad。离线指令差不代表动作改善。',fontsize=10,color=grey)
fig.savefig(out/'response.png',dpi=122,facecolor='white')
