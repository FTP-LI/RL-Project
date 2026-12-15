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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-prediction-gate'
def rows(name):
    with (out/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
data=rows('extra-frames.csv')
data=[r for r in data if r['start']=='369' and r['fired']=='1']
x=np.arange(369,382)
fig,axes=plt.subplots(2,1,figsize=(11.2,7.3),gridspec_kw=dict(height_ratios=[1.4,1]))
fig.subplots_adjust(top=.826,bottom=.14,hspace=.49,left=.095,right=.955)
navy='#19384d';blue='#006e9c';red='#be481e';grey='#526b7a'
fig.text(.043,.924,'465号站立接管  |  第376和378步的误差集中在哪些关节',size=18,weight='bold',color=navy)
fig.text(.045,.87,'仅比较触发预测的时刻，每拍20ms。每一步分别汇总当步参与对照的重复记录。',color=grey)
a,b=axes
for ax in axes:
    ax.grid(axis='y',color='#e2e9ed');ax.set_axisbelow(True)
    ax.tick_params(colors=grey,labelsize=10)
    for edge in ax.spines.values():edge.set_color('#bfd1dd')
for n,color,shift,title in [('old',blue,-.18,'原输入'),('new',red,.18,'预测输入')]:
    err=lambda r:500*(float(r[n+'_lo'])+float(r[n+'_hi']))
    vals=[np.mean(s) if (s:=[err(r) for r in data if int(r['k'])==k]) else np.nan for k in x]
    a.bar(x+shift,vals,width=.34,color=color,label=title)
a.legend(ncol=2,frameon=False,loc='upper left')
a.set_xticks(x,[str(k)+'\n'+str(sum(int(r['k'])==k for r in data))+'次' for k in x])
a.set_ylabel('14关节平均绝对误差(mrad)')
a.set_ylim(0,1.28*max(a.get_ylim()));a.set_xlim(368.4,381.6)
a.set_title('控制步与触发次数',loc='left',color=navy,weight='bold')
for k in [376,378]:
    a.axvspan(k-.48,k+.48,color='#fdefdb',zorder=-1)
    a.text(k,a.get_ylim()[1]*.88,str(k)+'步',ha='center',color=red,weight='bold')
data=rows('joints.csv')
names=['left_ankle','head_roll','left_hip_pitch','right_hip_yaw','head_pitch','left_hip_roll']
for k,col,off in [(376,blue,-.18),(378,red,.18)]:
    vals=[np.mean([1000*(float(r['new_lo'])-float(r['old_hi'])) for r in data if int(r['k'])==k and r['joint']==name]) for name in names]
    b.bar(np.arange(len(names))+off,vals,width=.34,color=col,label=str(k)+'步')
b.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1.00),frameon=False)
b.axhline(0,color=grey,lw=.8)
b.set_xticks(np.arange(6),['左踝','头部侧倾','左髋俯仰','右髋偏航','头部俯仰','左髋侧摆'])
b.set_title('六个关节的误差变化',loc='left',weight='bold',color=navy)
b.set_ylabel('误差增量下界(mrad)')
b.set_ylim(top=max(b.get_ylim())*1.22)
fig.text(.045,.038,'上图取误差区间中点，0次表示保留原输入。下图按8次平均，正值表示预测误差下界超过原误差上界。',color=grey,fontsize=10)
fig.savefig(out/'gate.png',dpi=113)
