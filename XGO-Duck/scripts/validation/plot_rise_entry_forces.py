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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-forces'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
b=read('summary.csv')
raw=read('steps.csv')
fig,axs=plt.subplots(2,2,figsize=(12.6,8.2),sharey='row')
fig.patch.set_facecolor('#f9fbfd')
for j,role in enumerate(['support-a','support-b']):
    a,c=axs[:,j]
    tags=[297,677,346,439,223]
    seq=[next(r for r in b if r['role']==role and int(r['world'])==w and r['joint']=='knee') for w in tags]
    a.set_title('按支撑等待'+'甲乙'[j],loc='left',fontweight='bold',pad=10)
    a.axhline(0,color='#687682',lw=.6)
    for i,(key,name,col) in enumerate([('carry','入场速度','#79559a'),('knee_motor','右膝电机','#279285'),('right','右脚接触','#c1562d'),('friction','关节摩擦','#d89a20'),('actual','实测变化','#234969')]):
        a.bar(np.arange(5)+(i-2)*.16,[float(r[key])*1000 for r in seq],width=.15,label=name,color=col)
    a.set_xticks(range(5),[str(w)+'号\n'+('通过' if r['passed']=='1' else '未通过') for w,r in zip(tags,seq)])
    a.grid(axis='y',alpha=.18)
    for w,color in zip(tags,['#c1562d','#234969','#79559a','#279285','#d89a20']):
        values=[z for z in raw if z['role']==role and int(z['world'])==w and int(z['ms'])>0]
        c.plot([0]+[int(x['ms']) for x in values],[float(values[0]['knee_v0'])]+[float(x['knee_v']) for x in values],lw=1.8,label=str(w)+'号',color=color)
    c.axvspan(0,20,color='#f8e5ab',alpha=.46,zorder=0)
    c.set(xlim=(0,100),xticks=list(range(0,101,20)),xlabel='接手后时间（ms）')
    c.grid(alpha=.18)
    if j==1:fig.legend(*c.get_legend_handles_labels(),ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,.01))
axs[0,0].set_ylabel('首拍位移（毫弧度）')
axs[1,0].set_ylabel('重建右膝转速（rad/s）')
fig.suptitle('发出正向目标后，右膝仍在沿原方向运动',fontweight='bold',fontsize=17,y=.972)
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,.925))
fig.text(.5,.852,'上排只画主要贡献和历史实测位移，完整分解见表。下排每20ms重新对齐原状态，黄色为接手首拍。',ha='center')
fig.subplots_adjust(left=.085,right=.97,top=.77,bottom=.15,hspace=.29,wspace=.10)
fig.savefig(out/'forces.png',dpi=125)
