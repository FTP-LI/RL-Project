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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-third'
with (out/'timing.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['stage']=='third']
fig,axes=plt.subplots(2,2,figsize=(11,6.2),sharex=True,sharey=True)
for ax,arm in zip(axes.flat,['original-a','original-b','alternate-a','alternate-b']):
    sub=[r for r in rows if r['arm']==arm and 386<=int(r['k'])<=411]
    ticks=[int(r['k']) for r in sub]
    at=sub[ticks.index(401)]
    ax.axvspan(401,411,color='#eef3fa')
    for key,color,style in [('sensed','#cf703e','--'),('speed','#096f71','-')]:
        y=[float(r[key]) for r in sub]
        ax.plot(ticks,y,color=color,ls=style,lw=2,label='控制器观测' if key=='sensed' else '仿真实测')
        ax.scatter(401,float(at[key]),color=color,s=34,zorder=3)
    ax.axhline(1,color='#465362',linestyle=':')
    ax.axvline(401,color='#40516c',lw=.8,alpha=.5)
    phase='甲' if arm.endswith('a') else '乙'
    ax.set_title(f'{at["wait"]}拍{phase}　交接第{at["entry"]}步　401步实测{float(at["speed"]):.3f}rad/s',loc='left',fontsize=11)
    ax.set(xlim=(386,411),ylim=(0,1.1*max(float(r[col]) for r in rows if 386<=int(r["k"])<=411 for col in ("speed","sensed"))),xticks=[386,391,396,401,406,411])
    ax.grid(axis='y',alpha=.13)
for ax in axes[:,0]:ax.set_ylabel('转速（rad/s）')
for ax in axes[-1]:ax.set_xlabel('控制步号')
fig.suptitle('677号交接后的躯干转速',fontweight='bold',fontsize=16,y=.985)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.942),frameon=False,ncol=2)
fig.subplots_adjust(top=.81,left=.08,bottom=.095,right=.98,wspace=.12,hspace=.31)
fig.savefig(out/'rates.png',dpi=128)
