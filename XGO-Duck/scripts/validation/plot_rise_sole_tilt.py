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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-sole-tilt'
def data(path):
    with path.open() as f:return list(csv.DictReader(f))
old=out.parent/'rise-tilt-direction'
slow=[r for r in data(old/'substeps.csv') if r['scene']=='p3-cap']
rates=[r for r in data(old/'filter.csv') if r['scene']=='p3-cap' and r['window']=='score_lead']
eq=[r for r in data(out/'equal.csv') if r['scene']=='p3-cap' and r['window']=='lead']
r,=[r for r in data(out/'reversals.csv') if r['scene']=='p3-cap' and r['k']=='397']
fig,axs=plt.subplots(1,2,figsize=(12.7,6.1),gridspec_kw=dict(width_ratios=[1.1,1]))
fig.subplots_adjust(left=.085,right=.96,top=.78,bottom=.215,wspace=.3)
fig.text(.085,.905,'297号  |  第397步还在回正吗',fontsize=19,color='#153753')
a,b=axs
for ax in axs:
    ax.axhline(0,color='#35485e',lw=1,ls='--')
    ax.grid(axis='y',color='#d8e1e9',lw=.7)
    ax.set_ylabel('倾角变化率(°/s)')
a.set_title('第3组限幅后，方向在8ms内改变',loc='left',fontsize=12)
a.plot([int(x['relative_ms']) for x in slow],[float(x['rate']) for x in slow],'-o',color='#285477',ms=4,lw=2,label='仿真真值')
a.plot([(int(x['k'])-397)*20 for x in rates[:3]],[float(x['observed']) for x in rates[:3]],'s',color='#bf552f',ms=7,label='原观测推算')
a.axvspan(0,8,color='#e6f0f7')
a.set(xlim=(-25,25),xticks=[-24,-16,-8,0,8,16,24],xlabel='相对第397步的时间(ms)',ylim=(-34,26))
a.legend(loc='upper left',frameon=False)
a.annotate('−7.97',xy=(0,-7.97),xytext=(3,-15),color='#285477',arrowprops=dict(arrowstyle='-',color='#285477'))
a.text(-2,7.9,'+5.71',ha='right',color='#bf552f')
b.set_title('同一时刻的4种读数',loc='left',fontsize=12)
values=[float(r['actual']),float(r['observed']),float(rates[1]['filtered']),float(r['equal'])]
colors=['#285477','#bf552f','#8665a9','#008073']
b.bar(range(4),values,width=.53,color=colors,zorder=2)
b.set(xticks=range(4),xticklabels=['仿真真值','原观测','五拍估计','脚底等高'],ylim=(-11,9))
for j in range(3):
    b.text(j,values[j]+(.45 if j else -1.2),f'{values[j]:+.2f}',ha='center',color=colors[j])
b.errorbar([3],[values[3]],yerr=[[values[3]-float(r['lower'])],[float(r['upper'])-values[3]]],capsize=5,color='#132f38',lw=2,zorder=3)
b.text(3,-6.8,f"{values[3]:+.2f}",ha='center',color=colors[3])
fig.text(.085,.06,'负值表示回正，正值表示外倾。黑线仅表示等高估计对各轴±0.06rad/s角速度扰动的敏感范围。',color='#153753')
fig.savefig(out/'direction.png',dpi=118)
