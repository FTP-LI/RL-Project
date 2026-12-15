"""Draw the earlier spin separately from late left-knee memory changes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-history-switch'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
colors=['#00736a','#b34418','#536ba5']
def clean(ax):
    ax.grid(axis='y',alpha=.21)
    ax.tick_params(length=2)
    for s in ['bottom','left']:ax.spines[s].set_color('#abb2bb')
fig,axs=plt.subplots(3,2,figsize=(12,8.6),gridspec_kw={'height_ratios':[1.4,1,1]})
fig.patch.set_facecolor('#f9fbfd')
spin,detail=read('axis.csv'),read('detail.csv')
for j,role in enumerate(['selected-first','selected-repeat']):
    a,b,c=axs[:,j]
    for i,world in enumerate(['439','677','465']):
        def select(table):return [x for x in table if x['role']==role and x['world']==world]
        s=select(spin);d=select(detail)
        def vals(table,key):return [float(x[key]) for x in table]
        a.plot(range(31),vals(s,'ref_spin'),color=colors[i],lw=2,ls='--' if i==2 else '-',label=world+'号')
        b.plot(range(24,31),vals(d,'gap'),color=colors[i],marker='.',lw=1.8)
        c.plot(range(24,31),vals(d,'original_yaw'),color=colors[i],marker='.',lw=1.8)
        for x in d:
            if x['sent_history']=='1':
                for ax,key in [(b,'gap'),(c,'original_yaw')]:
                    ax.scatter(int(x['n']),float(x[key]),s=80,facecolors='none',edgecolors=colors[i],zorder=8,linewidth=1.6)
    a.set_title(['原控制首遍','原控制复遍'][j],size=13)
    for y in (-1,1):a.axhline(y,color='#ae9b70',lw=1,ls=':')
    a.axvline(7,color='#637486',lw=1,ls='--')
    a.axvspan(24,30,color='#ecdfb5',alpha=.36)
    a.set_xticks([0,4,7,12,16,20,24,27,30]);a.set(xlim=(0,30),ylim=(-3,2.75))
    b.set_ylim(-.05,1.44);c.set_ylim(-.052,.052)
    for ax in [a,b,c]:clean(ax)
    for ax in [b,c]:ax.set_xticks(range(24,31))
    c.set_xlabel('站立接手后的拍数（每拍20ms）')
    for lim in (-.04,.04):c.axhline(lim,ls=':',lw=1,color='#776548')
axs[0,0].set_ylabel('绕竖直轴转速（rad/s）')
axs[1,0].set_ylabel('左膝请求与实发差\n绝对值（rad）')
axs[2,0].set_ylabel('左髋偏航实发增量（rad）')
fig.suptitle('439号和677号都在第7拍开始快速旋转，方向相反',fontsize=17,y=.984)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.946),ncol=3,frameon=False)
fig.text(.5,.879,'上排竖线标出第7拍，浅色区域放大到下两排。空心圆表示按原规则切换双膝历史来源。',ha='center',size=11)
fig.subplots_adjust(top=.80,bottom=.08,left=.10,right=.97,wspace=.15,hspace=.36)
fig.savefig(out/'timing.png',dpi=125);plt.close(fig)
