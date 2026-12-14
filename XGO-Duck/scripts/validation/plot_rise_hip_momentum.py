"""Plot exact command and response timing from the common-clock traces."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-momentum'
def rows(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))
contact=rows('contact.csv')
rates=rows('rates.csv')
fig,axs=plt.subplots(3,2,figsize=(11.5,8.3),sharex=True,sharey='row')
fig.subplots_adjust(left=.13,right=.96,top=.79,bottom=.14,hspace=.26,wspace=.16)
fig.text(.13,.926,'297号  |  同样有4个受力点，左脚在哪里承重',fontsize=19,color='#153753')
styles=[('a','原控制A','#335f89','--','o'),('b','原控制B','#8a6941',':','+'),('cap','右髋限幅','#008571','-','s')]
for col,n in enumerate([1,3]):
    aa,bb,cc=axs[:,col]
    for ax in (aa,bb,cc):
        ax.grid(color='#dae3ea',lw=.55)
        ax.axvspan(56,60,color='#e4edf7')
        ax.set(xlim=(31,61),xticks=range(32,61,4))
    aa.set_title(f'第{n}组    '+('远侧晚4ms承重' if n==1 else '远侧同时承重'),loc='left',fontsize=13)
    for arm,label,color,ls,mark in styles:
        seq=[r for r in contact if r['arm']==arm and int(r['batch'])==n]
        t=[int(r['ms']) for r in seq]
        for ax,key in [(aa,'far_N'),(bb,'cop_mm')]:
            ax.plot(t,[float(r[key]) for r in seq],label=label,color=color,ls=ls,marker=mark,
                    markerfacecolor='none',ms=8 if arm!='cap' else 5,lw=2 if arm!='cap' else 1.4)
    rr=[r for r in rates if r['reference']=='mean' and int(r['batch'])==n and int(r['ms']) in t]
    assert [int(r['ms']) for r in rr]==t
    cc.axhline(0,color='#86919e',ls='--',lw=1)
    cc.plot(t,[float(r['speed']) for r in rr],color='#923e55',lw=2,marker='o',ms=4,label='总转速差')
    cc.set_xlabel('第362步开始后的时间(ms)')
for ax,name in zip(axs[:,0],['左脚远侧载荷(N)','压力中心相对质心\n的Y坐标(mm)','总转速差(rad/s)']):
    ax.set_ylabel(name)
fig.legend([*axs[0,0].lines,*[axs[2,0].lines[-1]]],['原控制A','原控制B','右髋限幅','总转速差'],ncol=4,loc='upper left',bbox_to_anchor=(.119,.897),frameon=False)
fig.text(.13,.034,'蓝底为56至60ms的一次求解。总转速差为限幅组减去两遍原控制均值。上两排部分曲线重合。',color='#153753')
fig.savefig(out/'contact.png',dpi=116)
