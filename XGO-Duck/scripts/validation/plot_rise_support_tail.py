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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-support-tail'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
fig,axs=plt.subplots(2,2,figsize=(11,8))
fig.subplots_adjust(left=.108,right=.95,top=.805,bottom=.14,hspace=.52,wspace=.30)
fig.text(.105,.917,'297号  |  双脚更早承重，末段一定更稳吗',fontsize=18,color='#153753')
styles=[('a','原控制A','#335f89','--','o'),('b','原控制B','#ac6929',':','+'),('cap','右髋限幅','#008571','-','s')]
events=read('events.csv')
series=read('aligned.csv')
for col,n in enumerate([1,2]):
    ax=axs[0,col]
    names=['原控制A','原控制B','右髋限幅']
    for i,(arm,label,c,ls,mark) in enumerate(styles):
        r=next(r for r in events if r['rule']=='positive' and r['scene']==f'p{n}-{arm}')
        length=int(r['duration_ms'])
        ax.barh(i,length,left=-int(r['before_ms']),color=c,height=.48)
        ax.text(-int(r['before_ms'])-8,i,str(length),ha='right',va='center',color=c)
    ax.set(yticks=range(3),yticklabels=names,xlim=(-700,5),xticks=[-600,-400,-200,0],xlabel='距第401步的时间(ms)')
    ax.invert_yaxis()
    ax.set_title(f'第{n}组    评分前的最后一段双脚承重',loc='left',fontsize=12)
    ax=axs[1,col]
    subset=[r for r in series if r['clock']=='step' and -100<=int(r['relative_ms'])<=380 and int(r['relative_ms'])%20==0]
    for arm,label,c,ls,mark in styles:
        ax.plot([401+int(r['relative_ms'])//20 for r in subset],[float(r[f'p{n}_{arm}']) for r in subset],
                lw=2,ls=ls,color=c,label=label)
    ax.axhline(1,color='#516075',ls='--',lw=1)
    ax.axvspan(401,420,color='#eaf2fa',zorder=-1)
    ax.set(xlim=(396,420),ylim=(0,5.1),xticks=[396,401,405,410,415,420],xlabel='控制步号',ylabel='躯干总角速度(rad/s)')
    ax.set_title(f'第{n}组    限幅后峰值'+('下降' if n==1 else '升高'),loc='left',fontsize=12)
fig.legend(*axs[1,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.094,.89),ncol=3,frameon=False)
fig.text(.105,.038,'上图数字为连续受力时长(ms)。下图蓝底为评分窗口，横虚线为1rad/s上限。',color='#153753')
fig.savefig(out/'support.png',dpi=118)
