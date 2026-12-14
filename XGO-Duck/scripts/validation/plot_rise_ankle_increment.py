"""Compare step-start support with solver loads at 4 ms intervals for world 677."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-increment'
d=np.load(out/'snapshots.npz')
fig,axes=plt.subplots(3,2,figsize=(11,6.9),sharex=True,sharey='row')
fig.subplots_adjust(top=.82,bottom=.115,left=.103,right=.98,wspace=.08,hspace=.18)
fig.suptitle('677号｜第353步只减小一次左踝增量',fontsize=16,y=.995)
lines=[]
for col,location in enumerate(['原位置','移近原点']):
    a=col*3
    axes[0,col].set_title(location,fontsize=12)
    for i,(color,label,style) in enumerate(zip(['#104E74','#DE842A','#008569'],['原控制甲','原控制乙','左踝对照'],['-','--','-'])):
        j=a+i
        t=np.arange(90)*4
        for row in (0,1):
            ax=axes[row,col]
            line,=ax.plot(t,d['force'][j,:,7,row+1],ls=style,c=color,lw=1.55,alpha=.91,label=label)
            if col==0 and row==0:lines.append(line)
        delta=(d['after'][j,:,7,11]-d['after'][a,:,7,11])*1000
        axes[2,col].plot(t+4,delta,ls=style,c=color,lw=1.45)
    for r,ax in enumerate(axes[:,col]):
        ax.grid(alpha=.13)
        ax.spines[['top','right']].set_visible(False)
        ax.axvline(100,color='#574296',lw=1,ls=':')
        ax.set_xlim(0,360)
        ax.set_xticks([0,50,100,150,200,250,300,350])
        if r<2:ax.axhline(.1,color='#8B3343',ls=':',lw=1.2)
    axes[2,col].set_xlabel('自第353步起（ms）')
for ax,txt in zip(axes[:,0],['左脚载荷／体重','右脚载荷／体重','左踝实测角相对甲\n（毫弧度）']):ax.set_ylabel(txt)
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.954),ncol=3,frameon=False)
fig.text(.5,.012,'紫色竖线为第358步起点。红色横线为0.10倍体重。上两行取求解载荷，下行取积分后实测角。',ha='center',fontsize=10)
fig.savefig(out/'curve.png',dpi=118)
