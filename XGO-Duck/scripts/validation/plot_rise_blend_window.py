"""Plot a same-entry example with separate measurement units and no resampling."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
out=Path(__file__).resolve().parents[2]/'records/reports/rise-blend-window'
if Path('/mnt/c/Windows/Fonts/msyh.ttc').exists():fm.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun'] if x in {f.name for f in fm.fontManager.ttflist})
with np.load(out/'prefix.npz') as z:
    v=z['v'][:,1:,0,3:6].astype(float);u=z['target'][:,1:,0].astype(float)
with (out/'ticks.csv').open() as h:r=[a for a in csv.DictReader(h) if a['world']=='223']
fig,axes=plt.subplots(4,1,figsize=(10,9),layout='constrained')
fig.suptitle('223号｜现用甲与双髋限制组',fontsize=18)
a,b,c,d=axes
k=np.arange(176,361)
for ax,y,title,unit in [(a,v,'躯干三轴角速度的最大分量差','rad/s'),(b,u,'14个下发目标中的最大角度差','rad')]:
    arr=abs(y[0]-y[2]).max(-1)
    ax.plot(k,arr,color='#116796',lw=1.6)
    ax.set_yscale('symlog',linthresh=1e-7)
    ax.set_xlim(176,360);ax.set_xticks([176,200,225,250,275,300,325,349,360])
    ax.set_title(title,loc='left');ax.set_ylabel(unit)
    for i,name in [(200,'右脚标志不同'),(300,'目标首次不同')]:
        ax.axvline(i,ls=':',color='#a04318')
        ax.text(i+2,.43,name,transform=ax.get_xaxis_transform(),color='#a04318',va='top')
for ax,key,title,unit in [(c,'yaw','机身绕竖直轴旋转的速度','rad/s'),(d,'left_bw','左脚承担的载荷','体重倍数')]:
    for role,name,color in [('selected-first','现用甲','#116796'),('pitch-sum','双髋限制组','#c54521')]:
        lines=[a for a in r if a['role']==role]
        ax.plot([int(a['k']) for a in lines],[float(a[key]) for a in lines],label=name,color=color,marker='.',lw=1.6)
    ax.set_title(title+'｜交接后前24拍',loc='left');ax.set_ylabel(unit)
    ax.set_xlim(349,372);ax.set_xticks([349,352,356,360,364,368,372]);ax.axvline(360,color='#566376',ls=':')
    ax.legend(ncol=2,fontsize=9,loc='upper left')
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)
d.set_xlabel('仿真步号（每步20ms）')
fig.savefig(out/'timeline.png',dpi=125)
