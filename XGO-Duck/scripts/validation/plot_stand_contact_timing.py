"""Show the actual geometry at the previous and refreshed states on the same scale."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/stand-contact-timing'
with (out/'compensated.csv').open() as f:events=list(csv.DictReader(f))
blue,red,dark='#00698B','#B34721','#223549'
fig,axes=plt.subplots(1,2,figsize=(10.4,4.4),layout='constrained')
fig.suptitle('角速度补偿对头部接触判断的影响',fontsize=16,color=dark,weight='bold')
for ax,kind,label in zip(axes,['missed','extra'],['漏掉接触（39拍有接触）','误报接触（23拍无接触）']):
    for i,(suffix,text,color) in enumerate([('lag','使用延迟姿态',blue),('predict','按角速度补偿',red)]):
        vals=[int(r[kind]) for r in events if r['scope']=='through_entry' and suffix in r['mode']]
        bars=ax.bar(np.arange(3)+(i-.5)*.34,vals,.34,color=color,label=text)
        ax.bar_label(bars,padding=2)
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
    ax.set(title=label,ylabel='判断有误的拍数',xlabel='姿态采样延迟',xticks=[0,1,2],xticklabels=['4ms','12ms','20ms'],ylim=(0,34))
    ax.legend(frameon=False,loc='upper center',ncol=2,fontsize=9)
fig.savefig(out/'delay.png',dpi=110)
