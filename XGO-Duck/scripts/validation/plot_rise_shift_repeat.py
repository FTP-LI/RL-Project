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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-shift-repeat'
with (out/'blocks.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'worlds.csv').open() as f:cases=list(csv.DictReader(f))
fig,ax=plt.subplots(2,2,figsize=(11,6.8))
for i,(key,title) in enumerate([('head','头部受力有无不同'),('load','任一部位载荷差超过0.05倍体重')]):
    for j,(place,name,color) in enumerate([('original','原位置','#314866'),('xy','移近原点','#007e74')]):
        a=ax[0,i];x=np.arange(4)
        data=[int(r[key]) for r in rows if r['location']==place]
        bars=a.bar(x+(j-.5)*.35,data,width=.35,color=color,label=name)
        a.bar_label(bars,padding=2)
        a.set_xticks(x,['第1组','第2组','第3组','第4组'])
        a.set_title(title)
        a.set_ylabel('每1040个比较时刻中的差异数')
        a.set_ylim(0,[50,114][i])
        a=ax[1,i]
        ids=sorted(set(int(r['world']) for r in cases))
        hits=[sum(int(r[key]) for r in cases if r['location']==place and int(r['world'])==w) for w in ids]
        bars=a.bar(np.arange(8)+(j-.5)*.37,hits,width=.37,color=color)
        a.bar_label(bars,labels=[str(v) if v else '' for v in hits],padding=2)
        a.set_ylim(0,[80,165][i])
        a.set_xticks(np.arange(8),ids);a.set_xlabel('场景编号')
        a.set_ylabel('每520个比较时刻中的差异数')
for a in ax.flat:
    a.spines[['top','right']].set_visible(False);a.set_axisbelow(True);a.grid(axis='y',alpha=.2)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/'pairs.png',dpi=128)
